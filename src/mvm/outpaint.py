"""Subspace-locked recursive orthogonal outpainting & `--docs` context-to-weights absorption (mvm v0.7).

When widening a `1B` CausalLM (`d_guide -> d_target`, e.g. `2048 -> 2560` or `2048 -> 3072` via
axis-split isometry `P_iso: [d_target, d_guide]` with `P_iso.T @ P_iso = I`),
`partition_orthogonal_complement_slices` constructs the exact orthonormal complement
`P_perp: [d_target, d_target - d_guide]` (`P_iso.T @ P_perp = 0`, `P_perp.T @ P_perp = I`), applies a
deterministic Haar orthogonal rotation so read/write energy distributes evenly across RMSNorm
coordinates, and partitions `P_perp` into `R` mutually orthogonal slices `[P_1, ..., P_R]`:
  - `P_iso.T @ P_k = 0` for all `k` (zero overlap with the pretrained `1B` trunk subspace)
  - `P_j.T @ P_k = 0` for all `j != k` (zero linear cross-talk between outpainting rounds)
  - `P_k.T @ P_k = I`

When `--docs` reference files are supplied, `outpaint_causal_lm` decomposes `--docs` into atomic
entries, synthesizes focused single-entry teacher Q/A probes (preventing `1B` cross-section attention
blur), and runs a closed-loop recursive orthogonal outpainting loop across `P_1 ... P_R`:
  - After each slice `P_k` is folded into standard `nn.Linear` weights (`trust_remote_code=False`),
    an autonomous zero-context self-audit checks which `--docs` entries pass across multiple phrasings.
  - Mastered entries are locked into the KL preservation anchor bank alongside pretrained Python/math
    anchors, while the next orthogonal slice `P_{k+1}` focuses on the remaining residual entries.
"""
from __future__ import annotations

import math
import random
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .autolora import (
    _format_chat_or_plain,
    _forward_batched_response_logits,
    build_synthetic_spec_queries,
    extract_spec_calibration_pairs,
    get_stop_token_ids,
)
from .theseus import warm_start_target_from_guide

_DOC_EXTENSIONS: frozenset[str] = frozenset(
    {".md", ".txt", ".json", ".yaml", ".yml", ".py", ".ts", ".js", ".rs", ".sql", ".toml"}
)

_PRESERVATION_ANCHOR_QUERIES: tuple[str, ...] = (
    "Write a Python function `binary_search(xs, target)` returning the index of `target` in sorted list `xs` or -1.",
    "Solve step by step: A train travels 180 km in 2.5 hours. At the same speed, how far does it travel in 4 hours?",
    "Write a Python function `is_anagram(a: str, b: str) -> bool` ignoring spaces and case.",
    "Explain why photosynthesis requires both light-dependent reactions and the Calvin cycle.",
)

_COMPRESSION_MULTI_SKILL_QUERIES: tuple[str, ...] = _PRESERVATION_ANCHOR_QUERIES + (
    "Write a Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` merging overlapping ranges.",
    "Question: A cluster has 14 nodes with 8 GPUs each. If 19 GPUs are offline, how many GPUs are active? End with #### <number>.\nAnswer:",
    "Compare stack allocation and heap allocation in systems programming in exactly three bullet points starting with `- `.",
    "Reply entirely in lowercase without using any commas: explain how a hash table resolves collisions via chaining.",
    "Question: A tank holds 420 liters and drains at 35 liters per minute. How many minutes until 105 liters remain? End with #### <number>.\nAnswer:",
    'Available Tools (JSON Schema):\n[{"name":"get_pod_logs","parameters":{"type":"object","properties":{"pod":{"type":"string"},"tail":{"type":"integer"}},"required":["pod","tail"]}}]\n\nUser Request: Fetch the last 50 lines of logs from pod `api-7f9b`.\nRespond ONLY with raw JSON `{"tool_calls": ...}`:',
)


@dataclass
class OutpaintReport:
    method: str
    subspace_locked: bool
    d_guide: int
    d_target: int
    orthogonal_channels: int
    l_guide: int
    l_target: int
    rank: int
    compile_steps: int
    num_spec_doc_probes: int
    num_preservation_anchors: int
    docs_files: list[str]
    docs_chars: int
    spec_kl_before: float
    spec_kl_after: float
    anchor_kl_after: float
    max_p_t_p_perp_err: float
    outpaint_seconds: float
    recursive_rounds: int = 1
    slice_widths: list[int] = field(default_factory=list)
    max_cross_slice_err: float = 0.0
    max_orthogonality_error: float = 0.0
    autonomous_doc_entries: int = 0
    self_audit_trace_pct: list[float] = field(default_factory=list)
    active_layer_groups: list[list[int]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_orthogonal_complement_basis(
    d_guide: int,
    d_target: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(P_iso [d_target, d_guide], P_perp [d_target, d_target - d_guide])` with `P_iso.T @ P_perp = 0`."""
    if d_target <= d_guide:
        raise ValueError(f"Orthogonal width outpainting requires d_target ({d_target}) > d_guide ({d_guide}).")

    extra = d_target - d_guide
    p_iso = torch.zeros((d_target, d_guide), dtype=torch.float32)

    if extra <= d_guide:
        c_main = math.sqrt(0.85)
        c_twin = math.sqrt(0.15)
        p_perp = torch.zeros((d_target, extra), dtype=torch.float32)
        for i in range(d_guide):
            if i < extra:
                p_iso[i, i] = c_main
                p_iso[d_guide + i, i] = c_twin
                # Exact 2D planar rotation orthogonal to [c_main, c_twin]: [-c_twin, +c_main]
                p_perp[i, i] = -c_twin
                p_perp[d_guide + i, i] = c_main
            else:
                p_iso[i, i] = 1.0
        return p_iso.contiguous(), p_perp.contiguous()

    for t_i in range(d_target):
        g_i = t_i % d_guide
        mult = (d_target - 1 - g_i) // d_guide + 1
        p_iso[t_i, g_i] = 1.0 / math.sqrt(float(mult))

    proj_compl = torch.eye(d_target, dtype=torch.float32) - (p_iso @ p_iso.T)
    u, s, _ = torch.linalg.svd(proj_compl, full_matrices=False)
    keep = s > 0.5
    p_perp = u[:, keep][:, :extra].contiguous()
    return p_iso.contiguous(), p_perp


def partition_orthogonal_complement_slices(
    d_guide: int,
    d_target: int,
    num_slices: int = 1,
    seed: int = 42,
) -> tuple[torch.Tensor, list[torch.Tensor], dict[str, Any]]:
    """Construct `num_slices` mutually orthogonal Haar-rotated slices of `P_perp` (`P_iso.T @ P_k = 0`, `P_j.T @ P_k = 0`)."""
    p_iso, p_perp = compute_orthogonal_complement_basis(d_guide=d_guide, d_target=d_target)
    d_extra = d_target - d_guide
    eff_slices = max(1, min(int(num_slices), d_extra))

    g = torch.Generator(device="cpu").manual_seed(int(seed) + 777)
    raw_mat = torch.randn((d_extra, d_extra), generator=g, dtype=torch.float64)
    q_haar, r_mat = torch.linalg.qr(raw_mat)
    diag_sign = torch.sign(torch.diag(r_mat))
    diag_sign = torch.where(diag_sign == 0, torch.ones_like(diag_sign), diag_sign)
    q_haar = (q_haar * diag_sign.unsqueeze(0)).to(torch.float32)

    p_perp_rot = (p_perp @ q_haar).contiguous()
    slice_width = d_extra // eff_slices
    slices: list[torch.Tensor] = []
    for k in range(eff_slices):
        c0 = k * slice_width
        c1 = d_extra if k == eff_slices - 1 else (k + 1) * slice_width
        slices.append(p_perp_rot[:, c0:c1].contiguous())

    max_iso_ortho = max(float((p_iso.T @ sl).abs().max().item()) for sl in slices)
    max_cross_slice = 0.0
    for i in range(eff_slices):
        for j in range(i + 1, eff_slices):
            err = float((slices[i].T @ slices[j]).abs().max().item())
            max_cross_slice = max(max_cross_slice, err)
    max_self_orthonorm = max(
        float((sl.T @ sl - torch.eye(sl.shape[1])).abs().max().item()) for sl in slices
    )
    return p_iso, slices, {
        "max_p_iso_t_p_slice_err": round(max_iso_ortho, 8),
        "max_cross_slice_err": round(max_cross_slice, 8),
        "max_slice_orthonorm_err": round(max_self_orthonorm, 8),
        "slice_widths": [int(sl.shape[1]) for sl in slices],
    }


def load_docs_context(
    docs: str | Path | list[str | Path] | None,
    *,
    max_chars: int = 18000,
) -> tuple[str, list[str]]:
    """Read `--docs` file(s) or directory into a single bounded reference document block."""
    if docs is None:
        return "", []
    raw_items = [docs] if isinstance(docs, (str, Path)) else list(docs)
    file_entries: list[tuple[Path, str]] = []
    for it in raw_items:
        for part in (str(it).split(",") if isinstance(it, str) and "," in str(it) else [str(it)]):
            p = Path(part.strip())
            if not p.exists():
                raise FileNotFoundError(f"--docs path not found: {p}")
            if p.is_file():
                file_entries.append((p, p.name))
            elif p.is_dir():
                for sub in sorted(p.rglob("*")):
                    if sub.is_file() and sub.suffix.lower() in _DOC_EXTENSIONS:
                        rel_label = str(sub.relative_to(p))
                        file_entries.append((sub, rel_label))

    chunks: list[str] = []
    used_files: list[str] = []
    cur_chars = 0
    for p, display_label in file_entries:
        if cur_chars >= max_chars:
            break
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore").strip()
        except OSError:
            continue
        if not txt:
            continue
        budget = max_chars - cur_chars
        clipped = txt[:budget]
        chunks.append(f"### Reference Document: `{p.name}`\n{clipped}")
        used_files.append(display_label)
        cur_chars += len(clipped)

    return "\n\n".join(chunks), used_files


def parse_atomic_doc_entries(docs_text: str, *, max_entries: int = 20) -> list[dict[str, Any]]:
    """Autonomously decompose a `--docs` Markdown/reference block into atomic entries + key technical literals."""
    if not docs_text.strip():
        return []
    entries: list[dict[str, Any]] = []
    cur_heading = ""
    in_code_fence = False
    code_acc: list[str] = []

    def _flush_entry(raw_entry_text: str) -> None:
        if len(entries) >= max_entries:
            return
        clean_ln = raw_entry_text.strip()
        if len(clean_ln) < 14:
            return
        literals = [m.strip() for m in re.findall(r"`([^`\n]{2,80})`", clean_ln) if m.strip()]
        m_bold = re.search(r"\*\*([^*]{3,64})\*\*", clean_ln)
        if m_bold:
            topic = m_bold.group(1).strip()
        else:
            words = re.sub(r"[`#*]", "", clean_ln).split()
            topic = " ".join(words[:5]).rstrip(":.,;") or f"Section {len(entries) + 1}"
        context_title = f"{cur_heading} — {topic}" if cur_heading else topic

        check_tokens: list[str] = []
        for lit in literals:
            if " " in lit and len(lit) > 18:
                parts = [p for p in lit.split() if len(p) >= 2]
                if parts:
                    check_tokens.append(parts[0])
                    check_tokens.append(parts[-1])
                    for p in parts[1:-1]:
                        if not p.startswith("--"):
                            check_tokens.append(p)
            else:
                check_tokens.append(lit)

        if not check_tokens:
            # Fallback for plain-prose docs without backtick formatting: extract numbers / uppercase identifiers
            plain_body = re.sub(r"^\*\*[^*]+\*\*[:\s-]*", "", clean_ln)
            auto_syms = re.findall(r"\b(?:[A-Z][A-Z0-9_/-]{2,}|[0-9]+(?:\.[0-9]+)?)\b", plain_body)
            check_tokens.extend(auto_syms[:3])

        dedup_checks: list[str] = []
        for ct in check_tokens:
            if ct and ct not in dedup_checks:
                dedup_checks.append(ct)

        entries.append(
            {
                "idx": len(entries),
                "topic": topic,
                "context_title": context_title,
                "raw_entry": clean_ln,
                "literals": literals,
                "check_tokens": dedup_checks[:6],
            }
        )

    sub_kv_acc: list[str] = []
    cur_heading_level = 0

    def _flush_sub_kv() -> None:
        nonlocal sub_kv_acc
        if not sub_kv_acc:
            return
        if len(sub_kv_acc) == 1:
            single = sub_kv_acc[0]
            if cur_heading and cur_heading_level >= 2 and cur_heading.lower() not in single.lower():
                _flush_entry(f"**{cur_heading}**: {single}")
            else:
                _flush_entry(single)
        else:
            prefix = f"**{cur_heading}**: " if (cur_heading and cur_heading_level >= 2) else ""
            _flush_entry(prefix + "; ".join(sub_kv_acc))
        sub_kv_acc = []

    for raw_ln in docs_text.splitlines():
        ln = raw_ln.strip()
        if ln.startswith("```"):
            _flush_sub_kv()
            if in_code_fence:
                if code_acc:
                    _flush_entry(" ".join(code_acc))
                    code_acc = []
                in_code_fence = False
            else:
                in_code_fence = True
                code_acc = []
            continue
        if in_code_fence:
            if ln:
                code_acc.append(ln)
            continue
        if not ln:
            continue
        if ln.startswith("### Reference Document:"):
            _flush_sub_kv()
            continue
        if ln.startswith("#"):
            _flush_sub_kv()
            m_h = re.match(r"^(#+)\s*(.*)$", ln)
            cur_heading_level = len(m_h.group(1)) if m_h else 1
            cur_heading = (m_h.group(2) if m_h else ln).strip()
            continue
        is_unnumbered_bullet = bool(re.match(r"^[-*+]\s+", ln))
        clean_ln = re.sub(r"^(?:\d+[.)]|[-*+])\s*", "", ln).strip()
        # Consolidate short `- **Field:** value` sub-bullets under a `##` / `###` section header into one atomic entry
        if is_unnumbered_bullet and cur_heading_level >= 2 and len(clean_ln) < 62:
            sub_kv_acc.append(clean_ln)
            if sum(len(x) for x in sub_kv_acc) >= 280:
                _flush_sub_kv()
        else:
            _flush_sub_kv()
            _flush_entry(clean_ln)
        if len(entries) >= max_entries:
            break

    _flush_sub_kv()
    if code_acc and len(entries) < max_entries:
        _flush_entry(" ".join(code_acc))

    return entries


def _batched_greedy_generate(
    model: nn.Module,
    tokenizer: Any,
    prompts: list[str],
    *,
    max_input_len: int,
    max_new_tokens: int,
    pad_id: int,
    stop_ids: list[int],
    eos_arg: int | list[int] | None,
    dev: torch.device,
    batch_size: int = 8,
) -> list[tuple[str, torch.Tensor]]:
    if not prompts:
        return []
    outputs: list[tuple[str, torch.Tensor]] = []
    orig_side = getattr(tokenizer, "padding_side", "right")
    orig_trunc = getattr(tokenizer, "truncation_side", "right")
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"
    try:
        for s0 in range(0, len(prompts), batch_size):
            chunk = prompts[s0 : s0 + batch_size]
            enc = tokenizer(
                chunk, padding=True, truncation=True, max_length=max_input_len, return_tensors="pt"
            )
            in_ids = enc["input_ids"].to(dev)
            att_mask = enc["attention_mask"].to(dev)
            gen_kw: dict[str, Any] = {
                "input_ids": in_ids,
                "attention_mask": att_mask,
                "max_new_tokens": max_new_tokens,
                "max_length": None,
                "do_sample": False,
                "pad_token_id": pad_id,
            }
            if eos_arg is not None:
                gen_kw["eos_token_id"] = eos_arg
            gen = model.generate(**gen_kw)
            in_len = int(in_ids.shape[1])
            for row_i in range(len(chunk)):
                tail = gen[row_i, in_len:]
                if stop_ids:
                    for pos, tid in enumerate(tail.tolist()):
                        if tid in stop_ids:
                            tail = tail[:pos]
                            break
                txt = tokenizer.decode(tail, skip_special_tokens=True).strip()
                outputs.append((txt, tail.detach().clone()))
    finally:
        tokenizer.padding_side = orig_side
        tokenizer.truncation_side = orig_trunc
    return outputs


def _build_focused_doc_system(
    spec_text: str,
    context_title: str,
    raw_entry: str,
    *,
    include_rule: bool = False,
    max_spec_chars: int = 1800,
) -> str:
    """Build a compact system prompt for single-entry `--docs` teaching so long specs never crowd out the entry or question."""
    raw_spec = spec_text.strip()
    # Keep behavioral preamble before inline calibration examples, capped to `max_spec_chars`
    m_cal = re.search(r"(?mi)^#{2,3}\s+(?:Calibration|Example)", raw_spec)
    preamble = raw_spec[: m_cal.start()].strip() if m_cal else raw_spec
    if len(preamble) > max_spec_chars:
        preamble = preamble[:max_spec_chars].rsplit("\n", 1)[0].strip()
    parts = []
    if preamble:
        parts.append(preamble)
    parts.append(f"## Focused Reference Entry ({context_title})\n{raw_entry}")
    if include_rule:
        parts.append(
            "Rule: State every exact backticked identifier, number, unit, and CLI command from the Focused Reference Entry concisely."
        )
    return "\n\n".join(parts)


@torch.no_grad()
def synthesize_autonomous_doc_curriculum(
    model: nn.Module,
    tokenizer: Any,
    spec_text: str,
    docs_text: str,
    *,
    pad_id: int,
    stop_ids: list[int],
    eos_arg: int | list[int] | None,
    dev: torch.device,
    max_entries: int = 20,
) -> list[dict[str, Any]]:
    """Synthesize focused single-entry Q/A pairs from `docs_text` using the model itself as a focused teacher."""
    entries = parse_atomic_doc_entries(docs_text, max_entries=max_entries)
    if not entries:
        return []

    is_tiny_vocab = int(getattr(model.config, "vocab_size", 32000)) < 2000
    generated_q_lists: list[list[str]] = [[] for _ in entries]

    if not is_tiny_vocab:
        q_gen_sys = (
            "You generate realistic user questions for a technical manual. "
            "Write 2 distinct, concise single-sentence questions (one per line) asking for the exact technical values, "
            "codes, thresholds, or CLI command described in the entry. Do NOT include the backticked answer values in your questions."
        )
        q_prompts = [
            _format_chat_or_plain(
                tokenizer,
                f"Manual section: {ent['context_title']}\nEntry: {ent['raw_entry']}\n\nWrite 2 questions (one per line):",
                system_spec=q_gen_sys,
            )
            for ent in entries
        ]
        q_outs = _batched_greedy_generate(
            model,
            tokenizer,
            q_prompts,
            max_input_len=768,
            max_new_tokens=72,
            pad_id=pad_id,
            stop_ids=stop_ids,
            eos_arg=eos_arg,
            dev=dev,
            batch_size=8,
        )
        for idx, (raw_q_txt, _) in enumerate(q_outs):
            ent = entries[idx]
            cand_qs: list[str] = []
            for ln in raw_q_txt.splitlines():
                cl = re.sub(r"^(?:\d+[.)]|[-*]|Q\d*:)\s*", "", ln.strip()).strip()
                if len(cl) >= 15 and "?" in cl:
                    leaked = sum(1 for tok in ent["check_tokens"] if tok.lower() in cl.lower())
                    if leaked == 0 or len(ent["check_tokens"]) == 0:
                        cand_qs.append(cl)
                if len(cand_qs) >= 2:
                    break
            generated_q_lists[idx] = cand_qs

    all_q_jobs: list[tuple[int, str, str]] = []
    entry_questions: list[list[str]] = []
    for idx, ent in enumerate(entries):
        cand_qs = list(generated_q_lists[idx])
        fallback_qs = [
            f"What are the exact technical parameters, codes, or commands for {ent['topic']} ({ent['context_title']})?",
            f"How do I configure or run {ent['topic']} according to the {ent['context_title']} specification?",
            f"Give the exact specification values and command syntax for {ent['topic']}.",
        ]
        for fq in fallback_qs:
            if len(cand_qs) < 3 and fq not in cand_qs:
                cand_qs.append(fq)
        qs_for_ent = cand_qs[:3]
        entry_questions.append(qs_for_ent)

        focused_sys = _build_focused_doc_system(
            spec_text,
            ent["context_title"],
            ent["raw_entry"],
            include_rule=True,
        )
        for q_str in qs_for_ent:
            all_q_jobs.append((idx, q_str, focused_sys))

    qa_by_entry: list[list[tuple[str, str]]] = [[] for _ in entries]
    if is_tiny_vocab:
        for idx, q_str, _ in all_q_jobs:
            ent = entries[idx]
            qa_by_entry[idx].append((q_str, f"{ent['topic']}: {ent['raw_entry']}"))
    else:
        ans_prompts = [
            _format_chat_or_plain(tokenizer, q_str, system_spec=f_sys) for (_, q_str, f_sys) in all_q_jobs
        ]
        ans_outs = _batched_greedy_generate(
            model,
            tokenizer,
            ans_prompts,
            max_input_len=1536,
            max_new_tokens=68,
            pad_id=pad_id,
            stop_ids=stop_ids,
            eos_arg=eos_arg,
            dev=dev,
            batch_size=8,
        )
        for (idx, q_str, _), (ans_str, _) in zip(all_q_jobs, ans_outs):
            ent = entries[idx]
            missing = [ct for ct in ent["check_tokens"] if ct.lower() not in ans_str.lower()]
            if missing or not ans_str:
                ans_str = f"{ent['topic']}: {ent['raw_entry']}"
            qa_by_entry[idx].append((q_str, ans_str))

    curriculum: list[dict[str, Any]] = []
    for idx, ent in enumerate(entries):
        qas = qa_by_entry[idx]
        audit_qs = [qas[0][0]]
        if len(qas) >= 2:
            audit_qs.append(qas[1][0])
        curriculum.append(
            {
                "entry_idx": ent["idx"],
                "topic": ent["topic"],
                "context_title": ent["context_title"],
                "raw_entry": ent["raw_entry"],
                "check_tokens": ent["check_tokens"],
                "qa_pairs": qas,
                "audit_questions": audit_qs,
            }
        )
    return curriculum


@torch.no_grad()
def _autonomous_doc_self_audit(
    model: nn.Module,
    tokenizer: Any,
    doc_curriculum: list[dict[str, Any]],
    *,
    pad_id: int,
    stop_ids: list[int],
    eos_arg: int | list[int] | None,
    dev: torch.device,
) -> dict[str, Any]:
    """Zero-context student self-audit across 2 phrasing variants per atomic `--docs` entry."""
    if not doc_curriculum:
        return {
            "mastered_count": 0,
            "total_entries": 0,
            "self_audit_pct": 100.0,
            "mastered_indices": [],
            "residual_indices": [],
            "anchor_rollouts": {},
        }

    flat_prompts: list[str] = []
    flat_map: list[tuple[int, str]] = []
    for idx, item in enumerate(doc_curriculum):
        for q_str in item["audit_questions"]:
            flat_prompts.append(_format_chat_or_plain(tokenizer, q_str, system_spec=None))
            flat_map.append((idx, q_str))

    audit_max_new = 8 if int(getattr(model.config, "vocab_size", 32000)) < 2000 else 72
    flat_outs = _batched_greedy_generate(
        model,
        tokenizer,
        flat_prompts,
        max_input_len=512,
        max_new_tokens=audit_max_new,
        pad_id=pad_id,
        stop_ids=stop_ids,
        eos_arg=eos_arg,
        dev=dev,
        batch_size=12,
    )

    per_entry_passes: dict[int, list[bool]] = {i: [] for i in range(len(doc_curriculum))}
    anchor_rollouts: dict[int, tuple[str, torch.Tensor]] = {}
    for (e_idx, q_str), (reply, tail_ids) in zip(flat_map, flat_outs):
        chk = doc_curriculum[e_idx]["check_tokens"]
        ok = all(ct.lower() in reply.lower() for ct in chk)
        per_entry_passes[e_idx].append(ok)
        if ok and e_idx not in anchor_rollouts and tail_ids.numel() >= 2:
            anchor_rollouts[e_idx] = (q_str, tail_ids)

    mastered_indices: list[int] = []
    residual_indices: list[int] = []
    for idx in range(len(doc_curriculum)):
        flags = per_entry_passes[idx]
        if flags and all(flags):
            mastered_indices.append(idx)
        else:
            residual_indices.append(idx)

    return {
        "mastered_count": len(mastered_indices),
        "total_entries": len(doc_curriculum),
        "self_audit_pct": round(100.0 * len(mastered_indices) / float(len(doc_curriculum)), 2),
        "mastered_indices": mastered_indices,
        "residual_indices": residual_indices,
        "anchor_rollouts": anchor_rollouts,
    }


def _train_and_fold_subspace_pass(
    *,
    target_lm: nn.Module,
    p_slice_dev: torch.Tensor | None,
    is_width_outpaint: bool,
    allowed_layers: set[int] | None,
    d_target: int,
    rank: int,
    compile_steps: int,
    lr: float,
    anchor_weight: float,
    train_items: list[dict[str, Any]],
    anchor_items: list[dict[str, Any]],
    pad_id: int,
    dev: torch.device,
    use_amp: bool,
    seed: int,
) -> tuple[float, float, float, int]:
    """Train one low-rank orthogonal (or layer-subset/native) pass and fold deltas directly into `nn.Linear` weights."""
    eff_rank = max(2, int(rank))
    d_slice = int(p_slice_dev.shape[1]) if (is_width_outpaint and p_slice_dev is not None) else 0
    eff_extra_rank = min(eff_rank, d_slice) if (is_width_outpaint and d_slice > 0) else eff_rank
    scaling = 2.0

    hooks: list[torch.utils.hooks.RemovableHandle] = []
    trainable_params: list[nn.Parameter] = []
    fold_records: list[tuple[nn.Linear, str, nn.Parameter, nn.Parameter]] = []

    g_init = torch.Generator(device="cpu").manual_seed(int(seed) + 17)
    writer_leaves = {"o_proj", "down_proj"}
    reader_leaves = {"q_proj", "k_proj", "v_proj", "gate_proj", "up_proj"}

    for mod_path, mod in target_lm.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        leaf = mod_path.rsplit(".", 1)[-1]
        if leaf not in (writer_leaves | reader_leaves):
            continue

        if allowed_layers is not None:
            m_lay = re.search(r"\blayers\.(\d+)\.", mod_path)
            if m_lay is None or int(m_lay.group(1)) not in allowed_layers:
                continue

        in_f = int(mod.in_features)
        out_f = int(mod.out_features)

        if is_width_outpaint and p_slice_dev is not None:
            if leaf in writer_leaves and out_f == d_target:
                a_init = torch.randn((eff_extra_rank, in_f), generator=g_init) * (1.0 / math.sqrt(in_f))
                b_init = torch.zeros((d_slice, eff_extra_rank), dtype=torch.float32)
                p_a = nn.Parameter(a_init.to(dev))
                p_b = nn.Parameter(b_init.to(dev))
                trainable_params.extend([p_a, p_b])
                fold_records.append((mod, "ortho_write", p_a, p_b))

                def _w_hook(
                    _m: nn.Module,
                    inputs: tuple[torch.Tensor, ...],
                    output: torch.Tensor,
                    _a: nn.Parameter = p_a,
                    _b: nn.Parameter = p_b,
                    _pp: torch.Tensor = p_slice_dev,
                ) -> torch.Tensor:
                    x_f = inputs[0].float()
                    dy = ((x_f @ _a.T) @ _b.T) @ _pp.T * scaling
                    return output + dy.to(output.dtype)

                hooks.append(mod.register_forward_hook(_w_hook))
                continue

            if leaf in reader_leaves and in_f == d_target:
                a_init = torch.randn((eff_extra_rank, d_slice), generator=g_init) * (
                    1.0 / math.sqrt(max(1, d_slice))
                )
                b_init = torch.zeros((out_f, eff_extra_rank), dtype=torch.float32)
                p_a = nn.Parameter(a_init.to(dev))
                p_b = nn.Parameter(b_init.to(dev))
                trainable_params.extend([p_a, p_b])
                fold_records.append((mod, "ortho_read", p_a, p_b))

                def _r_hook(
                    _m: nn.Module,
                    inputs: tuple[torch.Tensor, ...],
                    output: torch.Tensor,
                    _a: nn.Parameter = p_a,
                    _b: nn.Parameter = p_b,
                    _pp: torch.Tensor = p_slice_dev,
                ) -> torch.Tensor:
                    x_perp = inputs[0].float() @ _pp
                    dy = ((x_perp @ _a.T) @ _b.T) * scaling
                    return output + dy.to(output.dtype)

                hooks.append(mod.register_forward_hook(_r_hook))
                continue

        if leaf == "lm_head":
            continue
        a_init = torch.randn((eff_rank, in_f), generator=g_init) * (1.0 / math.sqrt(in_f))
        b_init = torch.zeros((out_f, eff_rank), dtype=torch.float32)
        p_a = nn.Parameter(a_init.to(dev))
        p_b = nn.Parameter(b_init.to(dev))
        trainable_params.extend([p_a, p_b])
        fold_records.append((mod, "standard", p_a, p_b))

        def _s_hook(
            _m: nn.Module,
            inputs: tuple[torch.Tensor, ...],
            output: torch.Tensor,
            _a: nn.Parameter = p_a,
            _b: nn.Parameter = p_b,
        ) -> torch.Tensor:
            x_f = inputs[0].float()
            dy = ((x_f @ _a.T) @ _b.T) * scaling
            return output + dy.to(output.dtype)

        hooks.append(mod.register_forward_hook(_s_hook))

    @torch.no_grad()
    def _eval_kl(items_list: list[dict[str, Any]]) -> float:
        if not items_list:
            return 0.0
        kl_sum = 0.0
        tok_cnt = 0
        for s0 in range(0, len(items_list), 4):
            ch = items_list[s0 : s0 + 4]
            slices = _forward_batched_response_logits(
                target_lm, ch, pad_id, dev, use_amp=use_amp, seq_key="s_full"
            )
            for it, sl in zip(ch, slices):
                s_lp = F.log_softmax(sl, dim=-1).gather(-1, it["top_idx"])
                tp = it["top_probs"]
                kl_sum += float((tp * (tp.clamp(min=1e-8).log() - s_lp)).sum().item())
                tok_cnt += int(it["r_len"])
        return round(kl_sum / float(max(1, tok_cnt)), 5)

    try:
        kl_before = _eval_kl(train_items)
        if compile_steps > 0 and train_items and trainable_params:
            with torch.enable_grad():
                opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                    opt, T_max=compile_steps, eta_min=lr * 0.15
                )
                bsz = min(4, len(train_items))
                for step_i in range(compile_steps):
                    opt.zero_grad(set_to_none=True)
                    b_chunk = [
                        train_items[(step_i * bsz + j) % len(train_items)] for j in range(bsz)
                    ]
                    s_slices = _forward_batched_response_logits(
                        target_lm, b_chunk, pad_id, dev, use_amp=use_amp, seq_key="s_full"
                    )
                    loss = torch.zeros((), device=dev, dtype=torch.float32)
                    for it, sl in zip(b_chunk, s_slices):
                        logp = F.log_softmax(sl, dim=-1)
                        top_lp = logp.gather(-1, it["top_idx"])
                        tp = it["top_probs"]
                        kl_l = (tp * (tp.clamp(min=1e-8).log() - top_lp)).sum(dim=-1).mean()
                        ce_l = F.nll_loss(logp, it["resp_ids"])
                        w_ce = float(it["ce_weight"])
                        w_item = float(it.get("priority", 1.0))
                        loss = loss + w_item * ((1.0 - w_ce) * kl_l + w_ce * ce_l) / float(bsz)

                    if anchor_items and anchor_weight > 0.0:
                        n_anch_batch = min(2, len(anchor_items))
                        a_batch = [
                            anchor_items[(step_i * n_anch_batch + aj) % len(anchor_items)]
                            for aj in range(n_anch_batch)
                        ]
                        a_slices = _forward_batched_response_logits(
                            target_lm, a_batch, pad_id, dev, use_amp=use_amp, seq_key="s_full"
                        )
                        a_kl_acc = torch.zeros((), device=dev, dtype=torch.float32)
                        for anch, a_sl in zip(a_batch, a_slices):
                            a_lp = F.log_softmax(a_sl, dim=-1).gather(-1, anch["top_idx"])
                            atp = anch["top_probs"]
                            a_kl_acc = a_kl_acc + (atp * (atp.clamp(min=1e-8).log() - a_lp)).sum(
                                dim=-1
                            ).mean()
                        loss = loss + float(anchor_weight) * (a_kl_acc / float(len(a_batch)))

                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                    opt.step()
                    sched.step()

        kl_after = _eval_kl(train_items)
        anchor_kl = _eval_kl(anchor_items)
    finally:
        for h in hooks:
            h.remove()

    with torch.no_grad():
        for mod, mode, p_a, p_b in fold_records:
            if mode == "ortho_write":
                assert p_slice_dev is not None
                dw = (p_slice_dev @ p_b.detach().float() @ p_a.detach().float()) * scaling
            elif mode == "ortho_read":
                assert p_slice_dev is not None
                dw = (p_b.detach().float() @ p_a.detach().float() @ p_slice_dev.T) * scaling
            else:
                dw = (p_b.detach().float() @ p_a.detach().float()) * scaling
            mod.weight.data.add_(dw.to(device=mod.weight.device, dtype=mod.weight.dtype))

    return kl_before, kl_after, anchor_kl, eff_extra_rank


def outpaint_causal_lm(
    *,
    guide_lm: nn.Module | None,
    target_lm: nn.Module,
    family: str,
    tokenizer: Any,
    spec_text: str,
    docs_text: str = "",
    docs_files: list[str] | None = None,
    d_guide_override: int | None = None,
    l_guide_override: int | None = None,
    teacher_lm: nn.Module | None = None,
    skip_warm_start: bool = False,
    rank: int = 12,
    compile_steps: int = 28,
    num_probes: int = 14,
    lr: float = 5.5e-4,
    anchor_weight: float = 0.65,
    recursive_rounds: int | None = None,
    seed: int = 42,
    device: torch.device | str = "cuda",
) -> OutpaintReport:
    """Unified recursive weight-filling & residual-packing engine across width expansion, depth expansion, & compression."""
    t0 = time.time()
    dev = torch.device(device)
    use_amp = dev.type == "cuda"
    lm_dt = torch.bfloat16 if dev.type == "cuda" else torch.float32

    d_target = int(target_lm.config.hidden_size)
    l_target = int(target_lm.config.num_hidden_layers)
    d_guide = (
        int(d_guide_override)
        if d_guide_override is not None
        else (int(guide_lm.config.hidden_size) if guide_lm is not None else d_target)
    )
    l_guide = (
        int(l_guide_override)
        if l_guide_override is not None
        else (int(guide_lm.config.num_hidden_layers) if guide_lm is not None else l_target)
    )

    if guide_lm is not None and (not skip_warm_start) and (d_target != d_guide or l_target != l_guide):
        warm_start_target_from_guide(guide_lm, target_lm, family, family, seed=seed)

    if getattr(tokenizer, "pad_token_id", None) is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
    pad_id = int(tokenizer.pad_token_id or 0)
    stop_ids = get_stop_token_ids(tokenizer)
    eos_arg: int | list[int] | None = stop_ids if stop_ids else getattr(tokenizer, "eos_token_id", None)

    is_compression = (d_target < d_guide) or (l_target < l_guide)
    is_width_outpaint = (d_target > d_guide) and (not is_compression)
    is_depth_outpaint = (not is_width_outpaint) and (not is_compression) and (l_target > l_guide)
    has_docs = bool(docs_text.strip())
    d_extra = max(0, d_target - d_guide)

    # When compressing, record teacher rollouts & target distributions from the uncompressed guide before moving target to GPU
    ext_teacher = teacher_lm if teacher_lm is not None else (guide_lm if is_compression else None)
    use_external_teacher = ext_teacher is not None and (ext_teacher is not target_lm)
    if use_external_teacher:
        assert ext_teacher is not None
        active_teacher = ext_teacher.to(device=dev, dtype=lm_dt).eval()
        active_teacher.requires_grad_(False)
    else:
        target_lm = target_lm.to(device=dev, dtype=lm_dt).eval()
        target_lm.requires_grad_(False)
        active_teacher = target_lm

    slices_cpu: list[torch.Tensor] = []
    max_ortho_err = 0.0
    max_cross_slice_err = 0.0
    slice_widths: list[int] = []

    anchored_depths: set[int] = set()
    interstitial_layers: list[int] = []
    if is_depth_outpaint and l_guide >= 2:
        for g_idx in range(l_guide):
            mapped = int(round(g_idx * (l_target - 1) / float(l_guide - 1)))
            anchored_depths.add(mapped)
        interstitial_layers = sorted(idx for idx in range(l_target) if idx not in anchored_depths)
    elif is_depth_outpaint:
        interstitial_layers = list(range(l_target))

    # Build unified per-round schedule: list of `(p_slice_cpu | None, allowed_layers | None)`
    round_schedule: list[tuple[torch.Tensor | None, set[int] | None]] = []
    if is_width_outpaint:
        if recursive_rounds is not None:
            planned_w_rounds = max(1, int(recursive_rounds))
        elif has_docs and d_extra >= 128:
            planned_w_rounds = min(4, max(2, d_extra // 170))
        else:
            planned_w_rounds = 1
        _, slices_cpu, ortho_stats = partition_orthogonal_complement_slices(
            d_guide=d_guide, d_target=d_target, num_slices=planned_w_rounds, seed=seed
        )
        max_ortho_err = float(ortho_stats["max_p_iso_t_p_slice_err"])
        max_cross_slice_err = float(ortho_stats["max_cross_slice_err"])
        slice_widths = list(ortho_stats["slice_widths"])
        round_schedule = [(sl, None) for sl in slices_cpu]
    elif is_depth_outpaint:
        want_multi_depth = (
            (int(recursive_rounds) > 1)
            if recursive_rounds is not None
            else (has_docs and len(interstitial_layers) >= 2)
        )
        if want_multi_depth and len(interstitial_layers) >= 2:
            round_schedule = [
                (None, set(interstitial_layers[0::2])),
                (None, set(interstitial_layers[1::2])),
                (None, set(interstitial_layers)),
            ]
        else:
            round_schedule = [(None, set(interstitial_layers) if interstitial_layers else None)]
    elif is_compression:
        want_multi_comp = (int(recursive_rounds) > 1) if recursive_rounds is not None else (l_target >= 4)
        if want_multi_comp and l_target >= 2:
            mid_l = max(1, l_target // 2)
            round_schedule = [
                (None, set(range(0, mid_l))),
                (None, set(range(mid_l, l_target))),
                (None, set(range(0, l_target))),
            ]
        else:
            round_schedule = [(None, set(range(0, l_target)))]
    else:
        round_schedule = [(None, None)]

    full_context_parts = [spec_text.strip()]
    if has_docs:
        full_context_parts.append("## Reference Documentation\n\n" + docs_text.strip())
    teacher_system = "\n\n".join(p for p in full_context_parts if p)

    is_tiny_vocab_model = int(getattr(active_teacher.config, "vocab_size", 32000)) < 2000
    max_new_tokens = 8 if is_tiny_vocab_model else 72
    max_t_ctx = min(
        8192,
        max(
            256 if is_tiny_vocab_model else 2048,
            int(getattr(active_teacher.config, "max_position_embeddings", 8192)) - max_new_tokens - 64,
        ),
    )
    top_k_distill = 32

    @torch.no_grad()
    def _make_distill_item_on(
        model_for_logits: nn.Module,
        t_pref_str: str,
        s_pref_str: str,
        resp_ids_1d: torch.Tensor,
        ce_weight: float,
    ) -> dict[str, Any] | None:
        if resp_ids_1d.numel() < 2:
            return None
        orig_tr = getattr(tokenizer, "truncation_side", "right")
        tokenizer.truncation_side = "left"
        try:
            t_pref_ids = tokenizer(
                t_pref_str, truncation=True, max_length=max_t_ctx, return_tensors="pt"
            )["input_ids"].to(dev)
            s_pref_ids = tokenizer(
                s_pref_str, truncation=True, max_length=512, return_tensors="pt"
            )["input_ids"].to(dev)
        finally:
            tokenizer.truncation_side = orig_tr
        resp = resp_ids_1d.unsqueeze(0).to(dev)
        t_full = torch.cat([t_pref_ids, resp], dim=1)
        s_full = torch.cat([s_pref_ids, resp], dim=1)
        r_len = int(resp.shape[1])
        t_logits = _forward_batched_response_logits(
            model_for_logits,
            [{"t_full": t_full, "r_len": r_len}],
            pad_id,
            dev,
            use_amp=use_amp,
            seq_key="t_full",
        )[0]
        t_probs_full = F.softmax(t_logits, dim=-1)
        top_probs, top_idx = torch.topk(
            t_probs_full, k=min(top_k_distill, t_probs_full.shape[-1]), dim=-1
        )
        top_probs = top_probs / top_probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        return {
            "s_full": s_full,
            "l_sp": int(s_pref_ids.shape[1]),
            "r_len": r_len,
            "resp_ids": resp_ids_1d.to(dev),
            "top_idx": top_idx.detach(),
            "top_probs": top_probs.detach(),
            "ce_weight": float(ce_weight),
        }

    # 1. Pretrained capability preservation anchors (broader multi-skill bank when compressing)
    raw_anchor_bank = _COMPRESSION_MULTI_SKILL_QUERIES if is_compression else _PRESERVATION_ANCHOR_QUERIES
    anchor_query_bank = raw_anchor_bank[:2] if is_tiny_vocab_model else raw_anchor_bank
    base_anchors: list[dict[str, Any]] = []
    anchor_prompts = [_format_chat_or_plain(tokenizer, aq, system_spec=None) for aq in anchor_query_bank]
    anchor_outs = _batched_greedy_generate(
        active_teacher,
        tokenizer,
        anchor_prompts,
        max_input_len=512,
        max_new_tokens=8 if is_tiny_vocab_model else (72 if is_compression else 64),
        pad_id=pad_id,
        stop_ids=stop_ids,
        eos_arg=eos_arg,
        dev=dev,
        batch_size=6 if is_compression else 4,
    )
    anchor_ce_w = 0.10 if is_compression else 0.0
    for a_pref, (_, resp_1d) in zip(anchor_prompts, anchor_outs):
        it = _make_distill_item_on(active_teacher, a_pref, a_pref, resp_1d, ce_weight=anchor_ce_w)
        if it is not None:
            base_anchors.append(it)

    # 2. Autonomous focused `--docs` curriculum synthesis (decomposed atomic entries)
    doc_curriculum: list[dict[str, Any]] = []
    entry_distill_map: dict[int, list[dict[str, Any]]] = {}
    if has_docs:
        doc_curriculum = synthesize_autonomous_doc_curriculum(
            active_teacher,
            tokenizer,
            spec_text,
            docs_text,
            pad_id=pad_id,
            stop_ids=stop_ids,
            eos_arg=eos_arg,
            dev=dev,
            max_entries=20,
        )
        for c_ent in doc_curriculum:
            e_idx = int(c_ent["entry_idx"])
            focused_sys = _build_focused_doc_system(
                spec_text,
                c_ent["context_title"],
                c_ent["raw_entry"],
                include_rule=False,
            )
            items_for_e: list[dict[str, Any]] = []
            for q_str, a_str in c_ent["qa_pairs"]:
                t_pref = _format_chat_or_plain(tokenizer, q_str, system_spec=focused_sys)
                s_pref = _format_chat_or_plain(tokenizer, q_str, system_spec=None)
                a_ids = tokenizer(
                    a_str + (tokenizer.eos_token or ""),
                    add_special_tokens=False,
                    truncation=True,
                    max_length=140,
                    return_tensors="pt",
                )["input_ids"][0]
                it = _make_distill_item_on(active_teacher, t_pref, s_pref, a_ids, ce_weight=0.65)
                if it is not None:
                    items_for_e.append(it)
            entry_distill_map[e_idx] = items_for_e

    # 3. Explicit spec calibration pairs + synthetic spec behavioral rollouts
    spec_skill_items: list[dict[str, Any]] = []
    explicit_pairs = extract_spec_calibration_pairs(spec_text)
    for q_str, a_str in explicit_pairs[:12]:
        t_pref = _format_chat_or_plain(tokenizer, q_str, system_spec=teacher_system)
        s_pref = _format_chat_or_plain(tokenizer, q_str, system_spec=None)
        a_ids = tokenizer(
            a_str + (tokenizer.eos_token or ""),
            add_special_tokens=False,
            truncation=True,
            max_length=160,
            return_tensors="pt",
        )["input_ids"][0]
        it = _make_distill_item_on(active_teacher, t_pref, s_pref, a_ids, ce_weight=0.55)
        if it is not None:
            spec_skill_items.append(it)

    n_synth_q = (
        2
        if is_tiny_vocab_model
        else (
            max(4, min(6, num_probes - len(explicit_pairs)))
            if doc_curriculum
            else max(4, num_probes - len(explicit_pairs) // 2)
        )
    )
    spec_qs = build_synthetic_spec_queries(spec_text, num_queries=n_synth_q, seed=seed)
    if spec_qs:
        torch.manual_seed(seed)
        t_prefs = [_format_chat_or_plain(tokenizer, sq, system_spec=teacher_system) for sq in spec_qs]
        s_prefs = [_format_chat_or_plain(tokenizer, sq, system_spec=None) for sq in spec_qs]
        s_outs = _batched_greedy_generate(
            active_teacher,
            tokenizer,
            t_prefs,
            max_input_len=max_t_ctx,
            max_new_tokens=max_new_tokens,
            pad_id=pad_id,
            stop_ids=stop_ids,
            eos_arg=eos_arg,
            dev=dev,
            batch_size=6,
        )
        for t_p, s_p, (_, r_1d) in zip(t_prefs, s_prefs, s_outs):
            it = _make_distill_item_on(active_teacher, t_p, s_p, r_1d, ce_weight=0.20)
            if it is not None:
                spec_skill_items.append(it)

    if use_external_teacher:
        active_teacher.cpu()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        target_lm = target_lm.to(device=dev, dtype=lm_dt).eval()
        target_lm.requires_grad_(False)

    @torch.no_grad()
    def _per_item_student_kls(items_list: list[dict[str, Any]]) -> list[float]:
        out_kls: list[float] = []
        for s0 in range(0, len(items_list), 4):
            ch = items_list[s0 : s0 + 4]
            slices = _forward_batched_response_logits(
                target_lm, ch, pad_id, dev, use_amp=use_amp, seq_key="s_full"
            )
            for it, sl in zip(ch, slices):
                s_lp = F.log_softmax(sl, dim=-1).gather(-1, it["top_idx"])
                tp = it["top_probs"]
                kl_tok = float((tp * (tp.clamp(min=1e-8).log() - s_lp)).sum().item()) / max(
                    1, int(it["r_len"])
                )
                out_kls.append(kl_tok)
        return out_kls

    all_doc_items = [it for items in entry_distill_map.values() for it in items]
    total_probe_count = len(all_doc_items) + len(spec_skill_items)
    self_audit_trace: list[float] = []
    executed_layer_groups: list[list[int]] = []
    executed_rounds = 0
    total_steps_executed = 0
    first_kl_before: float | None = None
    final_kl_after = 0.0
    final_anchor_kl = 0.0
    used_rank = int(rank)

    run_multi_round_loop = len(round_schedule) > 1

    # 4. Execute Unified Multi-Round Recursive Weight-Filling Loop (width slices, interstitial depth slices, or compression blocks)
    if run_multi_round_loop:
        audit_state = _autonomous_doc_self_audit(
            target_lm,
            tokenizer,
            doc_curriculum,
            pad_id=pad_id,
            stop_ids=stop_ids,
            eos_arg=eos_arg,
            dev=dev,
        )
        if doc_curriculum:
            self_audit_trace.append(float(audit_state["self_audit_pct"]))
        locked_doc_anchors: dict[int, dict[str, Any]] = {}
        did_full_mastery_polish = False

        for r_idx, (p_sl_cpu, allowed_set) in enumerate(round_schedule):
            round_num = r_idx + 1
            residual_ids = list(audit_state["residual_indices"])
            mastered_ids = list(audit_state["mastered_indices"])
            is_polish_round = False

            for m_id in mastered_ids:
                if m_id not in locked_doc_anchors and m_id in audit_state["anchor_rollouts"]:
                    q_str, resp_ids = audit_state["anchor_rollouts"][m_id]
                    s_pref = _format_chat_or_plain(tokenizer, q_str, system_spec=None)
                    anch_it = _make_distill_item_on(target_lm, s_pref, s_pref, resp_ids, ce_weight=0.0)
                    if anch_it is not None:
                        locked_doc_anchors[m_id] = anch_it

            round_train_items: list[dict[str, Any]] = []
            if is_compression:
                # Median-KL skill split: low-KL skills lock as anchors (+ light rehearsal), high-KL skills re-pack at 1.45x
                cur_kls = _per_item_student_kls(base_anchors)
                med_kl = sorted(cur_kls)[len(cur_kls) // 2] if cur_kls else 0.0
                low_kl_anchors: list[dict[str, Any]] = []
                for b_it, kv in zip(base_anchors, cur_kls):
                    if kv <= med_kl:
                        anch_copy = dict(b_it)
                        anch_copy["ce_weight"] = 0.0
                        low_kl_anchors.append(anch_copy)
                        reh = dict(b_it)
                        reh["priority"] = 0.55
                        round_train_items.append(reh)
                    else:
                        hi = dict(b_it)
                        hi["priority"] = 1.45
                        round_train_items.extend([hi, hi])
                for e_id in residual_ids:
                    for it in entry_distill_map.get(e_id, []):
                        c_it = dict(it)
                        c_it["priority"] = 1.6 if r_idx > 0 else 1.25
                        round_train_items.extend([c_it, c_it] if r_idx > 0 else [c_it])
                for m_id in mastered_ids:
                    if entry_distill_map.get(m_id):
                        c_it = dict(entry_distill_map[m_id][0])
                        c_it["priority"] = 0.45
                        round_train_items.append(c_it)
                for s_it in spec_skill_items:
                    c_it = dict(s_it)
                    c_it["priority"] = 0.90
                    round_train_items.append(c_it)
                active_anchors = low_kl_anchors + list(locked_doc_anchors.values())
                eff_steps = max(1, int(compile_steps))
                eff_lr = 7.2e-4 if r_idx < 2 else 5.5e-4
                eff_anchor_w = min(anchor_weight, 0.55)
                slice_rank = int(rank) if is_tiny_vocab_model else max(int(rank), 24)
            elif not doc_curriculum:
                # Multi-slice width or depth expansion without parsed atomic `--docs` entries:
                # train every scheduled orthogonal slice / interstitial layer group on spec & doc items.
                for s_it in list(all_doc_items) + list(spec_skill_items):
                    c_it = dict(s_it)
                    c_it["priority"] = 1.0
                    round_train_items.append(c_it)
                active_anchors = list(base_anchors)
                eff_steps = max(1, int(compile_steps))
                eff_lr = (6.5e-4 if r_idx < 2 else 5.0e-4) if is_width_outpaint else lr
                eff_anchor_w = anchor_weight
                slice_rank = (
                    min(int(rank), int(p_sl_cpu.shape[1]))
                    if (is_width_outpaint and p_sl_cpu is not None)
                    else int(rank)
                )
            else:
                if residual_ids:
                    for e_id in residual_ids:
                        for it in entry_distill_map.get(e_id, []):
                            c_it = dict(it)
                            c_it["priority"] = 1.6 if r_idx > 0 else 1.15
                            round_train_items.extend([c_it, c_it] if r_idx > 0 else [c_it])
                    for m_id in mastered_ids:
                        if entry_distill_map.get(m_id):
                            c_it = dict(entry_distill_map[m_id][0])
                            c_it["priority"] = 0.45
                            round_train_items.append(c_it)
                    for s_it in spec_skill_items:
                        c_it = dict(s_it)
                        c_it["priority"] = 0.85 if r_idx == 0 else 0.55
                        round_train_items.append(c_it)
                    eff_steps = max(1, int(compile_steps))
                    eff_lr = (
                        (7.0e-4 if r_idx < 2 else 5.8e-4)
                        if is_width_outpaint
                        else (6.5e-4 if r_idx < 2 else 4.2e-4)
                    )
                else:
                    if did_full_mastery_polish:
                        break
                    for e_id in entry_distill_map:
                        if entry_distill_map[e_id]:
                            c_it = dict(entry_distill_map[e_id][0])
                            c_it["priority"] = 0.5
                            round_train_items.append(c_it)
                    for s_it in spec_skill_items:
                        c_it = dict(s_it)
                        c_it["priority"] = 0.8
                        round_train_items.append(c_it)
                    eff_steps = min(10, max(2 if is_tiny_vocab_model else 6, int(compile_steps) // 3))
                    eff_lr = 3.2e-4
                    did_full_mastery_polish = True
                    is_polish_round = True
                active_anchors = base_anchors + list(locked_doc_anchors.values())
                eff_anchor_w = anchor_weight
                base_r = int(rank) if is_tiny_vocab_model else max(int(rank), 20)
                slice_rank = (
                    min(base_r, int(p_sl_cpu.shape[1]))
                    if (is_width_outpaint and p_sl_cpu is not None)
                    else base_r
                )

            rng = random.Random(int(seed) + 1000 + round_num)
            rng.shuffle(round_train_items)
            p_slice_dev = (
                p_sl_cpu.to(device=dev, dtype=torch.float32)
                if (is_width_outpaint and p_sl_cpu is not None)
                else None
            )

            prev_audit_state = audit_state
            pre_polish_snapshot: dict[str, torch.Tensor] | None = None
            if is_polish_round and doc_curriculum:
                pre_polish_snapshot = {
                    name: mod.weight.detach().clone()
                    for name, mod in target_lm.named_modules()
                    if isinstance(mod, nn.Linear)
                }

            kl_b, kl_a, a_kl, used_rank = _train_and_fold_subspace_pass(
                target_lm=target_lm,
                p_slice_dev=p_slice_dev,
                is_width_outpaint=is_width_outpaint,
                allowed_layers=allowed_set,
                d_target=d_target,
                rank=slice_rank,
                compile_steps=eff_steps,
                lr=eff_lr,
                anchor_weight=eff_anchor_w,
                train_items=round_train_items,
                anchor_items=active_anchors,
                pad_id=pad_id,
                dev=dev,
                use_amp=use_amp,
                seed=int(seed) + round_num * 37,
            )
            if first_kl_before is None:
                first_kl_before = kl_b
            final_kl_after = kl_a
            final_anchor_kl = a_kl
            executed_rounds += 1
            total_steps_executed += eff_steps
            if allowed_set is not None:
                executed_layer_groups.append(sorted(allowed_set))

            audit_state = _autonomous_doc_self_audit(
                target_lm,
                tokenizer,
                doc_curriculum,
                pad_id=pad_id,
                stop_ids=stop_ids,
                eos_arg=eos_arg,
                dev=dev,
            )
            if (
                pre_polish_snapshot is not None
                and float(audit_state["self_audit_pct"]) < float(prev_audit_state["self_audit_pct"])
            ):
                with torch.no_grad():
                    for name, mod in target_lm.named_modules():
                        if isinstance(mod, nn.Linear) and name in pre_polish_snapshot:
                            mod.weight.data.copy_(pre_polish_snapshot[name])
                audit_state = prev_audit_state
            if doc_curriculum:
                self_audit_trace.append(float(audit_state["self_audit_pct"]))
            if (not is_compression) and did_full_mastery_polish and not audit_state["residual_indices"]:
                break

        effective_slice_widths = slice_widths[:executed_rounds] if slice_widths else []
        total_anchors_used = len(base_anchors) + len(locked_doc_anchors)
    else:
        combined_items = (
            (list(base_anchors) + list(all_doc_items) + list(spec_skill_items))
            if is_compression
            else (list(all_doc_items) + list(spec_skill_items))
        )
        rng = random.Random(int(seed) + 505)
        rng.shuffle(combined_items)
        p_sl_single, allowed_single = round_schedule[0]
        p_single_dev = (
            p_sl_single.to(device=dev, dtype=torch.float32)
            if (is_width_outpaint and p_sl_single is not None)
            else None
        )
        eff_lr_single = 6.5e-4 if ((has_docs and is_width_outpaint) or is_compression) else lr
        kl_b, kl_a, a_kl, used_rank = _train_and_fold_subspace_pass(
            target_lm=target_lm,
            p_slice_dev=p_single_dev,
            is_width_outpaint=is_width_outpaint,
            allowed_layers=allowed_single,
            d_target=d_target,
            rank=max(int(rank), 20) if is_compression else rank,
            compile_steps=compile_steps,
            lr=eff_lr_single,
            anchor_weight=anchor_weight,
            train_items=combined_items,
            anchor_items=base_anchors,
            pad_id=pad_id,
            dev=dev,
            use_amp=use_amp,
            seed=seed,
        )
        first_kl_before = kl_b
        final_kl_after = kl_a
        final_anchor_kl = a_kl
        executed_rounds = 1
        total_steps_executed = int(compile_steps)
        effective_slice_widths = slice_widths[:1] if slice_widths else []
        if allowed_single is not None:
            executed_layer_groups.append(sorted(allowed_single))
        total_anchors_used = len(base_anchors)
        if doc_curriculum:
            post_audit = _autonomous_doc_self_audit(
                target_lm,
                tokenizer,
                doc_curriculum,
                pad_id=pad_id,
                stop_ids=stop_ids,
                eos_arg=eos_arg,
                dev=dev,
            )
            self_audit_trace.append(float(post_audit["self_audit_pct"]))

    if dev.type == "cuda":
        torch.cuda.empty_cache()

    if is_width_outpaint and executed_rounds > 1:
        method_name = "recursive_partitioned_orthogonal_width_outpaint"
    elif is_width_outpaint:
        method_name = "subspace_locked_orthogonal_width_outpaint"
    elif is_depth_outpaint and executed_rounds > 1:
        method_name = "recursive_layer_partitioned_depth_outpaint"
    elif is_depth_outpaint:
        method_name = "depth_slid_layer_locked_outpaint"
    elif is_compression:
        method_name = "recursive_compression_residual_packing"
    else:
        method_name = "native_width_docs_context_distill"

    max_any_ortho_err = round(max(max_ortho_err, max_cross_slice_err), 8)
    return OutpaintReport(
        method=method_name,
        subspace_locked=bool(is_width_outpaint or is_depth_outpaint or is_compression),
        d_guide=d_guide,
        d_target=d_target,
        orthogonal_channels=d_extra,
        l_guide=l_guide,
        l_target=l_target,
        rank=used_rank,
        compile_steps=total_steps_executed,
        num_spec_doc_probes=total_probe_count,
        num_preservation_anchors=total_anchors_used,
        docs_files=list(docs_files or []),
        docs_chars=len(docs_text),
        spec_kl_before=float(first_kl_before or 0.0),
        spec_kl_after=final_kl_after,
        anchor_kl_after=final_anchor_kl,
        max_p_t_p_perp_err=round(max_ortho_err, 8),
        outpaint_seconds=round(time.time() - t0, 3),
        recursive_rounds=executed_rounds,
        slice_widths=effective_slice_widths,
        max_cross_slice_err=round(max_cross_slice_err, 8),
        max_orthogonality_error=max_any_ortho_err,
        autonomous_doc_entries=len(doc_curriculum),
        self_audit_trace_pct=self_audit_trace,
        active_layer_groups=executed_layer_groups,
    )
