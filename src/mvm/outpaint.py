"""Subspace-locked recursive orthogonal outpainting & `--docs` context-to-weights absorption (mvm v0.8).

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

import ast
import json
import math
import random
import re
import time
from collections import Counter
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
from .tangent_manifold import (
    interpolate_expanded_depth_coordinate,
    partition_expanded_depth_layers,
)
from .theseus import warm_start_target_from_guide

_DOC_EXTENSIONS: frozenset[str] = frozenset(
    {".md", ".txt", ".json", ".yaml", ".yml", ".py", ".ts", ".js", ".rs", ".sql", ".toml"}
)

_PRESERVATION_ANCHOR_QUERIES: tuple[str, ...] = (
    "Write a Python function `binary_search(xs, target)` returning the index of `target` in sorted list `xs` or -1.",
    "Solve step by step: A train travels 180 km in 2.5 hours. At the same speed, how far does it travel in 4 hours? End with #### <number>.",
    "Write a Python function `is_anagram(a: str, b: str) -> bool` ignoring spaces and case.",
    "Explain why photosynthesis requires both light-dependent reactions and the Calvin cycle.",
    "Solve step by step: A warehouse has 16 racks with 15 boxes each. After shipping 78 boxes, how many boxes remain? End with #### <number>.",
    "Explain why salting icy roads lowers the freezing point of water in two concise sentences.",
)

# Raw non-chat completion anchors guarding few-shot math CoT & Python code-completion modes on chat-templated trunks
_PLAIN_COMPLETION_ANCHOR_PREFIXES: tuple[str, ...] = (
    "Question: A bakery makes 18 trays of 12 muffins each and sells 149 muffins before noon. How many muffins are left?\nAnswer:",
    "Task: Write a Python function to return the sorted intersection of two integer lists without duplicates.\nTests:\nassert intersect_sorted([4, 1, 2, 2], [2, 3, 4]) == [2, 4]\nCode:\n```python\n",
    "```python\ndef count_vowels(text: str) -> int:\n    \"\"\"Return the number of ASCII vowels (a, e, i, o, u) in text, case-insensitive.\"\"\"\n",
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
    grafted_specialists: list[str] = field(default_factory=list)
    verified_consensus_probes: int = 0
    subspace_gains: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _build_orthogonal_basis_with_groups(
    d_guide: int,
    d_target: int,
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """Return `(P_iso, P_perp, col_residue_groups)` where each `P_perp` column lives inside a single residue class `t % d_guide`."""
    if d_target <= d_guide:
        raise ValueError(f"Orthogonal width outpainting requires d_target ({d_target}) > d_guide ({d_guide}).")

    extra = d_target - d_guide
    p_iso = torch.zeros((d_target, d_guide), dtype=torch.float32)

    if extra <= d_guide:
        c_main = math.sqrt(0.85)
        c_twin = math.sqrt(0.15)
        p_perp = torch.zeros((d_target, extra), dtype=torch.float32)
        col_groups: list[int] = []
        for i in range(d_guide):
            if i < extra:
                p_iso[i, i] = c_main
                p_iso[d_guide + i, i] = c_twin
                # Exact 2D planar rotation orthogonal to [c_main, c_twin]: [-c_twin, +c_main]
                p_perp[i, i] = -c_twin
                p_perp[d_guide + i, i] = c_main
                col_groups.append(i)
            else:
                p_iso[i, i] = 1.0
        return p_iso.contiguous(), p_perp.contiguous(), col_groups

    p_perp = torch.zeros((d_target, extra), dtype=torch.float32)
    col_groups = []
    col_ptr = 0
    for g_i in range(d_guide):
        members = list(range(g_i, d_target, d_guide))
        m = len(members)
        inv_sqrt_m = 1.0 / math.sqrt(float(m))
        for t_idx in members:
            p_iso[t_idx, g_i] = inv_sqrt_m
        # Exact orthonormal Helmert contrasts supported strictly on `members` (`RMSNorm` gain is constant per residue class!)
        for r in range(1, m):
            denom = math.sqrt(float(r * (r + 1)))
            for prev_k in range(r):
                p_perp[members[prev_k], col_ptr] = -1.0 / denom
            p_perp[members[r], col_ptr] = float(r) / denom
            col_groups.append(g_i)
            col_ptr += 1

    return p_iso.contiguous(), p_perp.contiguous(), col_groups


def compute_orthogonal_complement_basis(
    d_guide: int,
    d_target: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(P_iso [d_target, d_guide], P_perp [d_target, d_target - d_guide])` with `P_iso.T @ P_perp = 0`."""
    p_iso, p_perp, _ = _build_orthogonal_basis_with_groups(d_guide=d_guide, d_target=d_target)
    return p_iso, p_perp


def partition_orthogonal_complement_slices(
    d_guide: int,
    d_target: int,
    num_slices: int = 1,
    seed: int = 42,
) -> tuple[torch.Tensor, list[torch.Tensor], dict[str, Any]]:
    """Construct `num_slices` mutually orthogonal Haar-rotated slices of `P_perp` (`P_iso.T @ P_k = 0`, `P_j.T @ P_k = 0`).

    Grouping columns by residue class `t % d_guide` and applying independent Haar rotations within each slice ensures
    `P_j.T @ diag(gamma) @ P_k = 0` and `P_k.T @ diag(gamma) @ P_iso = 0` across every coordinate-wise `RMSNorm` layer!
    """
    p_iso, p_perp, col_groups = _build_orthogonal_basis_with_groups(d_guide=d_guide, d_target=d_target)
    d_extra = d_target - d_guide
    eff_slices = max(1, min(int(num_slices), d_extra))

    def _haar_matrix(dim_n: int, gen: torch.Generator) -> torch.Tensor:
        raw_mat = torch.randn((dim_n, dim_n), generator=gen, dtype=torch.float64)
        q_mat, r_mat = torch.linalg.qr(raw_mat)
        d_sign = torch.sign(torch.diag(r_mat))
        d_sign = torch.where(d_sign == 0, torch.ones_like(d_sign), d_sign)
        return (q_mat * d_sign.unsqueeze(0)).to(torch.float32)

    g = torch.Generator(device="cpu").manual_seed(int(seed) + 777)
    by_res_group: dict[int, list[int]] = {}
    for col_i, grp_id in enumerate(col_groups):
        by_res_group.setdefault(grp_id, []).append(col_i)
    unique_groups = sorted(by_res_group.keys())

    slices: list[torch.Tensor] = []
    if eff_slices == 1:
        q_full = _haar_matrix(d_extra, g)
        slices.append((p_perp @ q_full).contiguous())
    elif len(unique_groups) >= eff_slices:
        perm = torch.randperm(len(unique_groups), generator=g).tolist()
        shuffled_groups = [unique_groups[i] for i in perm]
        grp_per_slice = len(shuffled_groups) // eff_slices
        for k in range(eff_slices):
            g0 = k * grp_per_slice
            g1 = len(shuffled_groups) if k == eff_slices - 1 else (k + 1) * grp_per_slice
            col_idxs: list[int] = []
            for gid in shuffled_groups[g0:g1]:
                col_idxs.extend(by_res_group[gid])
            sub_p = p_perp[:, col_idxs]
            q_sub = _haar_matrix(len(col_idxs), g)
            slices.append((sub_p @ q_sub).contiguous())
    else:
        p_perp_rot = (p_perp @ _haar_matrix(d_extra, g)).contiguous()
        slice_width = d_extra // eff_slices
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


def parse_atomic_doc_entries(docs_text: str, *, max_entries: int = 40) -> list[dict[str, Any]]:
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


def _batched_sampled_generate(
    model: nn.Module,
    tokenizer: Any,
    prompts: list[str],
    *,
    num_samples: int,
    temperature: float = 0.65,
    top_p: float = 0.90,
    max_input_len: int,
    max_new_tokens: int,
    pad_id: int,
    stop_ids: list[int],
    eos_arg: int | list[int] | None,
    dev: torch.device,
    batch_size: int = 12,
    seed: int = 42,
) -> list[list[tuple[str, torch.Tensor]]]:
    """Generate `1` greedy + `num_samples - 1` stochastic rollouts per prompt for unsupervised consensus verification."""
    if not prompts or num_samples <= 0:
        return []
    greedy = _batched_greedy_generate(
        model,
        tokenizer,
        prompts,
        max_input_len=max_input_len,
        max_new_tokens=max_new_tokens,
        pad_id=pad_id,
        stop_ids=stop_ids,
        eos_arg=eos_arg,
        dev=dev,
        batch_size=batch_size,
    )
    grouped: list[list[tuple[str, torch.Tensor]]] = [[g_it] for g_it in greedy]
    n_extra = max(0, int(num_samples) - 1)
    if n_extra == 0:
        return grouped

    expanded_prompts: list[str] = []
    prompt_indices: list[int] = []
    for p_idx, p_str in enumerate(prompts):
        for _ in range(n_extra):
            expanded_prompts.append(p_str)
            prompt_indices.append(p_idx)

    orig_side = getattr(tokenizer, "padding_side", "right")
    orig_trunc = getattr(tokenizer, "truncation_side", "right")
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"
    sample_micro_bs = 8
    try:
        for s0 in range(0, len(expanded_prompts), sample_micro_bs):
            torch.manual_seed(int(seed) + 313 + s0 * 97)
            chunk = expanded_prompts[s0 : s0 + sample_micro_bs]
            idx_chunk = prompt_indices[s0 : s0 + sample_micro_bs]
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
                "do_sample": True,
                "temperature": float(temperature),
                "top_p": float(top_p),
                "pad_token_id": pad_id,
            }
            if eos_arg is not None:
                gen_kw["eos_token_id"] = eos_arg
            gen = model.generate(**gen_kw)
            in_len = int(in_ids.shape[1])
            for row_i, p_i in enumerate(idx_chunk):
                tail = gen[row_i, in_len:]
                if stop_ids:
                    for pos, tid in enumerate(tail.tolist()):
                        if tid in stop_ids:
                            tail = tail[:pos]
                            break
                txt = tokenizer.decode(tail, skip_special_tokens=True).strip()
                grouped[p_i].append((txt, tail.detach().clone()))
    finally:
        tokenizer.padding_side = orig_side
        tokenizer.truncation_side = orig_trunc
    return grouped


_CODING_OUTPAINT_PROBES: tuple[str, ...] = (
    "Write a Python function `two_sum_indices(nums: list[int], target: int) -> tuple[int, int] | None` returning indices `(i, j)` with `i < j` and `nums[i] + nums[j] == target`, or `None`.",
    "Write a Python function `first_unique_char(s: str) -> int` returning the 0-based index of the first non-repeating character in `s`, or `-1` if none exists.",
    "Write a Python function `max_subarray_sum(nums: list[int]) -> int` returning the maximum contiguous subarray sum (`0` if `nums` is empty).",
    "Write a Python function `group_by_length(words: list[str]) -> dict[int, list[str]]` grouping strings by their length while preserving input order.",
    "Write a Python function `is_valid_brackets(s: str) -> bool` checking whether `()`, `[]`, and `{}` brackets in `s` are properly balanced and nested.",
    "Write a Python function `rotate_right(xs: list[int], k: int) -> list[int]` returning a new list rotated right by `k` positions (handling empty lists and `k >= len(xs)`).",
    "Write a Python function `longest_common_prefix(strs: list[str]) -> str` returning the longest common prefix string amongst an array of strings.",
    "Write a Python function `run_length_encode(s: str) -> list[tuple[str, int]]` compressing consecutive identical characters into `(char, count)` pairs.",
)

_TOOL_OUTPAINT_PROBES: tuple[tuple[str, bool], ...] = (
    (
        'Available Tools (JSON Schema):\n[{"name": "query_metrics", "parameters": {"type": "object", "properties": '
        '{"service": {"type": "string"}, "window_minutes": {"type": "integer"}}, "required": ["service", "window_minutes"]}}]\n\n'
        'User Request: Fetch p99 metrics for `billing-api` over the last 30 minutes.\nRespond ONLY with valid JSON `{"tool_calls": ...}`.',
        True,
    ),
    (
        'Available Tools (JSON Schema):\n[{"name": "transfer_credits", "parameters": {"type": "object", "properties": '
        '{"from_account": {"type": "string"}, "to_account": {"type": "string"}, "credits": {"type": "number"}}, '
        '"required": ["from_account", "to_account", "credits"]}}]\n\n'
        'User Request: Transfer 125.5 credits from `acct-88` right now (destination account not yet chosen). '
        'If any required parameter is missing, emit `{"tool_calls": []}`.',
        False,
    ),
    (
        'Available Tools (JSON Schema):\n[{"name": "scale_workers", "parameters": {"type": "object", "properties": '
        '{"pool": {"type": "string"}, "replicas": {"type": "integer"}}, "required": ["pool", "replicas"]}}]\n\n'
        'User Request: Scale worker pool `gpu-ingest` to 6 replicas.\nRespond ONLY with valid JSON `{"tool_calls": ...}`.',
        True,
    ),
    (
        'Available Tools (JSON Schema):\n[{"name": "delete_snapshot", "parameters": {"type": "object", "properties": '
        '{"snapshot_id": {"type": "string"}, "confirm": {"type": "boolean"}}, "required": ["snapshot_id", "confirm"]}}]\n\n'
        'User Request: Delete yesterday\'s backup snapshot.\nIf any required identifier is missing, emit `{"tool_calls": []}`.',
        False,
    ),
)


def build_multidomain_outpaint_queries(
    spec_text: str,
    *,
    num_queries: int = 16,
    seed: int = 42,
) -> list[tuple[str, str]]:
    """Build a balanced multi-domain `(domain_tag, query)` curriculum spanning all active skills in `spec_text`."""
    low = spec_text.lower()
    g = random.Random(int(seed) + 911)

    has_tool = any(k in low for k in ("tool_calls", "json schema", "function calling", "available tools"))
    has_math = ("####" in spec_text) or any(k in low for k in ("quantitative", "arithmetic", "math", "word problem"))
    has_code = any(k in low for k in ("python", "def ", "software engineering", "algorithm", "function signature"))
    has_ifeval = any(k in low for k in ("no commas", "lowercase", "bullet", "ifeval", "formatting constraint"))

    pools: list[tuple[str, list[str]]] = []
    if has_code:
        c_list = list(_CODING_OUTPAINT_PROBES)
        g.shuffle(c_list)
        pools.append(("coding", c_list))
    if has_math:
        m_list: list[str] = []
        for i in range(max(6, num_queries)):
            a = g.randint(4, 14)
            b = g.randint(6, 22)
            c = g.randint(3, 11)
            kind = i % 4
            if kind == 0:
                m_list.append(
                    f"Solve step by step and end with `#### <number>`: A cluster runs {a} servers for {b} hours on Monday "
                    f"and {b + 4} hours on Tuesday. Each server-hour uses {c} kWh. How many total kWh are used?"
                )
            elif kind == 1:
                tot = a * b * 4
                m_list.append(
                    f"Solve step by step and end with `#### <number>`: A farm harvests {tot} apples. One quarter are pressed "
                    f"for cider, and {c} boxes of {a} apples each are sold. How many apples remain?"
                )
            elif kind == 2:
                m_list.append(
                    f"Solve step by step and end with `#### <number>`: A cyclist rides {a} km each way to work {c} days a week, "
                    f"plus a {b} km weekend ride. How many km does the cyclist ride in 2 weeks?"
                )
            else:
                m_list.append(
                    f"Solve step by step and end with `#### <number>`: A workshop buys {a} spools of wire at ${b} each and "
                    f"{c} packs of connectors at $9 each, using a $15 coupon. What is the final cost in dollars?"
                )
        pools.append(("math", m_list))
    if has_tool:
        t_list = [q for (q, _) in _TOOL_OUTPAINT_PROBES]
        g.shuffle(t_list)
        pools.append(("tool_json", t_list))
    if has_ifeval:
        if_list = [
            "Explain how binary search works in two short sentences using only lowercase letters and no commas anywhere.",
            "Give exactly 3 bullet points starting with `- ` on database indexing without using any commas.",
            "Write one concise sentence in ALL CAPITAL LETTERS without any commas explaining why version control matters.",
        ]
        g.shuffle(if_list)
        pools.append(("ifeval", if_list))

    if not pools:
        fallback = build_synthetic_spec_queries(spec_text, num_queries=num_queries, seed=seed)
        return [("general", q) for q in fallback]

    # Round-robin interleave across every active skill pool so no single domain starves the others!
    selected: list[tuple[str, str]] = []
    cursors = [0] * len(pools)
    while len(selected) < num_queries:
        progressed = False
        for p_i, (tag, plist) in enumerate(pools):
            if cursors[p_i] < len(plist):
                selected.append((tag, plist[cursors[p_i]]))
                cursors[p_i] += 1
                progressed = True
                if len(selected) >= num_queries:
                    break
        if not progressed:
            break
    return selected


def _extract_math_final_number(text: str) -> str | None:
    m_hash = re.search(r"####\s*([-+]?\$?\d[\d,]*(?:\.\d+)?)", text)
    raw = m_hash.group(1) if m_hash else None
    if raw is None:
        nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
        if not nums:
            return None
        raw = nums[-1]
    cleaned = raw.replace(",", "").replace("$", "").strip()
    try:
        val = float(cleaned)
        if abs(val - round(val)) < 1e-6:
            return str(int(round(val)))
        return f"{val:.4f}".rstrip("0").rstrip(".")
    except Exception:
        return None


def _extract_valid_python_block(text: str) -> str | None:
    m_fence = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    candidate = m_fence.group(1).strip() if m_fence else text.strip()
    if "def " not in candidate or "TODO" in candidate:
        return None
    try:
        tree = ast.parse(candidate)
    except SyntaxError:
        return None
    fn_defs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if not fn_defs:
        return None
    # Reject empty `pass` stubs or unsafe OS/IO imports
    banned = {"os", "sys", "subprocess", "socket", "shutil"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(alias.name.split(".")[0] in banned for alias in node.names):
                return None
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.split(".")[0] in banned:
                return None
    has_return = any(isinstance(n, ast.Return) and n.value is not None for n in ast.walk(fn_defs[0]))
    if not has_return:
        return None
    return f"```python\n{candidate}\n```" if not m_fence else text.strip()


def _select_self_verified_candidate(
    domain_tag: str,
    query: str,
    candidates: list[tuple[str, torch.Tensor]],
) -> str | None:
    """Select the highest-confidence unsupervised rollout across `K` samples (`maj@K` math, `AST` code, `JSON` tool)."""
    non_empty = [(txt.strip(), ids) for (txt, ids) in candidates if txt and txt.strip()]
    if not non_empty:
        return None

    if domain_tag == "math":
        parsed_nums: list[tuple[str, str]] = []
        for txt, _ in non_empty:
            num = _extract_math_final_number(txt)
            if num is not None:
                parsed_nums.append((num, txt))
        if not parsed_nums:
            return None
        counts = Counter(n for n, _ in parsed_nums)
        best_num, best_cnt = counts.most_common(1)[0]
        if len(non_empty) >= 3 and best_cnt < 2:
            # Drop non-consensus math rollouts rather than distilling a hallucinated answer!
            return None
        matching = [txt for (n, txt) in parsed_nums if n == best_num]
        with_hash = [t for t in matching if "####" in t]
        chosen = min(with_hash or matching, key=len)
        if "####" not in chosen:
            chosen = chosen.rstrip() + f"\n\n#### {best_num}"
        return chosen

    if domain_tag == "coding":
        valid_codes = []
        for txt, _ in non_empty:
            clean_py = _extract_valid_python_block(txt)
            if clean_py is not None:
                valid_codes.append(clean_py)
        return min(valid_codes, key=len) if valid_codes else None

    if domain_tag == "tool_json":
        expect_abstain = "missing" in query.lower() and "[]" in query
        for txt, _ in non_empty:
            raw_j = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt.strip(), flags=re.IGNORECASE).strip()
            try:
                obj = json.loads(raw_j)
            except Exception:
                continue
            if not isinstance(obj, dict) or not isinstance(obj.get("tool_calls"), list):
                continue
            tcalls = obj["tool_calls"]
            if expect_abstain and len(tcalls) == 0:
                return json.dumps({"tool_calls": []})
            if (not expect_abstain) and len(tcalls) >= 1 and isinstance(tcalls[0], dict) and "name" in tcalls[0]:
                return json.dumps(obj)
        return None

    if domain_tag == "ifeval":
        low_q = query.lower()
        for txt, _ in non_empty:
            ok = True
            if "no commas" in low_q and "," in txt:
                ok = False
            if "lowercase" in low_q and txt != txt.lower():
                ok = False
            if "all capital" in low_q and txt != txt.upper():
                ok = False
            m_bul = re.search(r"exactly\s+(\d+)\s+bullet", low_q)
            if m_bul:
                n_b = sum(1 for ln in txt.splitlines() if ln.strip().startswith(("- ", "* ")))
                if n_b != int(m_bul.group(1)):
                    ok = False
            if ok:
                return txt
        return None

    return non_empty[0][0]


@torch.no_grad()
def graft_specialist_tangent_into_slice(
    target_lm: nn.Module,
    p_slice_cpu: torch.Tensor,
    specialist_unscaled_tan_sd: dict[str, torch.Tensor],
    *,
    d_guide: int,
    seed: int = 42,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Mount a `Theta-3B` specialist's readers (`q/k/v/gate/up`) directly onto orthogonal slice `P_k` (`0.0000` step-0 logit drift!)
    and return low-rank factored `([d_slice, r], [r, in_t])` writer projections (`o_proj`, `down_proj`) for zero-init per-channel gated activation.

    Because `P_k` lives on residue classes strictly orthogonal to `P_iso` and disjoint from earlier slices `P_<k`,
    mounting active specialist readers into `r_mod.weight` at step 0 adds `proj_r @ (P_k.T @ h) == 0` on the forward pass
    (`0.0000` logit drift!) while immediately broadcasting full first-order task gradients into `P_k` writers at step 0!
    """
    d_target, d_slice = int(p_slice_cpu.shape[0]), int(p_slice_cpu.shape[1])
    p_sl = p_slice_cpu.detach().float().cpu()
    writer_leaves = ("o_proj", "down_proj")
    reader_leaves = ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj")

    # Group target Linear modules by layer index
    by_layer: dict[int, dict[str, tuple[str, nn.Linear]]] = {}
    for mod_path, mod in target_lm.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        leaf = mod_path.rsplit(".", 1)[-1]
        if leaf not in (*writer_leaves, *reader_leaves):
            continue
        m_lay = re.search(r"\blayers\.(\d+)\.", mod_path)
        if m_lay is None:
            continue
        by_layer.setdefault(int(m_lay.group(1)), {})[leaf] = (mod_path, mod)

    l_target_mod = max(by_layer.keys()) + 1 if by_layer else 0
    l_tan = 0
    for tk in specialist_unscaled_tan_sd:
        m_tk = re.search(r"\blayers\.(\d+)\.", tk)
        if m_tk is not None:
            l_tan = max(l_tan, int(m_tk.group(1)) + 1)
    fam_hint = str(getattr(getattr(target_lm, "config", None), "model_type", "llama") or "llama").lower()
    anc_map_graft = (
        partition_expanded_depth_layers(l_tan, l_target_mod, family=fam_hint)[0]
        if (l_tan > 0 and l_target_mod > l_tan)
        else None
    )

    def _extract_tan_factors(mod_path: str, target_lay_idx: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        eff_path = mod_path
        if l_tan > 0 and l_target_mod > 0 and l_tan != l_target_mod:
            alpha_l = interpolate_expanded_depth_coordinate(
                target_lay_idx,
                l_tan,
                l_target_mod,
                family=fam_hint,
                anchor_slot_to_src=anc_map_graft,
            )
            lg = min(l_tan - 1, max(0, int(round(alpha_l))))
            eff_path = re.sub(r"\blayers\.\d+\.", f"layers.{lg}.", mod_path, count=1)
        kb = f"base_model.model.{eff_path}.lora_B.weight"
        ka = f"base_model.model.{eff_path}.lora_A.weight"
        if kb in specialist_unscaled_tan_sd and ka in specialist_unscaled_tan_sd:
            bw = specialist_unscaled_tan_sd[kb].detach().float().cpu()
            aw = specialist_unscaled_tan_sd[ka].detach().float().cpu()
            return bw, aw
        return None

    def _map_non_residual_cols(mat_g: torch.Tensor, target_cols: int) -> torch.Tensor:
        in_g = int(mat_g.shape[1])
        if in_g == target_cols:
            return mat_g
        idx = torch.arange(target_cols, dtype=torch.long) % in_g
        col_scale = torch.tensor(
            [1.0 / float((target_cols - 1 - (j % in_g)) // in_g + 1) for j in range(target_cols)],
            dtype=torch.float32,
        )
        return mat_g[:, idx] * col_scale.unsqueeze(0)

    def _map_non_residual_rows(mat_g: torch.Tensor, target_rows: int) -> torch.Tensor:
        out_g = int(mat_g.shape[0])
        if out_g == target_rows:
            return mat_g
        idx = torch.arange(target_rows, dtype=torch.long) % out_g
        return mat_g[idx, :]

    writer_graft_map: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for l_idx, leaf_map in sorted(by_layer.items()):
        # Collect low-rank writer column factors `bw.T: [d_guide, r]` directly (O(d_guide * r^2) vs O(d_guide^2 * d_inter) SVD!)
        basis_cols: list[torch.Tensor] = []
        writer_factors: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for w_leaf in writer_leaves:
            if w_leaf not in leaf_map:
                continue
            w_path, w_mod = leaf_map[w_leaf]
            if int(w_mod.out_features) != d_target:
                continue
            fac_w = _extract_tan_factors(w_path, l_idx)
            if fac_w is not None and int(fac_w[0].shape[1]) == d_guide:
                bw_w, aw_w = fac_w
                writer_factors[w_leaf] = (bw_w, aw_w)
                max_dir_cols = min(max(12, d_slice // 2), int(bw_w.shape[0]))
                col_dirs = F.normalize(bw_w.T[:, :max_dir_cols], dim=0)
                basis_cols.append(col_dirs)

        if not writer_factors:
            continue

        g_qr = torch.Generator(device="cpu").manual_seed(int(seed) + l_idx * 131 + 19)
        k_eff = min(d_slice, d_guide)
        pad_rand = torch.randn((d_guide, k_eff), generator=g_qr, dtype=torch.float32)
        cat_cols = torch.cat([*basis_cols, pad_rand], dim=1) if basis_cols else pad_rand
        q_orth, _ = torch.linalg.qr(cat_cols, mode="reduced")
        v_basis = q_orth[:, :k_eff].contiguous()  # [d_guide, k_eff]
        p_sl_eff = p_sl[:, :k_eff]                # [d_target, k_eff]

        # 1. Mount specialist readers directly onto `P_k` via low-rank factors (`0.0000` step-0 logit drift, live step-0 backprop!)
        for r_leaf in reader_leaves:
            if r_leaf not in leaf_map:
                continue
            r_path, r_mod = leaf_map[r_leaf]
            if int(r_mod.in_features) != d_target:
                continue
            fac_r = _extract_tan_factors(r_path, l_idx)
            if fac_r is None or int(fac_r[1].shape[1]) != d_guide:
                continue
            bw_r, aw_r = fac_r                                                       # bw_r: [r, out_g], aw_r: [r, d_guide]
            bw_r_mapped = _map_non_residual_rows(bw_r.T, int(r_mod.out_features))    # [out_t, r]
            aw_r_proj = aw_r @ v_basis                                               # [r, k_eff]
            proj_r = bw_r_mapped @ aw_r_proj                                         # [out_t, k_eff]
            dw_r_target = proj_r @ p_sl_eff.T                                        # [out_t, d_target]
            r_mod.weight.data.add_(dw_r_target.to(device=r_mod.weight.device, dtype=r_mod.weight.dtype))

        # 2. Store low-rank `([d_slice, r], [r, in_t])` writer factors on CPU for zero-init per-channel gated activation
        for w_leaf, (bw_w, aw_w) in writer_factors.items():
            w_path, w_mod = leaf_map[w_leaf]
            bw_w_proj = v_basis.T @ bw_w.T                                           # [k_eff, r]
            if k_eff < d_slice:
                bw_w_proj = F.pad(bw_w_proj, (0, 0, 0, d_slice - k_eff))             # [d_slice, r]
            aw_w_mapped = _map_non_residual_cols(aw_w, int(w_mod.in_features))       # [r, in_t]
            writer_graft_map[w_path] = (bw_w_proj.contiguous(), aw_w_mapped.contiguous())

    return writer_graft_map


def _select_phase_matched_anchor_depth(
    lt: int,
    anchored_depths: set[int],
    fam_hint: str,
) -> int:
    """Match an interstitial target layer `lt` to its RoPE-phase-aligned anchor slot (Gemma-3 period-6 & ModernBERT period-3)."""
    f_low = str(fam_hint or "").lower()
    if "gemma" in f_low:
        off = lt % 6
        is_full = ((lt + 1) % 6) == 0
        after_exact = [
            a for a in anchored_depths if a > lt and (a % 6) == off and (((a + 1) % 6 == 0) == is_full)
        ]
        if after_exact:
            return min(after_exact)
        before_exact = [
            a for a in anchored_depths if a < lt and (a % 6) == off and (((a + 1) % 6 == 0) == is_full)
        ]
        if before_exact:
            return max(before_exact)
        same_kind = [a for a in anchored_depths if (((a + 1) % 6 == 0) == is_full)]
        if same_kind:
            return min(same_kind, key=lambda a: abs(a - lt))
    elif "modernbert" in f_low:
        is_glob = (lt % 3) == 0
        same_kind3 = [a for a in anchored_depths if ((a % 3 == 0) == is_glob)]
        if same_kind3:
            return min(same_kind3, key=lambda a: abs(a - lt))
    return min(anchored_depths, key=lambda a: abs(a - lt))


@torch.no_grad()
def _build_interstitial_writer_ref_map(
    target_lm: nn.Module,
    anchored_depths: set[int],
    interstitial_layers: list[int],
    specialist_grafts: list[tuple[str, dict[str, torch.Tensor]]] | None = None,
) -> dict[str, torch.Tensor]:
    """For pre-norm zeroed interstitial writers (`o_proj`, `down_proj`), construct full-rank reference blocks
    `W_anchor_nearest + W_specialist` so a zero-initialized per-channel gate smoothly unlocks full-rank depth!
    """
    if not anchored_depths or not interstitial_layers:
        return {}
    writer_leaves = ("o_proj", "down_proj")
    by_layer: dict[int, dict[str, tuple[str, nn.Linear]]] = {}
    for mod_path, mod in target_lm.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        leaf = mod_path.rsplit(".", 1)[-1]
        if leaf not in writer_leaves:
            continue
        m_lay = re.search(r"\blayers\.(\d+)\.", mod_path)
        if m_lay is None:
            continue
        by_layer.setdefault(int(m_lay.group(1)), {})[leaf] = (mod_path, mod)

    l_target_mod = max(by_layer.keys()) + 1 if by_layer else 0
    fam_hint = str(getattr(getattr(target_lm, "config", None), "model_type", "llama") or "llama").lower()
    ref_map: dict[str, torch.Tensor] = {}
    for rank_i, lt in enumerate(interstitial_layers):
        if lt not in by_layer:
            continue
        near_anchor = _select_phase_matched_anchor_depth(lt, anchored_depths, fam_hint)
        if near_anchor not in by_layer:
            continue
        sp_sd = (
            specialist_grafts[rank_i % len(specialist_grafts)][1]
            if specialist_grafts
            else None
        )
        l_tan_sp = 0
        if sp_sd is not None:
            for tk in sp_sd:
                m_tk = re.search(r"\blayers\.(\d+)\.", tk)
                if m_tk is not None:
                    l_tan_sp = max(l_tan_sp, int(m_tk.group(1)) + 1)
        for w_leaf in writer_leaves:
            if w_leaf not in by_layer[lt] or w_leaf not in by_layer[near_anchor]:
                continue
            w_path, w_mod = by_layer[lt][w_leaf]
            if float(w_mod.weight.detach().float().abs().max().item()) > 1e-7:
                # Post-sublayer-norm architectures (OLMo-2, Gemma-3) already retain full-rank `o_proj`/`down_proj`
                continue
            _, anc_mod = by_layer[near_anchor][w_leaf]
            if tuple(anc_mod.weight.shape) != tuple(w_mod.weight.shape):
                continue
            w_ref = anc_mod.weight.detach().float().cpu().clone()
            if sp_sd is not None:
                eff_w_path = w_path
                kb = f"base_model.model.{eff_w_path}.lora_B.weight"
                ka = f"base_model.model.{eff_w_path}.lora_A.weight"
                if (kb not in sp_sd or ka not in sp_sd) and l_tan_sp > 0 and l_target_mod > l_tan_sp:
                    alpha_sp = interpolate_expanded_depth_coordinate(
                        lt, l_tan_sp, l_target_mod, family=fam_hint
                    )
                    lg_sp = min(l_tan_sp - 1, max(0, int(round(alpha_sp))))
                    eff_w_path = re.sub(r"\blayers\.\d+\.", f"layers.{lg_sp}.", w_path, count=1)
                    kb = f"base_model.model.{eff_w_path}.lora_B.weight"
                    ka = f"base_model.model.{eff_w_path}.lora_A.weight"
                if kb in sp_sd and ka in sp_sd:
                    bw = sp_sd[kb].detach().float().cpu()
                    aw = sp_sd[ka].detach().float().cpu()
                    dw_sp = bw.T @ aw
                    if tuple(dw_sp.shape) == tuple(w_ref.shape):
                        w_ref = w_ref + dw_sp * 1.15
            # Keep reference matrices on CPU so idle layers consume zero GPU VRAM across passes!
            ref_map[w_path] = w_ref.to(dtype=w_mod.weight.dtype).cpu().contiguous()
    return ref_map


@torch.no_grad()
def _build_interstitial_post_norm_ref_map(
    target_lm: nn.Module,
    anchored_depths: set[int],
    interstitial_layers: list[int],
) -> dict[str, torch.Tensor]:
    """For post-sublayer-norm architectures (`OLMo-2`, `Gemma-3`), capture the nearest anchor layer's
    effective post-norm gain (`~0.09-0.35` on `OLMo-2`, `1 + w` on `Gemma-3`) so interstitial `p_dg`
    opens proportionally to true residual stream scale instead of raw unit-RMS `1.0`!
    """
    if not anchored_depths or not interstitial_layers:
        return {}
    post_norm_leaves = ("post_attention_layernorm", "post_feedforward_layernorm")
    by_layer: dict[int, dict[str, tuple[str, nn.Module]]] = {}
    for mod_path, mod in target_lm.named_modules():
        if isinstance(mod, nn.Linear):
            continue
        leaf = mod_path.rsplit(".", 1)[-1]
        if leaf not in post_norm_leaves:
            continue
        if not (hasattr(mod, "weight") and isinstance(mod.weight, torch.Tensor) and mod.weight.ndim == 1):
            continue
        m_lay = re.search(r"\blayers\.(\d+)\.", mod_path)
        if m_lay is None:
            continue
        by_layer.setdefault(int(m_lay.group(1)), {})[leaf] = (mod_path, mod)

    fam_hint_pn = str(getattr(getattr(target_lm, "config", None), "model_type", "llama") or "llama").lower()
    ref_map: dict[str, torch.Tensor] = {}
    for lt in interstitial_layers:
        if lt not in by_layer:
            continue
        near_anchor = _select_phase_matched_anchor_depth(lt, anchored_depths, fam_hint_pn)
        if near_anchor not in by_layer:
            continue
        for n_leaf in post_norm_leaves:
            if n_leaf not in by_layer[lt] or n_leaf not in by_layer[near_anchor]:
                continue
            n_path, n_mod = by_layer[lt][n_leaf]
            _, anc_mod = by_layer[near_anchor][n_leaf]
            if tuple(anc_mod.weight.shape) != tuple(n_mod.weight.shape):
                continue
            is_unit_offset = "gemma" in type(anc_mod).__name__.lower()
            anc_w = anc_mod.weight.detach().float()
            g_ref = (1.0 + anc_w) if is_unit_offset else anc_w.clone()
            ref_map[n_path] = g_ref.contiguous()
    return ref_map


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
    writer_graft_map: dict[str, tuple[torch.Tensor, torch.Tensor] | torch.Tensor] | None = None,
    interstitial_writer_refs: dict[str, torch.Tensor] | None = None,
    post_norm_trainable_layers: set[int] | None = None,
    post_norm_ref_map: dict[str, torch.Tensor] | None = None,
    enable_zero_order_gain_search: bool = True,
) -> tuple[float, float, float, int, float]:
    """Train one low-rank orthogonal (or layer-subset/native) pass, calibrate subspace gain in `inference_mode`, and fold deltas."""
    eff_rank = max(2, int(rank))
    d_slice = int(p_slice_dev.shape[1]) if (is_width_outpaint and p_slice_dev is not None) else 0
    eff_extra_rank = min(eff_rank, d_slice) if (is_width_outpaint and d_slice > 0) else eff_rank
    scaling = 2.0
    has_specialist_graft = bool(writer_graft_map)
    eff_post_norm_layers = (
        post_norm_trainable_layers
        if post_norm_trainable_layers is not None
        else (allowed_layers if (allowed_layers is not None and not is_width_outpaint) else None)
    )

    hooks: list[torch.utils.hooks.RemovableHandle] = []
    lora_params: list[nn.Parameter] = []
    gate_params: list[nn.Parameter] = []
    norm_gate_params: list[nn.Parameter] = []
    gain_box: list[float] = [1.0]
    fold_records: list[
        tuple[
            nn.Linear,
            str,
            nn.Parameter,
            nn.Parameter,
            tuple[torch.Tensor, torch.Tensor] | torch.Tensor | None,
            nn.Parameter | None,
        ]
    ] = []
    norm_fold_records: list[tuple[nn.Module, nn.Parameter, torch.Tensor]] = []

    g_init = torch.Generator(device="cpu").manual_seed(int(seed) + 17)
    writer_leaves = {"o_proj", "down_proj"}
    reader_leaves = ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj")
    reader_leaves_set = set(reader_leaves)
    post_norm_leaves = {"post_attention_layernorm", "post_feedforward_layernorm"}
    is_unit_post_norm = any("gemma" in type(m).__name__.lower() for m in target_lm.modules())

    # Map `o_proj -> post_attention_layernorm` and `down_proj -> post_feedforward_layernorm` per layer
    # for closed-form scalar post-sublayer-norm variance compensation (`kappa_l = sqrt(1 + ||dW_k||_F^2 / ||W||_F^2)`),
    # plus median writer RMS measurement for unit-offset post-norm step-size calibration!
    post_norm_by_writer: dict[str, nn.Module] = {}
    writer_rms_samples: list[float] = []
    if is_unit_post_norm:
        all_mods = dict(target_lm.named_modules())
        for mp, mm in all_mods.items():
            if not isinstance(mm, nn.Linear):
                continue
            lf = mp.rsplit(".", 1)[-1]
            if lf in writer_leaves and int(mm.out_features) == d_target:
                w_rms_m = float(mm.weight.detach().float().pow(2).mean().sqrt().item())
                if w_rms_m > 1e-7:
                    writer_rms_samples.append(w_rms_m)
                lay_pfx = mp.rsplit(".", 2)[0] if mp.count(".") >= 2 else ""
                pn_name = (
                    f"{lay_pfx}.post_attention_layernorm"
                    if lf == "o_proj"
                    else f"{lay_pfx}.post_feedforward_layernorm"
                )
                pn_cand = all_mods.get(pn_name)
                if (
                    pn_cand is not None
                    and hasattr(pn_cand, "weight")
                    and isinstance(pn_cand.weight, torch.Tensor)
                    and pn_cand.weight.ndim == 1
                    and int(pn_cand.weight.numel()) == d_target
                ):
                    post_norm_by_writer[mp] = pn_cand
    writer_rms_samples.sort()
    med_writer_rms = writer_rms_samples[len(writer_rms_samples) // 2] if writer_rms_samples else 0.015
    w_lr_scale = max(0.36, min(1.0, med_writer_rms / 0.015)) if is_unit_post_norm else 1.0
    var_comp_fold_records: list[tuple[nn.Module, Any]] = []

    for mod_path, mod in target_lm.named_modules():
        leaf = mod_path.rsplit(".", 1)[-1]
        if not isinstance(mod, nn.Linear):
            if (
                eff_post_norm_layers is not None
                and leaf in post_norm_leaves
                and hasattr(mod, "weight")
                and isinstance(mod.weight, torch.Tensor)
                and mod.weight.ndim == 1
                and int(mod.weight.numel()) == d_target
            ):
                m_lay_n = re.search(r"\blayers\.(\d+)\.", mod_path)
                if m_lay_n is not None and int(m_lay_n.group(1)) in eff_post_norm_layers:
                    p_dg = nn.Parameter(torch.zeros((d_target,), dtype=torch.float32, device=dev))
                    if post_norm_ref_map is not None and mod_path in post_norm_ref_map:
                        g_ref_dev = post_norm_ref_map[mod_path].to(device=dev, dtype=torch.float32)
                    else:
                        g_ref_dev = torch.full((d_target,), 0.15, dtype=torch.float32, device=dev)
                    norm_eps = float(getattr(mod, "variance_epsilon", getattr(mod, "eps", 1e-6)))
                    norm_gate_params.append(p_dg)
                    norm_fold_records.append((mod, p_dg, g_ref_dev))

                    def _post_norm_hook(
                        _m: nn.Module,
                        inputs: tuple[torch.Tensor, ...],
                        output: torch.Tensor,
                        _dg: nn.Parameter = p_dg,
                        _gref: torch.Tensor = g_ref_dev,
                        _eps: float = norm_eps,
                        _gb: list[float] = gain_box,
                    ) -> torch.Tensor:
                        g_mul = _gb[0]
                        if g_mul == 0.0:
                            return output
                        xf = inputs[0].float()
                        normed = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + _eps)
                        return output + (normed * ((_dg * _gref) * g_mul)).to(output.dtype)

                    hooks.append(mod.register_forward_hook(_post_norm_hook))
            continue
        if leaf not in (writer_leaves | reader_leaves_set):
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
                lora_params.extend([p_a, p_b])

                w_aux_dev: tuple[torch.Tensor, torch.Tensor] | torch.Tensor | None = None
                w_wb_dev: torch.Tensor | None = None
                w_wa_dev: torch.Tensor | None = None
                w_dense_dev: torch.Tensor | None = None
                p_w_graft_gate: nn.Parameter | None = None
                if writer_graft_map is not None and mod_path in writer_graft_map:
                    cand_wm = writer_graft_map[mod_path]
                    if (
                        isinstance(cand_wm, tuple)
                        and len(cand_wm) == 2
                        and int(cand_wm[0].shape[0]) == d_slice
                        and int(cand_wm[1].shape[1]) == in_f
                        and int(cand_wm[0].shape[1]) == int(cand_wm[1].shape[0])
                    ):
                        w_wb_dev = cand_wm[0].to(device=dev, dtype=torch.float32)
                        w_wa_dev = cand_wm[1].to(device=dev, dtype=torch.float32)
                        w_aux_dev = (w_wb_dev, w_wa_dev)
                        p_w_graft_gate = nn.Parameter(
                            torch.zeros((d_slice,), dtype=torch.float32, device=dev)
                        )
                        gate_params.append(p_w_graft_gate)
                    elif torch.is_tensor(cand_wm) and tuple(cand_wm.shape) == (d_slice, in_f):
                        w_dense_dev = cand_wm.to(device=dev, dtype=torch.float32)
                        w_aux_dev = w_dense_dev
                        p_w_graft_gate = nn.Parameter(
                            torch.zeros((d_slice,), dtype=torch.float32, device=dev)
                        )
                        gate_params.append(p_w_graft_gate)

                fold_records.append((mod, "ortho_write", p_a, p_b, w_aux_dev, p_w_graft_gate))

                def _w_hook(
                    _m: nn.Module,
                    inputs: tuple[torch.Tensor, ...],
                    output: torch.Tensor,
                    _a: nn.Parameter = p_a,
                    _b: nn.Parameter = p_b,
                    _pp: torch.Tensor = p_slice_dev,
                    _wb: torch.Tensor | None = w_wb_dev,
                    _wa: torch.Tensor | None = w_wa_dev,
                    _wm: torch.Tensor | None = w_dense_dev,
                    _pwg: nn.Parameter | None = p_w_graft_gate,
                    _gb: list[float] = gain_box,
                ) -> torch.Tensor:
                    g_mul = _gb[0]
                    if g_mul == 0.0:
                        return output
                    x_in = inputs[0]
                    z_lora = F.linear(x_in, _a.to(dtype=x_in.dtype)).float()
                    dy_slice = (z_lora @ _b.T) * scaling
                    if _pwg is not None:
                        if _wb is not None and _wa is not None:
                            z_gr = F.linear(x_in, _wa.to(dtype=x_in.dtype)).float()
                            dy_slice = dy_slice + (z_gr @ _wb.T) * _pwg
                        elif _wm is not None:
                            dy_slice = dy_slice + F.linear(x_in, _wm.to(dtype=x_in.dtype)).float() * _pwg
                    dy = (dy_slice * g_mul) @ _pp.T
                    return output + dy.to(output.dtype)

                hooks.append(mod.register_forward_hook(_w_hook))
                if is_unit_post_norm and mod_path in post_norm_by_writer:
                    pn_mod = post_norm_by_writer[mod_path]
                    pn_eff_max = float((1.0 + pn_mod.weight.detach().float()).abs().max().item())
                    w_prev_sq = float(mod.weight.detach().float().pow(2).sum().item())
                    if pn_eff_max > 1e-5 and w_prev_sq > 1e-10:
                        def _make_kappa_fn(
                            _pa: nn.Parameter = p_a,
                            _pb: nn.Parameter = p_b,
                            _wb_c: torch.Tensor | None = w_wb_dev,
                            _wa_c: torch.Tensor | None = w_wa_dev,
                            _wm_c: torch.Tensor | None = w_dense_dev,
                            _pwg_c: nn.Parameter | None = p_w_graft_gate,
                            _wsq: float = w_prev_sq,
                        ) -> Any:
                            def _kfn(g_val: float) -> torch.Tensor:
                                dw_s = (_pb.float() @ _pa.float()) * scaling
                                if _pwg_c is not None:
                                    gc = _pwg_c.float().unsqueeze(1)
                                    if _wb_c is not None and _wa_c is not None:
                                        dw_s = dw_s + (gc * _wb_c.float()) @ _wa_c.float()
                                    elif _wm_c is not None:
                                        dw_s = dw_s + gc * _wm_c.float()
                                r_v = ((dw_s.pow(2).sum() * (g_val * g_val)) / _wsq).clamp(min=0.0, max=0.28)
                                return torch.sqrt(1.0 + r_v)

                            return _kfn

                        kappa_fn = _make_kappa_fn()
                        var_comp_fold_records.append((pn_mod, kappa_fn))

                        def _pn_var_comp_hook(
                            _nm: nn.Module,
                            _inp: tuple[torch.Tensor, ...],
                            pn_out: torch.Tensor,
                            _kfn: Any = kappa_fn,
                            _gb: list[float] = gain_box,
                        ) -> torch.Tensor:
                            gv = _gb[0]
                            if gv == 0.0:
                                return pn_out
                            return (pn_out.float() * _kfn(gv)).to(pn_out.dtype)

                        hooks.append(pn_mod.register_forward_hook(_pn_var_comp_hook))
                continue

            if leaf in reader_leaves_set and in_f == d_target:
                a_init = torch.randn((eff_extra_rank, d_slice), generator=g_init) * (
                    1.0 / math.sqrt(max(1, d_slice))
                )
                if has_specialist_graft:
                    # Specialist readers are already mounted onto `P_k`; `p_b` refines cleanly from 0!
                    b_init = torch.zeros((out_f, eff_extra_rank), dtype=torch.float32)
                else:
                    # Break `(0, 0)` bilinear saddle point with exact `0.0000` step-0 forward drift (`x_perp == 0` at step 0!)
                    b_init = torch.randn((out_f, eff_extra_rank), generator=g_init) * (
                        0.08 / math.sqrt(max(1, eff_extra_rank))
                    )
                p_a = nn.Parameter(a_init.to(dev))
                p_b = nn.Parameter(b_init.to(dev))
                lora_params.extend([p_a, p_b])
                fold_records.append((mod, "ortho_read", p_a, p_b, None, None))

                def _r_hook(
                    _m: nn.Module,
                    inputs: tuple[torch.Tensor, ...],
                    output: torch.Tensor,
                    _a: nn.Parameter = p_a,
                    _b: nn.Parameter = p_b,
                    _pp: torch.Tensor = p_slice_dev,
                    _gb: list[float] = gain_box,
                ) -> torch.Tensor:
                    g_mul = _gb[0]
                    if g_mul == 0.0:
                        return output
                    x_in = inputs[0]
                    x_perp = (x_in @ _pp.to(dtype=x_in.dtype)).float()
                    dy = ((x_perp @ _a.T) @ _b.T) * (scaling * g_mul)
                    return output + dy.to(output.dtype)

                hooks.append(mod.register_forward_hook(_r_hook))
                continue

        if leaf == "lm_head":
            continue
        a_init = torch.randn((eff_rank, in_f), generator=g_init) * (1.0 / math.sqrt(in_f))
        b_init = torch.zeros((out_f, eff_rank), dtype=torch.float32)
        p_a = nn.Parameter(a_init.to(dev))
        p_b = nn.Parameter(b_init.to(dev))
        lora_params.extend([p_a, p_b])

        w_ref_dev: torch.Tensor | None = None
        p_inter_gate: nn.Parameter | None = None
        if interstitial_writer_refs is not None and mod_path in interstitial_writer_refs:
            cand_ref = interstitial_writer_refs[mod_path]
            if tuple(cand_ref.shape) == (out_f, in_f):
                w_ref_dev = cand_ref.to(device=dev)
                p_inter_gate = nn.Parameter(torch.zeros((out_f,), dtype=torch.float32, device=dev))
                gate_params.append(p_inter_gate)

        fold_records.append((mod, "standard", p_a, p_b, w_ref_dev, p_inter_gate))

        def _s_hook(
            _m: nn.Module,
            inputs: tuple[torch.Tensor, ...],
            output: torch.Tensor,
            _a: nn.Parameter = p_a,
            _b: nn.Parameter = p_b,
            _wref: torch.Tensor | None = w_ref_dev,
            _pig: nn.Parameter | None = p_inter_gate,
            _gb: list[float] = gain_box,
        ) -> torch.Tensor:
            g_mul = _gb[0]
            if g_mul == 0.0:
                return output
            x_in = inputs[0]
            z_lora = F.linear(x_in, _a.to(dtype=x_in.dtype)).float()
            dy = (z_lora @ _b.T) * scaling
            if _wref is not None and _pig is not None:
                ref_out = F.linear(x_in.to(_wref.dtype), _wref).float()
                dy = dy + ref_out * _pig
            return output + (dy * g_mul).to(output.dtype)

        hooks.append(mod.register_forward_hook(_s_hook))

    all_trainable_params = lora_params + gate_params + norm_gate_params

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

    @torch.inference_mode()
    def _eval_hybrid_obj(items_list: list[dict[str, Any]], max_eval_items: int = 10) -> float:
        if not items_list:
            return 0.0
        sub = items_list[:max_eval_items]
        loss_acc = 0.0
        w_acc = 0.0
        eval_bsz = 8
        for s0 in range(0, len(sub), eval_bsz):
            ch = sub[s0 : s0 + eval_bsz]
            slices = _forward_batched_response_logits(
                target_lm, ch, pad_id, dev, use_amp=use_amp, seq_key="s_full"
            )
            for it, sl in zip(ch, slices):
                logp = F.log_softmax(sl, dim=-1)
                top_lp = logp.gather(-1, it["top_idx"])
                tp = it["top_probs"]
                kl_l = float((tp * (tp.clamp(min=1e-8).log() - top_lp)).sum(dim=-1).mean().item())
                ce_l = float(F.nll_loss(logp, it["resp_ids"]).item())
                w_ce = float(it["ce_weight"])
                w_item = float(it.get("priority", 1.0))
                loss_acc += w_item * ((1.0 - w_ce) * kl_l + w_ce * ce_l)
                w_acc += w_item
        return loss_acc / max(w_acc, 1e-8)

    best_gain = 1.0 if compile_steps > 0 else 0.0
    try:
        gain_box[0] = 0.0
        kl_before = _eval_kl(train_items)
        gain_box[0] = 1.0
        if compile_steps > 0 and train_items and all_trainable_params:
            n_lay_cfg = int(getattr(getattr(target_lm, "config", None), "num_hidden_layers", 0) or 0)
            use_act_ckpt = bool(dev.type == "cuda" and (n_lay_cfg >= 24 or d_target >= 3072))
            ckpt_enabled = False
            orig_use_cache = getattr(getattr(target_lm, "config", None), "use_cache", True)
            if use_act_ckpt:
                try:
                    if hasattr(target_lm, "activation_checkpointing_enable"):
                        target_lm.activation_checkpointing_enable(
                            activation_checkpointing_kwargs={"use_reentrant": False}
                        )
                    elif hasattr(target_lm, "gradient_checkpointing_enable"):
                        target_lm.gradient_checkpointing_enable(
                            gradient_checkpointing_kwargs={"use_reentrant": False}
                        )
                    if hasattr(target_lm, "config"):
                        target_lm.config.use_cache = False
                    ckpt_enabled = True
                except Exception:
                    ckpt_enabled = False
            try:
                with torch.enable_grad():
                    eff_lr_pass = lr * w_lr_scale
                    param_groups: list[dict[str, Any]] = []
                    if lora_params:
                        param_groups.append({"params": lora_params, "lr": eff_lr_pass, "weight_decay": 1e-4})
                    if gate_params:
                        lr_gate = max(eff_lr_pass * 36.0, 2.2e-2 * w_lr_scale)
                        param_groups.append({"params": gate_params, "lr": lr_gate, "weight_decay": 1e-3})
                    if norm_gate_params:
                        n_pnorm_l = max(1, len(eff_post_norm_layers or ()))
                        lr_norm_gate = max(eff_lr_pass * 20.0, 1.25e-2 * w_lr_scale) / math.sqrt(float(n_pnorm_l))
                        param_groups.append({"params": norm_gate_params, "lr": lr_norm_gate, "weight_decay": 1e-3})
                    opt = torch.optim.AdamW(param_groups)
                    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                        opt, T_max=compile_steps, eta_min=eff_lr_pass * 0.15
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
                        torch.nn.utils.clip_grad_norm_(all_trainable_params, 1.0)
                        opt.step()
                        sched.step()
            finally:
                if ckpt_enabled:
                    if hasattr(target_lm, "activation_checkpointing_disable"):
                        target_lm.activation_checkpointing_disable()
                    elif hasattr(target_lm, "gradient_checkpointing_disable"):
                        target_lm.gradient_checkpointing_disable()
                    if hasattr(target_lm, "config"):
                        target_lm.config.use_cache = orig_use_cache

            if enable_zero_order_gain_search:
                # Zero-backprop (`torch.inference_mode`) line search over folded subspace delta amplitude
                gain_box[0] = 0.0
                obj_0 = _eval_hybrid_obj(train_items)
                anch_eval_sub = anchor_items[:9] if anchor_items else []
                anch_0 = _eval_kl(anch_eval_sub) if anch_eval_sub else 0.0
                if norm_gate_params and is_unit_post_norm:
                    anch_cap = anch_0 + 0.016
                    cand_grid: tuple[float, ...] = (0.50, 0.75, 1.0)
                else:
                    anch_cap = anch_0 + (0.085 if anchor_weight < 0.60 else (0.025 if is_unit_post_norm else 0.045))
                    cand_grid = (1.0, 0.72, 1.25)
                scored_gains: list[tuple[bool, float, float]] = [
                    (True, obj_0 + float(anchor_weight) * anch_0, 0.0)
                ]
                for g_cand in cand_grid:
                    gain_box[0] = float(g_cand)
                    tr_obj = _eval_hybrid_obj(train_items)
                    an_kl = _eval_kl(anch_eval_sub) if anch_eval_sub else 0.0
                    tot_obj = tr_obj + float(anchor_weight) * an_kl
                    # Tie-break slightly (-1e-4) toward `1.0` when identical within bf16 rounding
                    bias = -1e-4 if abs(g_cand - 1.0) < 1e-6 else 0.0
                    scored_gains.append((an_kl <= anch_cap, tot_obj + bias, float(g_cand)))
                feasible = [item for item in scored_gains if item[0]]
                pool = feasible if feasible else scored_gains
                pool.sort(key=lambda item: item[1])
                best_gain = pool[0][2]
            else:
                best_gain = 1.0
        elif compile_steps <= 0 and enable_zero_order_gain_search and train_items and (gate_params or norm_gate_params):
            # Pure zero-backprop specialist activation (`compile_steps == 0`, zero autograd!)
            with torch.no_grad():
                for gp in gate_params:
                    gp.data.fill_(1.0)
                for ngp in norm_gate_params:
                    ngp.data.fill_(1.0)
            gain_box[0] = 0.0
            obj_0 = _eval_hybrid_obj(train_items)
            anch_0 = _eval_kl(anchor_items[:6]) if anchor_items else 0.0
            anch_cap = anch_0 + 0.035
            scored_zero: list[tuple[bool, float, float]] = [
                (True, obj_0 + float(anchor_weight) * anch_0, 0.0)
            ]
            for g_cand in (0.08, 0.18, 0.30):
                gain_box[0] = float(g_cand)
                tr_obj = _eval_hybrid_obj(train_items)
                an_kl = _eval_kl(anchor_items[:6]) if anchor_items else 0.0
                scored_zero.append(
                    (an_kl <= anch_cap, tr_obj + float(anchor_weight) * an_kl, float(g_cand))
                )
            feasible_z = [item for item in scored_zero if item[0]]
            pool_z = feasible_z if feasible_z else scored_zero
            pool_z.sort(key=lambda item: item[1])
            best_gain = pool_z[0][2]

        gain_box[0] = float(best_gain)
        kl_after = _eval_kl(train_items)
        anchor_kl = _eval_kl(anchor_items)
    finally:
        for h in hooks:
            h.remove()

    if abs(best_gain) > 1e-8:
        with torch.no_grad():
            for mod, mode, p_a, p_b, aux_mat, aux_gate in fold_records:
                if mode == "ortho_write":
                    assert p_slice_dev is not None
                    dw_slice = (p_b.detach().float() @ p_a.detach().float()) * scaling
                    if aux_mat is not None and aux_gate is not None:
                        g_col = aux_gate.detach().float().unsqueeze(1)
                        if isinstance(aux_mat, tuple):
                            wb_f, wa_f = aux_mat
                            dw_slice = dw_slice + (g_col * wb_f.detach().float()) @ wa_f.detach().float()
                        else:
                            dw_slice = dw_slice + g_col * aux_mat.detach().float()
                    dw = (p_slice_dev @ dw_slice) * best_gain
                elif mode == "ortho_read":
                    assert p_slice_dev is not None
                    dw = (p_b.detach().float() @ p_a.detach().float() @ p_slice_dev.T) * (scaling * best_gain)
                else:
                    dw = (p_b.detach().float() @ p_a.detach().float()) * scaling
                    if aux_mat is not None and aux_gate is not None:
                        dw = dw + aux_gate.detach().float().unsqueeze(1) * aux_mat.detach().float()
                    dw = dw * best_gain
                mod.weight.data.add_(dw.to(device=mod.weight.device, dtype=mod.weight.dtype))
            for n_mod, p_dg, g_ref_dev in norm_fold_records:
                dw_n = (p_dg.detach().float() * g_ref_dev.detach().float()) * best_gain
                n_mod.weight.data.add_(dw_n.to(device=n_mod.weight.device, dtype=n_mod.weight.dtype))
            for pn_mod, kfn in var_comp_fold_records:
                kappa_val = float(kfn(float(best_gain)).detach().item())
                if abs(kappa_val - 1.0) > 1e-7:
                    pn_wf = pn_mod.weight.data.float()
                    pn_mod.weight.data.copy_(
                        (kappa_val * (1.0 + pn_wf) - 1.0).to(dtype=pn_mod.weight.dtype)
                    )

    return kl_before, kl_after, anchor_kl, eff_extra_rank, round(float(best_gain), 4)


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
    anchor_weight: float = 0.85,
    recursive_rounds: int | None = None,
    specialist_grafts: list[tuple[str, dict[str, torch.Tensor]]] | None = None,
    use_consensus_verification: bool = True,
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
    if (not is_compression) and l_target > l_guide and l_guide >= 1:
        anchor_slot_map, interstitial_layers = partition_expanded_depth_layers(
            l_guide, l_target, family=family
        )
        anchored_depths = set(anchor_slot_map.keys())

    has_interstitial_depth = bool(
        (not is_compression) and l_target > l_guide and interstitial_layers
    )

    # Build unified per-round schedule: list of `(p_slice_cpu | None, allowed_layers | None)`
    round_schedule: list[tuple[torch.Tensor | None, set[int] | None]] = []
    if is_width_outpaint:
        min_sp_slice_w = min(128, max(16, d_guide // 4))
        if recursive_rounds is not None:
            planned_w_rounds = max(1, int(recursive_rounds))
        elif specialist_grafts and d_extra >= min_sp_slice_w:
            planned_w_rounds = min(len(specialist_grafts), max(1, d_extra // min_sp_slice_w))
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
        if has_interstitial_depth:
            # Simultaneous width + depth expansion: after unlocking orthogonal width slices `P_1..P_R`
            # (leaving `post_*_layernorm` untouched so residue-class RMSNorm decoupling stays exact),
            # run one dedicated interstitial depth-unlocking round on `interstitial_layers`!
            round_schedule.append((None, set(interstitial_layers)))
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
    is_expansion = bool(is_width_outpaint or is_depth_outpaint)
    max_new_tokens = 8 if is_tiny_vocab_model else (136 if is_expansion else 72)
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
    if (not is_tiny_vocab_model) and (not is_compression) and bool(getattr(tokenizer, "chat_template", None)):
        # Also anchor raw non-chat completion modes (few-shot GSM8K `Question:/Answer:` and fenced Python code completion)
        plain_outs = _batched_greedy_generate(
            active_teacher,
            tokenizer,
            list(_PLAIN_COMPLETION_ANCHOR_PREFIXES),
            max_input_len=512,
            max_new_tokens=64,
            pad_id=pad_id,
            stop_ids=stop_ids,
            eos_arg=eos_arg,
            dev=dev,
            batch_size=3,
        )
        for p_pref, (_, p_resp_1d) in zip(_PLAIN_COMPLETION_ANCHOR_PREFIXES, plain_outs):
            p_it = _make_distill_item_on(active_teacher, p_pref, p_pref, p_resp_1d, ce_weight=0.0)
            if p_it is not None:
                base_anchors.append(p_it)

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
            max_entries=40,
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
            max(6, min(10, num_probes - len(explicit_pairs) // 2))
            if doc_curriculum
            else max(10 if is_expansion else 4, num_probes - len(explicit_pairs) // 3)
        )
    )
    verified_consensus_count = 0
    if is_expansion and (not is_tiny_vocab_model) and use_consensus_verification:
        tagged_qs = build_multidomain_outpaint_queries(spec_text, num_queries=n_synth_q, seed=seed)
        if tagged_qs:
            t_prefs = [_format_chat_or_plain(tokenizer, sq, system_spec=teacher_system) for (_, sq) in tagged_qs]
            s_prefs = [_format_chat_or_plain(tokenizer, sq, system_spec=None) for (_, sq) in tagged_qs]
            sampled_groups = _batched_sampled_generate(
                active_teacher,
                tokenizer,
                t_prefs,
                num_samples=5,
                temperature=0.65,
                top_p=0.90,
                max_input_len=max_t_ctx,
                max_new_tokens=max_new_tokens,
                pad_id=pad_id,
                stop_ids=stop_ids,
                eos_arg=eos_arg,
                dev=dev,
                batch_size=6 if (l_target >= 36 or d_target >= 2560) else 10,
                seed=seed,
            )
            for (d_tag, raw_q), t_p, s_p, cand_group in zip(tagged_qs, t_prefs, s_prefs, sampled_groups):
                best_txt = _select_self_verified_candidate(d_tag, raw_q, cand_group)
                if best_txt is None:
                    continue
                r_ids = tokenizer(
                    best_txt + (tokenizer.eos_token or ""),
                    add_special_tokens=False,
                    truncation=True,
                    max_length=168,
                    return_tensors="pt",
                )["input_ids"][0]
                it = _make_distill_item_on(active_teacher, t_p, s_p, r_ids, ce_weight=0.35)
                if it is not None:
                    spec_skill_items.append(it)
                    verified_consensus_count += 1
    else:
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

    used_specialist_names: list[str] = []
    selected_subspace_gains: list[float] = []
    interstitial_ref_map: dict[str, torch.Tensor] = {}
    post_norm_ref_map: dict[str, torch.Tensor] = {}
    post_norm_layers_for_pass: set[int] | None = (
        set(interstitial_layers) if interstitial_layers else None
    )
    if post_norm_layers_for_pass:
        post_norm_ref_map = _build_interstitial_post_norm_ref_map(
            target_lm,
            anchored_depths,
            interstitial_layers,
        )
    if is_depth_outpaint and has_interstitial_depth:
        interstitial_ref_map = _build_interstitial_writer_ref_map(
            target_lm,
            anchored_depths,
            interstitial_layers,
            specialist_grafts=specialist_grafts,
        )
        if specialist_grafts:
            n_used_sp = min(len(specialist_grafts), max(1, len(interstitial_layers)))
            used_specialist_names = [sp_name for sp_name, _ in specialist_grafts[:n_used_sp]]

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
                eff_steps = max(0, int(compile_steps))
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
                eff_steps = max(0, int(compile_steps))
                eff_lr = (6.5e-4 if r_idx < 2 else 5.0e-4) if is_width_outpaint else lr
                eff_anchor_w = max(anchor_weight, 1.20) if family == "gemma" else anchor_weight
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
                    eff_steps = max(0, int(compile_steps))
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
                    eff_steps = (
                        0
                        if int(compile_steps) <= 0
                        else min(10, max(2 if is_tiny_vocab_model else 6, int(compile_steps) // 3))
                    )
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

            round_is_width = bool(is_width_outpaint and p_sl_cpu is not None)
            rng = random.Random(int(seed) + 1000 + round_num)
            rng.shuffle(round_train_items)
            p_slice_dev = (
                p_sl_cpu.to(device=dev, dtype=torch.float32)
                if round_is_width
                else None
            )

            cur_writer_graft: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None
            if (
                round_is_width
                and p_sl_cpu is not None
                and specialist_grafts
                and r_idx < len(specialist_grafts)
            ):
                sp_name, sp_sd = specialist_grafts[r_idx]
                used_specialist_names.append(sp_name)
                cur_writer_graft = graft_specialist_tangent_into_slice(
                    target_lm,
                    p_sl_cpu,
                    sp_sd,
                    d_guide=d_guide,
                    seed=int(seed) + r_idx * 41,
                )
            elif (not round_is_width) and has_interstitial_depth and not interstitial_ref_map:
                # Simultaneous width + depth expansion: build interstitial references after width slices `P_1..P_R`
                # have been folded so interstitial blocks inherit the full widened anchor circuits (`P_iso + P_perp`)!
                interstitial_ref_map = _build_interstitial_writer_ref_map(
                    target_lm,
                    anchored_depths,
                    interstitial_layers,
                    specialist_grafts=specialist_grafts,
                )

            prev_audit_state = audit_state
            pre_polish_snapshot: dict[str, torch.Tensor] | None = None
            if is_polish_round and doc_curriculum:
                pre_polish_snapshot = {
                    p_name: p_val.detach().cpu().clone()
                    for p_name, p_val in target_lm.named_parameters()
                }

            if round_is_width:
                eff_pnorm_set = None
            elif post_norm_layers_for_pass is not None and allowed_set is not None:
                eff_pnorm_set = post_norm_layers_for_pass & allowed_set
            else:
                eff_pnorm_set = post_norm_layers_for_pass
            use_inter_refs = bool((not round_is_width) and has_interstitial_depth and interstitial_ref_map)
            kl_b, kl_a, a_kl, used_rank, r_gain = _train_and_fold_subspace_pass(
                target_lm=target_lm,
                p_slice_dev=p_slice_dev,
                is_width_outpaint=round_is_width,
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
                writer_graft_map=cur_writer_graft,
                interstitial_writer_refs=interstitial_ref_map if use_inter_refs else None,
                post_norm_trainable_layers=eff_pnorm_set,
                post_norm_ref_map=post_norm_ref_map if eff_pnorm_set else None,
            )
            selected_subspace_gains.append(r_gain)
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
                    for p_name, p_val in target_lm.named_parameters():
                        if p_name in pre_polish_snapshot:
                            p_val.data.copy_(
                                pre_polish_snapshot[p_name].to(device=p_val.device, dtype=p_val.dtype)
                            )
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
        cur_single_graft: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None
        if is_width_outpaint and p_sl_single is not None and specialist_grafts:
            sp_name, sp_sd = specialist_grafts[0]
            used_specialist_names.append(sp_name)
            cur_single_graft = graft_specialist_tangent_into_slice(
                target_lm,
                p_sl_single,
                sp_sd,
                d_guide=d_guide,
                seed=int(seed),
            )
        eff_lr_single = 6.5e-4 if ((has_docs and is_width_outpaint) or is_compression) else lr
        eff_pnorm_single = (
            (post_norm_layers_for_pass & allowed_single)
            if (post_norm_layers_for_pass is not None and allowed_single is not None)
            else post_norm_layers_for_pass
        )
        kl_b, kl_a, a_kl, used_rank, s_gain = _train_and_fold_subspace_pass(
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
            writer_graft_map=cur_single_graft,
            interstitial_writer_refs=interstitial_ref_map if is_depth_outpaint else None,
            post_norm_trainable_layers=eff_pnorm_single,
            post_norm_ref_map=post_norm_ref_map if eff_pnorm_single else None,
        )
        selected_subspace_gains.append(s_gain)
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
        grafted_specialists=used_specialist_names,
        verified_consensus_probes=verified_consensus_count,
        subspace_gains=selected_subspace_gains,
    )
