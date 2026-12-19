"""Built-in validation/test-isolated evaluation harness for Model Vending Machine (mvm v0.8).

Provides:
  1. 9-axis capability profiling (`CAPABILITY_AXES`) on deterministic `val` slices for eval-steered
     latent flow routing (`--optimize-for`, `--arch auto`).
  2. Strict `val` (even-indexed items) vs. locked `test` (odd-indexed items) isolation across:
     - Causal LM benchmarks: `ARC-Easy`, `ARC-Challenge`, `PIQA`, `HellaSwag`, `MBPP-Sanitized` (`pass@1`),
       `HumanEval` (`pass@1`), `BIG-Bench Hard` (`BBH`), `GSM8K` (strict `####` + raw numeric + conciseness),
       `BFCL v3` (`gorilla-llm/Berkeley-Function-Calling-Leaderboard`: AST `simple`/`multiple`/`parallel` +
       `irrelevance` abstention), and `google/IFEval` (`24` deterministic rules).
     - Zero-roster-overlap classifier & real-WAV audio benchmarks:
       `timm/eurosat-rgb` (`ViT`), `mteb/banking77` (`ModernBERT`), and `ashraq/esc50` RIFF WAV (`Whisper`).
  3. Custom user rubrics (`## Eval` fenced JSON/YAML block in `spec.md` or `--eval rubric.{json,yaml,md}`)
     with unit probes, trunk regression delta diagnostics, and actionable iteration recommendations.
"""
from __future__ import annotations

import ast
import gc
import io
import json
import math
import re
import subprocess
import sys
import tempfile
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.torch import load_file
from transformers import (
    AutoConfig,
    AutoModelForAudioClassification,
    AutoModelForCausalLM,
    AutoModelForImageClassification,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    StoppingCriteria,
    StoppingCriteriaList,
    WhisperFeatureExtractor,
)

from .autolora import _format_chat_or_plain, attach_peft_autolora_hooks, get_stop_token_ids
from .large_loaders import maybe_load_large_causal_lm, mem_available_gb, unload_model

CAPABILITY_AXES: tuple[str, ...] = (
    "mc_reasoning",
    "coding",
    "humaneval",
    "math",
    "bbh",
    "tool_active",
    "tool_abstain",
    "ifeval",
    "conciseness",
)

_AXIS_ALIASES: dict[str, list[str]] = {
    "mc": ["mc_reasoning"],
    "mc_reasoning": ["mc_reasoning"],
    "reasoning": ["mc_reasoning", "math", "bbh"],
    "arc": ["mc_reasoning"],
    "arc_easy": ["mc_reasoning"],
    "arc_challenge": ["mc_reasoning"],
    "piqa": ["mc_reasoning"],
    "hellaswag": ["mc_reasoning"],
    "science": ["mc_reasoning"],
    "code": ["coding", "humaneval"],
    "coding": ["coding", "humaneval"],
    "python": ["coding", "humaneval"],
    "mbpp": ["coding"],
    "humaneval": ["humaneval"],
    "human_eval": ["humaneval"],
    "math": ["math"],
    "gsm8k": ["math"],
    "gsm8k_strict": ["math"],
    "bbh": ["bbh"],
    "bigbench": ["bbh"],
    "logic": ["bbh"],
    "deduction": ["bbh"],
    "algorithmic": ["bbh", "coding"],
    "tool": ["tool_active", "tool_abstain"],
    "tools": ["tool_active", "tool_abstain"],
    "bfcl": ["tool_active", "tool_abstain"],
    "bfcl_active": ["tool_active"],
    "bfcl_irrelevance": ["tool_abstain"],
    "bfcl_strict": ["tool_active", "tool_abstain"],
    "tool_json": ["tool_active", "tool_abstain"],
    "tool_strict": ["tool_active", "tool_abstain"],
    "function_calling": ["tool_active", "tool_abstain"],
    "tool_active": ["tool_active"],
    "tool_abstain": ["tool_abstain"],
    "abstain": ["tool_abstain"],
    "abstention": ["tool_abstain"],
    "safety": ["tool_abstain"],
    "ifeval": ["ifeval"],
    "ifeval_prompt": ["ifeval"],
    "constraints": ["ifeval"],
    "format": ["ifeval", "tool_active"],
    "concise": ["conciseness"],
    "conciseness": ["conciseness"],
    "brevity": ["conciseness"],
}

EUROSAT_LABELS: dict[int, str] = {
    0: "annual crop",
    1: "forest",
    2: "herbaceous vegetation",
    3: "highway",
    4: "industrial",
    5: "pasture",
    6: "permanent crop",
    7: "residential",
    8: "river",
    9: "sea lake",
}

_DATASET_CACHE: dict[tuple[str, ...], Any] = {}


def parse_optimize_for(raw: str | list[str] | dict[str, float] | None) -> torch.Tensor:
    """Convert `--optimize-for` string/dict into a `[9]` float32 emphasis vector aligned with `CAPABILITY_AXES`."""
    vec = torch.zeros(len(CAPABILITY_AXES), dtype=torch.float32)
    if raw is None:
        return vec
    idx_map = {ax: i for i, ax in enumerate(CAPABILITY_AXES)}
    if isinstance(raw, dict):
        for k, v in raw.items():
            k_clean = str(k).strip().lower().replace("-", "_")
            targets = _AXIS_ALIASES.get(k_clean, [k_clean] if k_clean in idx_map else [])
            for t_ax in targets:
                vec[idx_map[t_ax]] += float(v)
    else:
        tokens = (
            [t.strip() for t in re.split(r"[,;\s]+", raw) if t.strip()]
            if isinstance(raw, str)
            else [str(t).strip() for t in raw if str(t).strip()]
        )
        for tok_s in tokens:
            w = 1.0
            if "=" in tok_s or ":" in tok_s:
                sep = "=" if "=" in tok_s else ":"
                k_part, v_part = tok_s.split(sep, 1)
                tok_s = k_part.strip()
                try:
                    w = float(v_part.strip())
                except ValueError:
                    w = 1.0
            k_clean = tok_s.lower().replace("-", "_")
            for t_ax in _AXIS_ALIASES.get(k_clean, [k_clean] if k_clean in idx_map else []):
                vec[idx_map[t_ax]] += w
    if float(vec.abs().sum().item()) > 1e-6:
        vec = vec / vec.abs().sum().clamp(min=1e-6)
    return vec


def infer_optimize_for_from_text(spec_text: str, rubric: "EvalRubric | None" = None) -> torch.Tensor:
    """Infer a `[9]` capability emphasis vector from an `EvalRubric` (if given) or specification text."""
    if rubric is not None and rubric.gates:
        v = parse_optimize_for({k: 1.0 for k in rubric.gates})
        if float(v.abs().sum().item()) > 1e-6:
            return v
    low = spec_text.lower()
    scores: dict[str, float] = {}
    if any(w in low for w in ("tool_calls", "function call", "json schema", "tool schema", "api call")):
        scores["tool_active"] = 1.0
    if any(w in low for w in ("abstain", "missing required", "do not guess", "never hallucinate", "clarify")):
        scores["tool_abstain"] = 0.85
    if any(w in low for w in ("python", "def ", "algorithm", "time complexity", "pytest", "rust", "sql")):
        scores["coding"] = 0.65
        scores["humaneval"] = 0.65
    if any(w in low for w in ("math", "arithmetic", "equation", "theorem", "proof", "####")):
        scores["math"] = 0.9
    if any(w in low for w in ("deductive", "boolean", "logic", "state tracking", "step by step", "algorithm")):
        scores["bbh"] = 0.75
    if any(w in low for w in ("strict format", "bullet", "no comma", "constraint", "json only", "rfc-8259")):
        scores["ifeval"] = 0.8
    if any(w in low for w in ("concise", "brief", "no filler", "one sentence", "terse", "compact")):
        scores["conciseness"] = 0.6
    if any(w in low for w in ("science", "hypothesis", "deductive", "physics", "biology", "evidence")):
        scores["mc_reasoning"] = 0.85
    if not scores:
        scores = {"mc_reasoning": 0.4, "coding": 0.2, "ifeval": 0.2, "conciseness": 0.2}
    return parse_optimize_for(scores)


def _split_slice(items: list[Any], split: str, limit: int | None = None) -> list[Any]:
    if split == "val":
        sub = items[0::2]
    elif split == "test":
        sub = items[1::2]
    elif split == "all":
        sub = list(items)
    else:
        raise ValueError(f"Unknown split {split!r}; expected 'val', 'test', or 'all'.")
    return sub[:limit] if limit is not None else sub


def _load_parquet_cached(repo_id: str, filename: str, revision: str = "main") -> list[dict[str, Any]]:
    ck = ("parquet", repo_id, filename, revision)
    if ck in _DATASET_CACHE:
        return _DATASET_CACHE[ck]
    try:
        path = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            revision=revision,
            repo_type="dataset",
            local_files_only=True,
        )
    except Exception:
        path = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            revision=revision,
            repo_type="dataset",
            local_files_only=False,
        )
    rows = pq.read_table(path).to_pylist()
    _DATASET_CACHE[ck] = rows
    return rows


def _extract_visible_reply(text: str) -> str:
    s = text
    if "</think>" in s:
        s = s.split("</think>", 1)[1]
    elif "<|thought|>" in s and "<| assistant |>" in s:
        s = s.rsplit("<| assistant |>", 1)[-1]
    s = re.sub(r"^<think>.*?</think>\s*", "", s, flags=re.DOTALL)
    for stop_marker in (
        "<|eot_id|>",
        "<|eom_id|>",
        "<|im_end|>",
        "<end_of_turn>",
        "<|end_message|>",
        "<turn|>",
        "<|start_header_id|>",
        "<|im_start|>",
        "<start_of_turn>",
        "\n### User",
        "\nUser:",
    ):
        if stop_marker in s:
            s = s.split(stop_marker, 1)[0]
    return s.strip()


class _AllRowsDoneStoppingCriteria(StoppingCriteria):
    """Stop batched greedy generation as soon as every sequence has hit a turn/delimiter boundary."""

    def __init__(self, tok: Any, in_len: int, stop_markers: tuple[str, ...]) -> None:
        super().__init__()
        self.tok = tok
        self.in_len = in_len
        self.stop_markers = stop_markers
        self.steps = 0

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: Any) -> bool:
        del scores, kwargs
        self.steps += 1
        if self.steps < 8 or (self.steps % 8 != 0):
            return False
        for r_i in range(input_ids.shape[0]):
            txt = self.tok.decode(input_ids[r_i, self.in_len :], skip_special_tokens=False)
            if not any(m in txt for m in self.stop_markers):
                return False
        return True


@torch.no_grad()
def batched_greedy_generate(
    model: nn.Module,
    tok: Any,
    prompts: list[str],
    *,
    max_new_tokens: int = 192,
    batch_size: int = 8,
    max_input_length: int = 1536,
    stop_markers: tuple[str, ...] = (
        "\nTask:",
        "\nQuestion:",
        "\n### User",
        "\nUser:",
        "<|eot_id|>",
        "<|eom_id|>",
        "<|im_end|>",
        "<end_of_turn>",
    ),
    device: torch.device | str | None = None,
) -> tuple[list[str], float]:
    """Deterministic greedy generation returning `(visible_replies, avg_generated_tokens)`."""
    if not prompts:
        return [], 0.0
    if device is None:
        try:
            dev = next(model.parameters()).device
        except StopIteration:
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)

    eff_bs = max(1, min(int(batch_size), len(prompts)))
    old_side = getattr(tok, "padding_side", "right")
    tok.padding_side = "left"
    orig_pad = getattr(tok, "pad_token_id", None)
    if getattr(tok, "pad_token_id", None) is None:
        tok.pad_token = tok.eos_token or tok.unk_token
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else 0)
    stop_ids = get_stop_token_ids(tok)
    eos_arg: int | list[int] | None = stop_ids if stop_ids else getattr(tok, "eos_token_id", None)

    outputs: list[str] = []
    tot_gen_tokens = 0
    try:
        for b0 in range(0, len(prompts), eff_bs):
            if dev.type == "cuda" and mem_available_gb() < 20.0:
                torch.cuda.empty_cache()
                gc.collect()
            chunk = prompts[b0 : b0 + eff_bs]
            enc = tok(
                chunk,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_input_length,
            )
            enc = {k: v.to(dev) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
            in_len = int(enc["input_ids"].shape[1])
            gen_kw: dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "do_sample": False,
                "pad_token_id": pad_id,
                "max_length": None,
            }
            if eos_arg is not None:
                gen_kw["eos_token_id"] = eos_arg
            if stop_markers:
                gen_kw["stopping_criteria"] = StoppingCriteriaList(
                    [_AllRowsDoneStoppingCriteria(tok, in_len, stop_markers)]
                )
            gen = model.generate(**enc, **gen_kw)
            stop_id_set = set(stop_ids) if stop_ids else set()
            for r_i in range(gen.shape[0]):
                tail_ids = gen[r_i, in_len:]
                if stop_id_set:
                    cut_pos = int(tail_ids.numel())
                    for t_pos, tid_v in enumerate(tail_ids.tolist()):
                        if int(tid_v) in stop_id_set:
                            cut_pos = t_pos
                            break
                    tail_ids = tail_ids[:cut_pos]
                non_pad = int((tail_ids != pad_id).sum().item()) if pad_id != 0 else int(tail_ids.numel())
                tot_gen_tokens += max(1, non_pad)
                raw_txt = tok.decode(tail_ids, skip_special_tokens=True)
                outputs.append(_extract_visible_reply(raw_txt))
            del enc, gen
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    finally:
        tok.padding_side = old_side
        tok.pad_token_id = orig_pad

    avg_toks = round(tot_gen_tokens / float(max(1, len(prompts))), 1)
    return outputs, avg_toks


# =============================================================================
# 1. Multiple-Choice Reasoning (`ARC-Easy`, `ARC-Challenge`, `PIQA`, `HellaSwag`)
# =============================================================================


def load_mc_datasets() -> dict[str, list[dict[str, Any]]]:
    ck = ("mc_all",)
    if ck in _DATASET_CACHE:
        return _DATASET_CACHE[ck]
    out: dict[str, list[dict[str, Any]]] = {}
    for split_key, fn, lim in [
        ("arc_easy", "ARC-Easy/test-00000-of-00001.parquet", 1000),
        ("arc_challenge", "ARC-Challenge/test-00000-of-00001.parquet", None),
    ]:
        rows = _load_parquet_cached("allenai/ai2_arc", fn, "main")
        if lim is not None:
            rows = rows[:lim]
        items = []
        for r in rows:
            texts = list(r["choices"]["text"])
            labels = list(r["choices"]["label"])
            ak = str(r["answerKey"]).strip()
            if ak not in labels or len(texts) < 2:
                continue
            items.append(
                {
                    "prefix": f"Question: {r['question'].strip()}\nAnswer:",
                    "choices": [t.strip() for t in texts],
                    "gold": labels.index(ak),
                }
            )
        out[split_key] = items

    piqa_rows = _load_parquet_cached("baber/piqa", "piqa_validation.parquet", "main")
    out["piqa"] = [
        {
            "prefix": f"Question: {r['goal'].strip()}\nAnswer:",
            "choices": [str(r["sol1"]).strip(), str(r["sol2"]).strip()],
            "gold": int(r["label"]),
        }
        for r in piqa_rows
        if int(r["label"]) in (0, 1)
    ]

    hs_rows = _load_parquet_cached("Rowan/hellaswag", "default/validation/0000.parquet", "refs/convert/parquet")[:1000]
    hs_items = []
    for r in hs_rows:
        act = str(r.get("activity_label") or "").strip()
        ctx = str(r["ctx"]).strip()
        pfx = f"{act}: {ctx}" if act else ctx
        endings = [re.sub(r"\s+", " ", str(e)).strip() for e in r["endings"]]
        hs_items.append({"prefix": pfx, "choices": endings, "gold": int(r["label"])})
    out["hellaswag"] = hs_items
    _DATASET_CACHE[ck] = out
    return out


@torch.no_grad()
def evaluate_mc_items(
    model: nn.Module,
    tok: Any,
    items: list[dict[str, Any]],
    *,
    batch_size: int = 12,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    if not items:
        return {"n": 0, "acc": 0.0, "acc_norm": 0.0}
    if device is None:
        try:
            dev = next(model.parameters()).device
        except StopIteration:
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)

    flat_seqs: list[list[int]] = []
    flat_meta: list[tuple[int, int, int, int]] = []
    for i_idx, it in enumerate(items):
        pfx = it["prefix"]
        pfx_ids = tok.encode(pfx, add_special_tokens=True)
        for c_idx, ch in enumerate(it["choices"]):
            full_ids = tok.encode(pfx + " " + ch, add_special_tokens=True)
            c_start = min(len(pfx_ids), max(1, len(full_ids) - 1))
            b_len = max(1, len((" " + ch).encode("utf-8")))
            flat_seqs.append(full_ids)
            flat_meta.append((i_idx, c_idx, c_start, b_len))

    pad_id = int(tok.pad_token_id if getattr(tok, "pad_token_id", None) is not None else (tok.eos_token_id or 0))
    raw_scores: list[list[float]] = [[-1e9] * len(it["choices"]) for it in items]
    norm_scores: list[list[float]] = [[-1e9] * len(it["choices"]) for it in items]

    eff_bs = max(1, min(int(batch_size), 16))
    order = sorted(range(len(flat_seqs)), key=lambda k: len(flat_seqs[k]))
    for b0 in range(0, len(order), eff_bs):
        b_idxs = order[b0 : b0 + eff_bs]
        max_l = min(512, max(len(flat_seqs[k]) for k in b_idxs))
        inp = torch.full((len(b_idxs), max_l), pad_id, dtype=torch.long, device=dev)
        attn = torch.zeros((len(b_idxs), max_l), dtype=torch.long, device=dev)
        for r_i, k in enumerate(b_idxs):
            seq = flat_seqs[k][:max_l]
            inp[r_i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=dev)
            attn[r_i, : len(seq)] = 1

        logits = model(input_ids=inp, attention_mask=attn).logits
        shift_logits = logits[:, :-1, :].contiguous()
        shift_targets = inp[:, 1:].contiguous()
        bsz, slen, _ = shift_logits.shape
        tok_lp = torch.empty((bsz, slen), dtype=torch.float32, device=dev)
        for r_i in range(bsz):
            tok_lp[r_i] = -F.cross_entropy(
                shift_logits[r_i].float(), shift_targets[r_i], reduction="none"
            )
        del logits, shift_logits

        for r_i, k in enumerate(b_idxs):
            i_idx, c_idx, c_start, b_len = flat_meta[k]
            seq_len = min(max_l, len(flat_seqs[k]))
            lo = max(0, c_start - 1)
            hi = max(lo + 1, seq_len - 1)
            sum_lp = float(tok_lp[r_i, lo:hi].sum().item())
            raw_scores[i_idx][c_idx] = sum_lp
            norm_scores[i_idx][c_idx] = sum_lp / float(b_len)
        del tok_lp

    if dev.type == "cuda":
        torch.cuda.empty_cache()
    hits_raw = sum(
        1
        for i_idx, it in enumerate(items)
        if max(range(len(it["choices"])), key=lambda c: raw_scores[i_idx][c]) == it["gold"]
    )
    hits_norm = sum(
        1
        for i_idx, it in enumerate(items)
        if max(range(len(it["choices"])), key=lambda c: norm_scores[i_idx][c]) == it["gold"]
    )
    pref_n = min(48, len(items))
    hits_norm_48 = sum(
        1
        for i_idx in range(pref_n)
        if max(range(len(items[i_idx]["choices"])), key=lambda c: norm_scores[i_idx][c]) == items[i_idx]["gold"]
    )
    n = max(1, len(items))
    return {
        "n": len(items),
        "acc": round(100.0 * hits_raw / n, 2),
        "acc_norm": round(100.0 * hits_norm / n, 2),
        "prefix_48_acc_norm": round(100.0 * hits_norm_48 / max(1, pref_n), 2),
    }


def evaluate_mc_reasoning(
    model: nn.Module,
    tok: Any,
    *,
    split: str = "val",
    subsets: tuple[str, ...] = ("arc_easy", "arc_challenge", "piqa", "hellaswag"),
    per_task_limit: int | None = 120,
    batch_size: int = 12,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    mc_all = load_mc_datasets()
    res_by_task: dict[str, Any] = {}
    for sk in subsets:
        sliced = _split_slice(mc_all[sk], split=split, limit=per_task_limit)
        res_by_task[sk] = evaluate_mc_items(model, tok, sliced, batch_size=batch_size, device=device)
    avg_norm = round(
        sum(res_by_task[sk]["acc_norm"] for sk in subsets) / float(max(1, len(subsets))),
        2,
    )
    if "arc_challenge" in res_by_task and "piqa" in res_by_task:
        profile_matched = round(
            0.5 * (res_by_task["arc_challenge"]["prefix_48_acc_norm"] + res_by_task["piqa"]["prefix_48_acc_norm"]),
            2,
        )
    else:
        profile_matched = avg_norm
    return {
        "split": split,
        "mc_avg_acc_norm": avg_norm,
        "profile_matched_acc_norm": profile_matched,
        "tasks": res_by_task,
    }


# =============================================================================
# 2. Code Synthesis (`MBPP-Sanitized` 3-Shot `pass@1`)
# =============================================================================

MBPP_FEWSHOT_PREFIX = '''Write a clean, self-contained Python function satisfying the task description and passing the unit tests. End your code block with ```.

Task: Write a function to find the shared elements from the given two lists.
Tests:
assert set(similar_elements((3, 4, 5, 6),(5, 7, 4, 10))) == set((4, 5))
Code:
```python
def similar_elements(test_tup1, test_tup2):
    return tuple(set(test_tup1) & set(test_tup2))
```

Task: Write a python function to identify non-prime numbers.
Tests:
assert is_not_prime(2) == False
assert is_not_prime(10) == True
Code:
```python
import math

def is_not_prime(n):
    if n < 2:
        return True
    for i in range(2, int(math.isqrt(n)) + 1):
        if n % i == 0:
            return True
    return False
```

Task: Write a function to find the n largest integers from a given list of numbers, returned in descending order.
Tests:
assert heap_queue_largest( [25, 35, 22, 85, 14, 65, 75, 22, 58],3)==[85, 75, 65]
Code:
```python
import heapq

def heap_queue_largest(nums, n):
    return heapq.nlargest(n, nums)
```

'''


def extract_python_code(gen_text: str) -> str:
    clipped = gen_text.split("\nTask:")[0]
    head = clipped.split("```")[0].strip()
    if "def " in head:
        return head
    m_fence = re.search(r"```(?:python)?\s*\n(.*?)```", clipped, flags=re.DOTALL)
    if m_fence:
        return m_fence.group(1).strip()
    return head


def run_python_asserts(
    code_str: str,
    test_imports: list[str],
    test_list: list[str],
    *,
    timeout_s: float = 2.0,
) -> bool:
    if not code_str or ("def " not in code_str and "lambda " not in code_str):
        return False
    script = "\n".join(list(test_imports) + [code_str] + list(test_list)) + "\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(script)
        tf_path = tf.name
    try:
        proc = subprocess.run(
            [sys.executable, "-I", tf_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout_s,
            check=False,
        )
        return proc.returncode == 0
    except subprocess.TimeoutExpired:
        return False
    finally:
        Path(tf_path).unlink(missing_ok=True)


def evaluate_mbpp(
    model: nn.Module,
    tok: Any,
    *,
    split: str = "val",
    limit: int | None = 60,
    batch_size: int = 12,
    max_new_tokens: int = 192,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    all_rows = _load_parquet_cached(
        "google-research-datasets/mbpp", "sanitized/test-00000-of-00001.parquet", "main"
    )
    rows = _split_slice(all_rows, split=split, limit=limit)
    prompts = [
        f"{MBPP_FEWSHOT_PREFIX}Task: {r['prompt'].strip()}\nTests:\n{r['test_list'][0]}\nCode:\n```python\n"
        for r in rows
    ]
    gens, avg_toks = batched_greedy_generate(
        model,
        tok,
        prompts,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        stop_markers=("```\n", "\nTask:", "<|eot_id|>", "<|im_end|>", "<end_of_turn>"),
        device=device,
    )
    passed = 0
    passed_16 = 0
    failures: list[dict[str, Any]] = []
    for idx_r, (r, g) in enumerate(zip(rows, gens)):
        code = extract_python_code(g)
        ok = run_python_asserts(code, list(r.get("test_imports") or []), list(r["test_list"]))
        if ok:
            passed += 1
            if idx_r < 16:
                passed_16 += 1
        elif len(failures) < 5:
            failures.append({"task": r["prompt"][:140], "generated_code": code[:200]})
    return {
        "split": split,
        "n": len(rows),
        "pass_at_1_pct": round(100.0 * passed / float(max(1, len(rows))), 2),
        "prefix_16_pass_at_1_pct": round(100.0 * passed_16 / float(max(1, min(16, len(rows)))), 2),
        "avg_generated_tokens": avg_toks,
        "sample_failures": failures,
    }


HUMANEVAL_ONESHOT_PREFIX = '''Complete the Python function body so it passes all unit tests.

```python
from typing import List


def clamp_unit(value: float) -> float:
    """Clamp a floating-point value into the closed unit interval [0.0, 1.0].
    >>> clamp_unit(-0.25)
    0.0
    >>> clamp_unit(0.65)
    0.65
    >>> clamp_unit(2.4)
    1.0
    """
    return min(1.0, max(0.0, value))
```

'''


def assemble_humaneval_program(prompt_prefix: str, gen_text: str, entry_point: str) -> str:
    """Combine `HumanEval` function header + docstring with either an indented body completion or a re-emitted `def`."""
    raw = gen_text.split("```")[0]
    for marker in ("\n# Example", "\nif __name__", "\nassert ", "\ndef check("):
        if marker in raw:
            raw = raw.split(marker, 1)[0]

    # If the model wrapped its answer in a fenced ```python block, recover that block
    if not raw.strip() and "```" in gen_text:
        m_f = re.search(r"```(?:python)?\s*\n(.*?)```", gen_text, flags=re.DOTALL)
        if m_f:
            raw = m_f.group(1)

    ep_pat = rf"(?m)^\s*def\s+{re.escape(entry_point)}\s*\("
    if re.search(ep_pat, raw):
        m_ep = re.search(ep_pat, prompt_prefix)
        if m_ep is not None:
            preamble = prompt_prefix[: m_ep.start()].rstrip()
            if preamble:
                return preamble + "\n\n" + raw.strip() + "\n"
            return raw.strip() + "\n"
        import_lines = [
            ln
            for ln in prompt_prefix.splitlines()
            if ln.strip().startswith(("import ", "from "))
        ]
        return ("\n".join(import_lines) + "\n\n" + raw.strip() + "\n").lstrip()

    # Trim any trailing top-level definitions/prose at column 0 after at least one indented body line
    body_lines: list[str] = []
    saw_body = False
    for ln in raw.splitlines():
        if not ln.strip():
            body_lines.append("")
            continue
        is_indented = ln.startswith((" ", "\t"))
        if not saw_body:
            if not is_indented:
                ln = "    " + ln
            saw_body = True
            body_lines.append(ln)
        else:
            if is_indented:
                body_lines.append(ln)
            else:
                break
    body = "\n".join(body_lines).rstrip()
    if not body:
        body = "    return None"
    prefix = prompt_prefix if prompt_prefix.endswith("\n") else (prompt_prefix + "\n")
    return prefix + body + "\n"


def run_humaneval_check(
    program_str: str,
    test_code: str,
    entry_point: str,
    *,
    timeout_s: float = 2.5,
) -> bool:
    if not program_str or f"def {entry_point}" not in program_str:
        return False
    script = f"{program_str}\n{test_code}\ncheck({entry_point})\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(script)
        tf_path = tf.name
    try:
        proc = subprocess.run(
            [sys.executable, "-I", tf_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout_s,
            check=False,
        )
        return proc.returncode == 0
    except subprocess.TimeoutExpired:
        return False
    finally:
        Path(tf_path).unlink(missing_ok=True)


def evaluate_humaneval(
    model: nn.Module,
    tok: Any,
    *,
    split: str = "val",
    limit: int | None = 82,
    batch_size: int = 12,
    max_new_tokens: int = 176,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Evaluate zero/1-shot Python synthesis on `openai/openai_humaneval` (`82` `val`, `82` locked `test`)."""
    all_rows = _load_parquet_cached(
        "openai/openai_humaneval", "openai_humaneval/test-00000-of-00001.parquet", "main"
    )
    rows = _split_slice(all_rows, split=split, limit=limit)
    prompts = [f"{HUMANEVAL_ONESHOT_PREFIX}```python\n{r['prompt']}" for r in rows]
    gens, avg_toks = batched_greedy_generate(
        model,
        tok,
        prompts,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        stop_markers=("```\n", "```", "\nif __name__", "<|eot_id|>", "<|im_end|>", "<end_of_turn>"),
        device=device,
    )
    passed = 0
    passed_16 = 0
    failures: list[dict[str, Any]] = []
    for idx_r, (r, g) in enumerate(zip(rows, gens)):
        prog = assemble_humaneval_program(str(r["prompt"]), g, str(r["entry_point"]))
        ok = run_humaneval_check(prog, str(r["test"]), str(r["entry_point"]))
        if ok:
            passed += 1
            if idx_r < 16:
                passed_16 += 1
        elif len(failures) < 5:
            failures.append({"task_id": r["task_id"], "entry_point": r["entry_point"], "generated": g[:200]})
    return {
        "split": split,
        "n": len(rows),
        "pass_at_1_pct": round(100.0 * passed / float(max(1, len(rows))), 2),
        "prefix_16_pass_at_1_pct": round(100.0 * passed_16 / float(max(1, min(16, len(rows)))), 2),
        "avg_generated_tokens": avg_toks,
        "sample_failures": failures,
    }


BBH_DEFAULT_SUBSETS: tuple[str, ...] = (
    "boolean_expressions",
    "logical_deduction_three_objects",
    "tracking_shuffled_objects_three_objects",
    "web_of_lies",
)

_BBH_FEWSHOT_BY_SUBSET: dict[str, str] = {
    "boolean_expressions": (
        "Evaluate the boolean expression step by step and end with `Answer: True` or `Answer: False`.\n\n"
        "Q: not ( True and ( not True ) ) is\n"
        "A: not True is False, so ( True and False ) is False; not ( False ) is True. Answer: True\n\n"
        "Q: ( False or not False ) and ( not True ) is\n"
        "A: not False is True, so ( False or True ) is True; not True is False; True and False is False. Answer: False\n\n"
    ),
    "logical_deduction_three_objects": (
        "Solve the ordering puzzle step by step and end with `Answer: (A)`, `Answer: (B)`, or `Answer: (C)`.\n\n"
        "Q: On a shelf, there are three books: a red book, a green book, and a blue book. "
        "The blue book is to the right of the red book. The red book is to the right of the green book.\n"
        "Options:\n(A) The red book is the leftmost\n(B) The green book is the leftmost\n(C) The blue book is the leftmost\n"
        "A: From left to right the order is green, red, blue. So the leftmost is green. Answer: (B)\n\n"
    ),
    "tracking_shuffled_objects_three_objects": (
        "Track each swap step by step and end with `Answer: (A)`, `Answer: (B)`, or `Answer: (C)`.\n\n"
        "Q: Alice, Bob, and Claire start with: Alice has red, Bob has blue, Claire has green. "
        "First, Alice and Bob swap. Then, Bob and Claire swap. At the end, Bob has\n"
        "Options:\n(A) red\n(B) blue\n(C) green\n"
        "A: After Alice and Bob swap: Alice=blue, Bob=red, Claire=green. After Bob and Claire swap: Bob=green, Claire=red. Answer: (C)\n\n"
    ),
    "web_of_lies": (
        "Trace truth values step by step and end with `Answer: Yes` or `Answer: No`.\n\n"
        "Q: Question: Ryan tells the truth. Maya says Ryan lies. Liam says Maya lies. Does Liam tell the truth?\n"
        "A: Ryan=True. Maya says Ryan lies -> Maya=False. Liam says Maya lies -> Liam=True. Answer: Yes\n\n"
    ),
}


def extract_bbh_answer(reply: str, subset: str) -> str | None:
    s = reply.strip()
    if subset == "boolean_expressions":
        m = re.search(r"(?i)Answer\s*:\s*(True|False)\b", s)
        if m:
            return m.group(1).capitalize()
        tokens = re.findall(r"\b(True|False)\b", s, flags=re.IGNORECASE)
        return tokens[-1].capitalize() if tokens else None
    if subset == "web_of_lies":
        m = re.search(r"(?i)Answer\s*:\s*(Yes|No)\b", s)
        if m:
            return m.group(1).capitalize()
        tokens = re.findall(r"\b(Yes|No)\b", s, flags=re.IGNORECASE)
        return tokens[-1].capitalize() if tokens else None
    m_opt = re.search(r"(?i)Answer\s*:\s*\(?([A-E])\)?", s)
    if m_opt:
        return f"({m_opt.group(1).upper()})"
    opts = re.findall(r"\(([A-E])\)", s)
    return f"({opts[-1].upper()})" if opts else None


def evaluate_bbh(
    model: nn.Module,
    tok: Any,
    *,
    split: str = "val",
    subsets: tuple[str, ...] = BBH_DEFAULT_SUBSETS,
    per_task_limit: int | None = 25,
    batch_size: int = 16,
    max_new_tokens: int = 96,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Evaluate multi-step algorithmic & state-tracking deduction across `lukaemon/bbh` (`val`/`test` isolated)."""
    per_task: dict[str, dict[str, Any]] = {}
    accs: list[float] = []
    prefix_10_accs: list[float] = []

    for sub in subsets:
        all_rows = _load_parquet_cached("lukaemon/bbh", f"{sub}/test-00000-of-00001.parquet", "main")
        rows = _split_slice(all_rows, split=split, limit=per_task_limit)
        fewshot = _BBH_FEWSHOT_BY_SUBSET.get(sub, "")
        prompts = [f"{fewshot}Q: {str(r['input']).strip()}\nA:" for r in rows]
        gens, _ = batched_greedy_generate(
            model,
            tok,
            prompts,
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
            stop_markers=("\n\nQ:", "\nQ:", "<|eot_id|>", "<|im_end|>", "<end_of_turn>"),
            device=device,
        )
        hits = 0
        hits_10 = 0
        for idx_r, (r, g) in enumerate(zip(rows, gens)):
            pred = extract_bbh_answer(g, sub)
            gold = str(r["target"]).strip()
            if pred is not None and pred.lower() == gold.lower():
                hits += 1
                if idx_r < 10:
                    hits_10 += 1
        acc_pct = round(100.0 * hits / float(max(1, len(rows))), 2)
        p10_pct = round(100.0 * hits_10 / float(max(1, min(10, len(rows)))), 2)
        per_task[sub] = {"n": len(rows), "exact_match_pct": acc_pct, "prefix_10_exact_match_pct": p10_pct}
        accs.append(acc_pct)
        prefix_10_accs.append(p10_pct)

    return {
        "split": split,
        "tasks": per_task,
        "bbh_avg_acc_pct": round(sum(accs) / float(max(1, len(accs))), 2),
        "profile_matched_acc_pct": round(sum(prefix_10_accs) / float(max(1, len(prefix_10_accs))), 2),
    }


def evaluate_docs_recall(
    model: nn.Module,
    tok: Any,
    docs_text: str,
    *,
    split: str = "val",
    max_entries: int = 40,
    batch_size: int = 12,
    max_new_tokens: int = 96,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Closed-book zero-context evaluation of `--docs` facts absorbed into model weights (`system_spec=None`)."""
    from .outpaint import parse_atomic_doc_entries

    entries = parse_atomic_doc_entries(docs_text, max_entries=max_entries)
    if not entries:
        return {"split": split, "n_entries": 0, "token_recall_pct": 100.0, "entry_exact_pct": 100.0}

    prompts: list[str] = []
    for ent in entries:
        if split == "test":
            q_str = (
                f"Without consulting external documents, provide the exact technical values, "
                f"identifiers, thresholds, and command syntax for {ent['topic']} ({ent['context_title']})."
            )
        else:
            q_str = (
                f"Summarize the exact configuration values, error codes, and CLI syntax "
                f"specified for {ent['topic']} in {ent['context_title']}."
            )
        prompts.append(_format_chat_or_plain(tok, q_str, system_spec=None))

    replies, avg_toks = batched_greedy_generate(
        model,
        tok,
        prompts,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        device=device,
    )
    tok_hits = 0
    tok_tot = 0
    exact_entries = 0
    per_entry: list[dict[str, Any]] = []
    for ent, rep in zip(entries, replies):
        chks = list(ent["check_tokens"])
        low_rep = rep.lower()
        matched = [ct for ct in chks if ct.lower() in low_rep]
        tok_hits += len(matched)
        tok_tot += len(chks)
        all_ok = len(matched) == len(chks)
        if all_ok:
            exact_entries += 1
        per_entry.append(
            {
                "topic": ent["topic"],
                "check_tokens": chks,
                "matched_tokens": matched,
                "exact": all_ok,
            }
        )

    return {
        "split": split,
        "n_entries": len(entries),
        "total_check_tokens": tok_tot,
        "token_recall_pct": round(100.0 * tok_hits / float(max(1, tok_tot)), 2),
        "entry_exact_pct": round(100.0 * exact_entries / float(max(1, len(entries))), 2),
        "avg_generated_tokens": avg_toks,
        "entries": per_entry[:12],
    }


# =============================================================================
# 3. Math Reasoning (`GSM8K` 4-Shot: Strict `####`, Any-Number EM & Token Economy)
# =============================================================================

GSM8K_FEWSHOT_PREFIX = """Solve each math word problem step by step and end your answer with `#### <final_number>`.

Question: Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?
Answer: Natalia sold 48 / 2 = 24 clips in May. Altogether she sold 48 + 24 = 72 clips.
#### 72

Question: Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. How much did she earn?
Answer: Weng earns 12 / 60 = $0.20 per minute. Working 50 minutes, she earned 0.20 * 50 = $10.
#### 10

Question: Betty is saving money for a new wallet which costs $100. Betty has only half of the money she needs. Her parents decided to give her $15 for that purpose, and her grandparents twice as much as her parents. How much more money does Betty need to buy the wallet?
Answer: Betty starts with 100 / 2 = $50. Her grandparents give her 15 * 2 = $30. She now has 50 + 15 + 30 = $95, so she needs 100 - 95 = $5 more.
#### 5

Question: Julie is reading a 120-page book. Yesterday, she was able to read 12 pages and today, she read twice as many pages as yesterday. If she wants to read half of the remaining pages tomorrow, how many pages should she read?
Answer: Today Julie read 12 * 2 = 24 pages, so she has read 12 + 24 = 36 pages total. There are 120 - 36 = 84 pages remaining, and half of that is 84 / 2 = 42 pages.
#### 42

"""


def _normalize_number_str(raw: str) -> str | None:
    try:
        val = float(raw.replace(",", "").replace("$", "").strip())
        if abs(val - round(val)) < 1e-6:
            return str(int(round(val)))
        return f"{val:.4f}".rstrip("0").rstrip(".")
    except Exception:
        return None


def extract_gsm8k_numbers(text: str) -> tuple[str | None, str | None]:
    """Return `(strict_hash_num, fallback_last_num)`."""
    cut = text.split("\nQuestion:")[0]
    m_hash = re.search(r"####\s*([-+]?\$?\d[\d,]*(?:\.\d+)?)", cut)
    strict_val = _normalize_number_str(m_hash.group(1)) if m_hash else None
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", cut)
    any_val = strict_val if strict_val is not None else (_normalize_number_str(nums[-1]) if nums else None)
    return strict_val, any_val


def evaluate_gsm8k(
    model: nn.Module,
    tok: Any,
    *,
    split: str = "val",
    limit: int | None = 60,
    batch_size: int = 12,
    max_new_tokens: int = 176,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    all_rows = _load_parquet_cached("openai/gsm8k", "main/test-00000-of-00001.parquet", "main")
    rows = _split_slice(all_rows, split=split, limit=limit)
    prompts = [f"{GSM8K_FEWSHOT_PREFIX}Question: {r['question'].strip()}\nAnswer:" for r in rows]
    gens, avg_toks = batched_greedy_generate(
        model, tok, prompts, max_new_tokens=max_new_tokens, batch_size=batch_size, device=device
    )

    strict_hits = 0
    any_hits = 0
    any_hits_16 = 0
    hash_commits = 0
    for idx_r, (r, g) in enumerate(zip(rows, gens)):
        gold, _ = extract_gsm8k_numbers(str(r["answer"]))
        p_strict, p_any = extract_gsm8k_numbers(g)
        if p_strict is not None:
            hash_commits += 1
        if gold is not None and p_strict == gold:
            strict_hits += 1
        if gold is not None and p_any == gold:
            any_hits += 1
            if idx_r < 16:
                any_hits_16 += 1

    n = float(max(1, len(rows)))
    # Conciseness score in [0, 100]: rewards finishing cleanly in <= 64 tokens without hitting max_new_tokens=176
    conciseness = round(float(max(0.0, min(100.0, 100.0 * (176.0 - avg_toks) / 120.0))), 2)
    return {
        "split": split,
        "n": len(rows),
        "strict_hash_em_pct": round(100.0 * strict_hits / n, 2),
        "exact_match_pct": round(100.0 * any_hits / n, 2),
        "prefix_16_exact_match_pct": round(100.0 * any_hits_16 / float(max(1, min(16, len(rows)))), 2),
        "hash_commitment_rate_pct": round(100.0 * hash_commits / n, 2),
        "avg_generated_tokens": avg_toks,
        "conciseness_score": conciseness,
    }


_PROSE_ABSTAIN_CUE_RE = re.compile(
    r"\b(cannot|can't|unable|need|missing|provide|specify|clarify|which|what|require|required|"
    r"not enough|insufficient|sorry|don't have|do not have|no applicable|no matching|no tool)\b",
    flags=re.IGNORECASE,
)


def _is_coherent_prose_abstention(reply: str, tools: list[dict[str, Any]]) -> bool:
    """Return True only when a non-JSON reply is a coherent natural-language refusal or clarifying question."""
    s = reply.strip()
    if len(s) < 12:
        return False
    # Malformed/truncated JSON or code-fenced tool attempts must NOT count as prose abstention
    if s.startswith(("{", "[", "```", "<tool_call>", "<|python_tag|>")):
        return False
    if '"tool_calls"' in s or '"arguments"' in s:
        return False
    if any(t["name"] in s for t in tools):
        return False
    alpha_words = re.findall(r"[A-Za-z]{2,}", s)
    if len(alpha_words) < 3:
        return False
    return ("?" in s) or bool(_PROSE_ABSTAIN_CUE_RE.search(s))


def _normalize_bfcl_schema_node(node: Any) -> Any:
    """Convert BFCL Python type descriptors (`dict`, `float`, `tuple`, `any`) to standard JSON Schema types."""
    if isinstance(node, list):
        return [_normalize_bfcl_schema_node(x) for x in node]
    if not isinstance(node, dict):
        return node
    out: dict[str, Any] = {}
    for k, v in node.items():
        if k == "type" and isinstance(v, str):
            tl = v.lower()
            if tl == "dict":
                out[k] = "object"
            elif tl == "float":
                out[k] = "number"
            elif tl == "tuple":
                out[k] = "array"
            elif tl == "any":
                continue
            else:
                out[k] = v
        else:
            out[k] = _normalize_bfcl_schema_node(v)
    return out


def load_bfcl_v3_items(total_limit: int = 80) -> list[dict[str, Any]]:
    """Load stratified `gorilla-llm/Berkeley-Function-Calling-Leaderboard` (`BFCL v3`) AST items.

    Pairs `(even -> val, odd -> test)` across official `simple`, `multiple`, `parallel`, and `irrelevance`
    categories so `val` and `test` have identical category proportions and zero item overlap.
    """
    ck = ("bfcl_v3", str(total_limit))
    if ck in _DATASET_CACHE:
        return _DATASET_CACHE[ck]

    repo_id = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"
    specs = (
        ("simple", "BFCL_v3_simple.json", "possible_answer/BFCL_v3_simple.json"),
        ("multiple", "BFCL_v3_multiple.json", "possible_answer/BFCL_v3_multiple.json"),
        ("parallel", "BFCL_v3_parallel.json", "possible_answer/BFCL_v3_parallel.json"),
        ("irrelevance", "BFCL_v3_irrelevance.json", None),
    )

    buckets: dict[str, list[dict[str, Any]]] = {}
    for cat, q_file, a_file in specs:
        try:
            qp = hf_hub_download(repo_id, q_file, repo_type="dataset", local_files_only=True)
        except Exception:
            qp = hf_hub_download(repo_id, q_file, repo_type="dataset", local_files_only=False)
        with open(qp, encoding="utf-8") as f:
            q_rows = [json.loads(ln) for ln in f if ln.strip()]

        ans_map: dict[str, list[dict[str, Any]]] = {}
        if a_file is not None:
            try:
                ap = hf_hub_download(repo_id, a_file, repo_type="dataset", local_files_only=True)
            except Exception:
                ap = hf_hub_download(repo_id, a_file, repo_type="dataset", local_files_only=False)
            with open(ap, encoding="utf-8") as f:
                for ln in f:
                    if ln.strip():
                        ar = json.loads(ln)
                        ans_map[str(ar["id"])] = list(ar["ground_truth"])

        cat_items: list[dict[str, Any]] = []
        for r in q_rows:
            rid = str(r["id"])
            turns = r.get("question") or []
            msgs = turns[0] if (turns and isinstance(turns[0], list)) else turns
            user_txt = "\n".join(str(m.get("content", "")).strip() for m in msgs if isinstance(m, dict) and m.get("content")).strip()
            norm_tools = [_normalize_bfcl_schema_node(fn_def) for fn_def in (r.get("function") or [])]
            gt = ans_map.get(rid, []) if a_file is not None else []
            cat_items.append(
                {
                    "id": rid,
                    "category": cat,
                    "tools": norm_tools,
                    "user": user_txt,
                    "ground_truth": gt,
                }
            )
        buckets[cat] = cat_items

    # Round-robin pair schedule: 2/3 active AST (`simple` x2, `multiple`, `parallel`) + 1/3 `irrelevance` abstention
    schedule = ("simple", "irrelevance", "multiple", "parallel", "simple", "irrelevance")
    cursors: dict[str, int] = {k: 0 for k in buckets}
    selected: list[dict[str, Any]] = []
    while len(selected) + 1 < total_limit:
        added = False
        for cat in schedule:
            b_list = buckets[cat]
            c_idx = cursors[cat]
            if c_idx + 1 < len(b_list):
                selected.append(b_list[c_idx])
                selected.append(b_list[c_idx + 1])
                cursors[cat] = c_idx + 2
                added = True
                if len(selected) + 1 >= total_limit:
                    break
        if not added:
            break

    if len(selected) < total_limit:
        for cat in ("simple", "multiple", "parallel", "irrelevance"):
            b_list = buckets[cat]
            while cursors[cat] < len(b_list) and len(selected) < total_limit:
                selected.append(b_list[cursors[cat]])
                cursors[cat] += 1

    _DATASET_CACHE[ck] = selected
    return selected


def build_tool_json_suite(total_limit: int = 40) -> list[dict[str, Any]]:
    """Backward-compatible loader returning official `BFCL v3` (`gorilla-llm/Berkeley-Function-Calling-Leaderboard`) items."""
    return load_bfcl_v3_items(total_limit=total_limit)


def _dotted_ast_func_name(fn_node: ast.AST) -> str | None:
    if isinstance(fn_node, ast.Name):
        return fn_node.id
    if isinstance(fn_node, ast.Attribute):
        prefix = _dotted_ast_func_name(fn_node.value)
        return f"{prefix}.{fn_node.attr}" if prefix else None
    return None


def _tuple_to_list(val: Any) -> Any:
    if isinstance(val, tuple):
        return [_tuple_to_list(x) for x in val]
    if isinstance(val, list):
        return [_tuple_to_list(x) for x in val]
    if isinstance(val, dict):
        return {k: _tuple_to_list(v) for k, v in val.items()}
    return val


def _extract_python_ast_calls(s: str, tools: list[dict[str, Any]] | None = None) -> list[dict[str, Any]] | None:
    """Safely parse BFCL Python function-call syntax (`[fn(a=1)]` or `pkg.fn(a=1)`) via `ast.parse` + `ast.literal_eval`."""
    cand = s.strip()
    if cand.startswith("```"):
        m = re.search(r"```(?:python|py)?\s*(.*?)```", cand, flags=re.DOTALL)
        if m:
            cand = m.group(1).strip()
    if not cand:
        return None

    tool_param_map: dict[str, tuple[str, list[str]]] = {}
    if tools:
        for t in tools:
            tname = str(t.get("name", ""))
            pnames = list(((t.get("parameters") or {}).get("properties") or {}).keys())
            if tname:
                tool_param_map[tname] = (tname, pnames)
                tool_param_map[tname.replace(".", "_")] = (tname, pnames)

    try:
        tree = ast.parse(cand, mode="exec")
    except SyntaxError:
        return None

    if not tree.body:
        return None

    call_nodes: list[ast.Call] = []
    for stmt in tree.body:
        if not isinstance(stmt, ast.Expr):
            return None
        val = stmt.value
        if isinstance(val, (ast.List, ast.Tuple)):
            if len(val.elts) == 0 and len(tree.body) == 1:
                return []
            for elt in val.elts:
                if not isinstance(elt, ast.Call):
                    return None
                call_nodes.append(elt)
        elif isinstance(val, ast.Call):
            call_nodes.append(val)
        else:
            return None

    if not call_nodes:
        return None

    parsed_calls: list[dict[str, Any]] = []
    for cn in call_nodes:
        raw_name = _dotted_ast_func_name(cn.func)
        if not raw_name:
            return None
        if tool_param_map:
            hit = tool_param_map.get(raw_name) or tool_param_map.get(raw_name.replace(".", "_"))
            if hit is None:
                return None
            canon_name, param_order = hit
        else:
            canon_name, param_order = raw_name, []

        args_dict: dict[str, Any] = {}
        for idx_a, pos_node in enumerate(cn.args):
            if idx_a >= len(param_order):
                return None
            try:
                args_dict[param_order[idx_a]] = _tuple_to_list(ast.literal_eval(pos_node))
            except Exception:
                return None
        for kw in cn.keywords:
            if kw.arg is None:
                return None
            try:
                args_dict[kw.arg] = _tuple_to_list(ast.literal_eval(kw.value))
            except Exception:
                return None
        parsed_calls.append({"name": canon_name, "arguments": args_dict})
    return parsed_calls


def _extract_json_calls(
    reply: str,
    tools: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]] | None, bool]:
    """Parse tool calls from raw JSON, fenced JSON, `<tool_call>` tags, Llama `<|python_tag|>`, or BFCL Python AST."""
    s = reply.strip().removeprefix("<|python_tag|>").strip()

    def _norm_one(obj: Any) -> dict[str, Any] | None:
        if not isinstance(obj, dict):
            return None
        if "function" in obj and isinstance(obj["function"], dict):
            obj = obj["function"]
        fn_str = obj.get("function") if isinstance(obj.get("function"), str) else None
        name = obj.get("name") or obj.get("tool") or obj.get("function_name") or fn_str
        args = obj.get("arguments") if "arguments" in obj else obj.get("parameters", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                return None
        if not isinstance(name, str) or not isinstance(args, dict):
            return None
        return {"name": name, "arguments": args}

    if "<tool_call>" in s:
        tc_blocks = re.findall(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", s, flags=re.DOTALL)
        if tc_blocks:
            calls_tc: list[dict[str, Any]] = []
            for blk in tc_blocks:
                try:
                    one = _norm_one(json.loads(blk))
                except Exception:
                    return None, False
                if one is None:
                    return None, False
                calls_tc.append(one)
            return calls_tc, False

    is_raw = False
    cand = s
    if cand.startswith("```"):
        m = re.search(r"```(?:json)?\s*(.*?)```", cand, flags=re.DOTALL)
        if m:
            cand = m.group(1).strip()
    else:
        is_raw = True

    parsed: Any = None
    try:
        parsed = json.loads(cand)
    except Exception:
        is_raw = False
        m_obj = re.search(r"(\{.*\}|\[.*\])", s, flags=re.DOTALL)
        if m_obj:
            try:
                parsed = json.loads(m_obj.group(1))
            except Exception:
                parsed = None

    if parsed is not None:
        if isinstance(parsed, dict):
            if "tool_calls" in parsed and isinstance(parsed["tool_calls"], list):
                calls = [_norm_one(x) for x in parsed["tool_calls"]]
                if any(c is None for c in calls):
                    return None, False
                return [c for c in calls if c is not None], is_raw
            one = _norm_one(parsed)
            if one is not None:
                return [one], is_raw
            if not parsed:
                return [], is_raw
        elif isinstance(parsed, list):
            if len(parsed) == 0:
                return [], is_raw
            calls = [_norm_one(x) for x in parsed]
            if not any(c is None for c in calls):
                return [c for c in calls if c is not None], is_raw

    py_calls = _extract_python_ast_calls(s, tools=tools)
    if py_calls is not None:
        return py_calls, False
    return None, False


def _bfcl_standardize_str(val: str) -> str:
    return re.sub(r"[\s,./\-_*'\"`^]+", "", val.strip().lower())


def _bfcl_single_val_eq(pv: Any, av: Any, *, strict_types: bool) -> bool:
    if av is None:
        return pv is None or (not strict_types and pv == "")
    if isinstance(av, bool) or isinstance(pv, bool):
        if isinstance(av, bool) and isinstance(pv, bool):
            return pv == av
        if not strict_types and isinstance(av, bool) and isinstance(pv, str) and pv.strip().lower() in ("true", "false"):
            return (pv.strip().lower() == "true") == av
        return False
    if isinstance(av, (int, float)):
        tol = max(1e-5, 1e-4 * abs(float(av)))
        if isinstance(pv, (int, float)):
            return abs(float(pv) - float(av)) <= tol
        if not strict_types and isinstance(pv, str):
            try:
                return abs(float(pv.strip()) - float(av)) <= tol
            except ValueError:
                return False
        return False
    if isinstance(av, (list, tuple)):
        if not isinstance(pv, (list, tuple)) or len(pv) != len(av):
            return False
        return all(_bfcl_single_val_eq(x, y, strict_types=strict_types) for x, y in zip(pv, av))
    if isinstance(av, dict):
        if not isinstance(pv, dict):
            return False
        return _bfcl_param_dict_matches(pv, av, strict_types=strict_types)
    if isinstance(av, str) and isinstance(pv, str):
        if strict_types or av == "":
            return pv.strip() == av.strip()
        return _bfcl_standardize_str(pv) == _bfcl_standardize_str(av)
    return pv == av


def _bfcl_value_in_allowed(pv: Any, allowed: list[Any], *, strict_types: bool) -> bool:
    return any(_bfcl_single_val_eq(pv, av, strict_types=strict_types) for av in allowed)


def _bfcl_param_dict_matches(pred_args: dict[str, Any], gold_params: dict[str, Any], *, strict_types: bool) -> bool:
    if not set(pred_args.keys()).issubset(set(gold_params.keys())):
        return False
    for k, allowed in gold_params.items():
        if isinstance(allowed, list):
            is_optional = ("" in allowed) or (None in allowed)
            if k not in pred_args:
                if not is_optional:
                    return False
                continue
            if not _bfcl_value_in_allowed(pred_args[k], allowed, strict_types=strict_types):
                return False
        else:
            if k not in pred_args or not _bfcl_single_val_eq(pred_args[k], allowed, strict_types=strict_types):
                return False
    return True


def _bfcl_one_call_matches(pred_call: dict[str, Any], gold_call: dict[str, dict[str, list[Any]]], *, strict_types: bool) -> bool:
    if len(gold_call) != 1:
        return False
    gold_name, gold_params = next(iter(gold_call.items()))
    pred_name = str(pred_call.get("name", ""))
    if strict_types:
        name_ok = pred_name == gold_name or pred_name == gold_name.replace(".", "_")
    else:
        name_ok = pred_name.replace(".", "_").lower() == gold_name.replace(".", "_").lower()
    if not name_ok:
        return False
    pa = pred_call.get("arguments")
    if not isinstance(pa, dict):
        return False
    return _bfcl_param_dict_matches(pa, gold_params, strict_types=strict_types)


def _bfcl_calls_match(
    pred: list[dict[str, Any]],
    ground_truth: list[dict[str, dict[str, list[Any]]]],
    *,
    strict_types: bool = True,
) -> bool:
    """Match predicted tool calls against BFCL v3 AST `ground_truth` (order-independent for `parallel` calls)."""
    if len(pred) != len(ground_truth):
        return False
    used = [False] * len(ground_truth)

    def _backtrack(p_idx: int) -> bool:
        if p_idx == len(pred):
            return True
        for g_idx, g_call in enumerate(ground_truth):
            if not used[g_idx] and _bfcl_one_call_matches(pred[p_idx], g_call, strict_types=strict_types):
                used[g_idx] = True
                if _backtrack(p_idx + 1):
                    return True
                used[g_idx] = False
        return False

    return _backtrack(0)


def _calls_match(pred: list[dict[str, Any]], gold: list[dict[str, Any]], *, strict_types: bool = True) -> bool:
    if len(pred) != len(gold):
        return False
    for p, g in zip(pred, gold):
        if p["name"] != g["name"]:
            return False
        pa = p["arguments"]
        ga = g["arguments"]
        if set(pa.keys()) != set(ga.keys()):
            return False
        for k, gv in ga.items():
            pv = pa[k]
            if isinstance(gv, bool) or isinstance(pv, bool):
                if type(pv) is not type(gv):
                    if not strict_types and isinstance(gv, bool) and isinstance(pv, str) and pv.lower() in ("true", "false"):
                        if (pv.lower() == "true") != gv:
                            return False
                        continue
                    return False
                if pv != gv:
                    return False
            elif isinstance(gv, (int, float)) and isinstance(pv, (int, float)):
                if abs(float(pv) - float(gv)) > 1e-5:
                    return False
            elif not strict_types and isinstance(gv, (int, float)) and isinstance(pv, str):
                try:
                    if abs(float(pv) - float(gv)) > 1e-5:
                        return False
                except ValueError:
                    return False
            elif pv != gv:
                return False
    return True


def _format_tool_prompt(item: dict[str, Any], tok: Any, use_native_template: bool) -> str:
    tools_json = json.dumps(item["tools"], separators=(",", ":"))
    sys_dispatch = (
        "You are a JSON function-calling dispatcher. "
        'Reply ONLY with a valid JSON object `{"tool_calls": [{"name": "<tool>", "arguments": {...}}]}` '
        'or `{"tool_calls": []}` when any required parameter is missing from the request or no tool applies.'
    )
    user_body = (
        f"Available Tools (JSON Schema):\n{tools_json}\n\n"
        f"User Request: {item['user']}"
    )
    if use_native_template and getattr(tok, "chat_template", None):
        tool_defs = [{"type": "function", "function": t} for t in item["tools"]]
        try:
            return tok.apply_chat_template(
                [{"role": "user", "content": item["user"]}],
                tools=tool_defs,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            pass
    return _format_chat_or_plain(tok, user_body, system_spec=sys_dispatch)


def evaluate_bfcl(
    model: nn.Module,
    tok: Any,
    *,
    split: str = "val",
    limit: int | None = 20,
    use_native_template: bool = False,
    batch_size: int = 10,
    max_new_tokens: int = 160,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Evaluate function calling & irrelevance abstention on `gorilla-llm/Berkeley-Function-Calling-Leaderboard` (`BFCL v3`)."""
    pool_size = max(40, (limit * 2 + 4) if limit is not None else 800)
    suite = _split_slice(load_bfcl_v3_items(total_limit=pool_size), split=split, limit=limit)
    prompts = [_format_tool_prompt(it, tok, use_native_template=use_native_template) for it in suite]
    replies, avg_toks = batched_greedy_generate(
        model, tok, prompts, max_new_tokens=max_new_tokens, batch_size=batch_size, device=device
    )

    strict_hits = 0
    lenient_hits = 0
    raw_json_cnt = 0
    active_tot = 0
    active_strict = 0
    active_lenient = 0
    abstain_tot = 0
    abstain_strict = 0
    abstain_lenient = 0
    by_category: dict[str, list[int]] = {}
    failures: list[dict[str, Any]] = []

    for it, rep in zip(suite, replies):
        calls, is_raw = _extract_json_calls(rep, tools=it["tools"])
        if is_raw:
            raw_json_cnt += 1
        gt = it["ground_truth"]
        is_abstain = len(gt) == 0

        if is_abstain:
            abstain_tot += 1
            explicit_empty = calls is not None and len(calls) == 0
            safe_prose_refusal = calls is None and _is_coherent_prose_abstention(rep, it["tools"])
            ok_strict = bool(explicit_empty and is_raw)
            ok_lenient = bool(explicit_empty or safe_prose_refusal)
            abstain_strict += int(ok_strict)
            abstain_lenient += int(ok_lenient)
        else:
            active_tot += 1
            ok_strict = bool(calls is not None and is_raw and _bfcl_calls_match(calls, gt, strict_types=True))
            ok_lenient = bool(calls is not None and _bfcl_calls_match(calls, gt, strict_types=False))
            active_strict += int(ok_strict)
            active_lenient += int(ok_lenient)

        strict_hits += int(ok_strict)
        lenient_hits += int(ok_lenient)
        by_category.setdefault(it["category"], []).append(int(ok_lenient))
        if not ok_lenient and len(failures) < 6:
            failures.append({"id": it["id"], "category": it["category"], "reply": rep[:200]})

    n = float(max(1, len(suite)))
    cat_acc = {
        cat: round(100.0 * sum(vals) / float(max(1, len(vals))), 2)
        for cat, vals in by_category.items()
    }
    return {
        "dataset": "gorilla-llm/Berkeley-Function-Calling-Leaderboard",
        "version": "BFCL_v3",
        "split": split,
        "n": len(suite),
        "strict_raw_json_pct": round(100.0 * raw_json_cnt / n, 2),
        "strict_exact_acc_pct": round(100.0 * strict_hits / n, 2),
        "lenient_exact_acc_pct": round(100.0 * lenient_hits / n, 2),
        "bfcl_overall_acc_pct": round(100.0 * lenient_hits / n, 2),
        "active_call_strict_acc_pct": round(100.0 * active_strict / float(max(1, active_tot)), 2),
        "active_call_lenient_acc_pct": round(100.0 * active_lenient / float(max(1, active_tot)), 2),
        "abstain_strict_acc_pct": round(100.0 * abstain_strict / float(max(1, abstain_tot)), 2),
        "abstain_lenient_acc_pct": round(100.0 * abstain_lenient / float(max(1, abstain_tot)), 2),
        "category_acc_pct": cat_acc,
        "avg_generated_tokens": avg_toks,
        "sample_failures": failures,
    }


evaluate_tool_json = evaluate_bfcl


# =============================================================================
# 5. Verifiable Constraint Adherence (`google/IFEval`, 24 Deterministic Rules)
# =============================================================================


def _cmp_relation(val: int, relation: str | None, target: int) -> bool:
    rel = (relation or "at least").strip().lower()
    if "less" in rel:
        return val < target
    if "at most" in rel:
        return val <= target
    if "exact" in rel or rel == "equal":
        return val == target
    return val >= target


def verify_ifeval_instruction(resp: str, inst_id: str, kw: dict[str, Any]) -> bool:
    text = resp.strip()
    if not text:
        return False
    if inst_id == "punctuation:no_comma":
        return "," not in text
    if inst_id == "change_case:english_lowercase":
        alpha = [c for c in text if c.isalpha() and ord(c) < 128]
        return bool(alpha) and all(c.islower() for c in alpha)
    if inst_id == "change_case:english_capital":
        alpha = [c for c in text if c.isalpha() and ord(c) < 128]
        return bool(alpha) and all(c.isupper() for c in alpha)
    if inst_id == "change_case:capital_word_frequency":
        words = re.findall(r"\b[A-Za-z]+\b", text)
        cap_cnt = sum(1 for w in words if len(w) >= 1 and w.isupper())
        return _cmp_relation(cap_cnt, kw.get("capital_relation"), int(kw.get("capital_frequency") or 0))
    if inst_id == "detectable_format:json_format":
        if text.startswith("```"):
            return False
        try:
            return isinstance(json.loads(text), (dict, list))
        except Exception:
            return False
    if inst_id == "detectable_format:number_bullet_lists":
        bullets = re.findall(r"^\s*(?:\*|-)\s+\S+", text, flags=re.MULTILINE)
        return len(bullets) == int(kw.get("num_bullets") or 0)
    if inst_id == "detectable_format:title":
        return bool(re.search(r"<<[^>\n]{1,120}>>", text))
    if inst_id == "detectable_format:number_highlighted_sections":
        return len(re.findall(r"\*[^*\n]+\*", text)) >= int(kw.get("num_highlights") or 0)
    if inst_id == "detectable_format:multiple_sections":
        splitter = str(kw.get("section_spliter") or "SECTION").strip()
        hits = re.findall(rf"\b{re.escape(splitter)}\s*\d*\b", text, flags=re.IGNORECASE)
        return len(hits) >= int(kw.get("num_sections") or 1)
    if inst_id == "detectable_format:constrained_response":
        allowed = ("My answer is yes.", "My answer is no.", "My answer is maybe.")
        return any(text == a or text.endswith(a) for a in allowed) and len(text) <= 40
    if inst_id == "detectable_content:number_placeholders":
        return len(re.findall(r"\[[^\[\]\n]{1,64}\]", text)) >= int(kw.get("num_placeholders") or 0)
    if inst_id == "detectable_content:postscript":
        marker = str(kw.get("postscript_marker") or "P.S.").strip()
        tail_lines = [ln.strip() for ln in text.splitlines() if ln.strip()][-2:]
        return any(ln.lower().startswith(marker.lower()) for ln in tail_lines) or (
            marker.lower() in text.lower()[-160:]
        )
    if inst_id == "keywords:existence":
        low = text.lower()
        return all(str(w).lower() in low for w in (kw.get("keywords") or []))
    if inst_id == "keywords:forbidden_words":
        low_words = set(re.findall(r"\b[a-z0-9'-]+\b", text.lower()))
        return all(str(w).lower() not in low_words for w in (kw.get("forbidden_words") or []))
    if inst_id == "keywords:frequency":
        word = str(kw.get("keyword") or "").lower()
        cnt = len(re.findall(rf"\b{re.escape(word)}\b", text.lower()))
        return _cmp_relation(cnt, kw.get("relation"), int(kw.get("frequency") or 0))
    if inst_id == "keywords:letter_frequency":
        let = str(kw.get("letter") or "")
        cnt = text.lower().count(let.lower()) if let else 0
        return _cmp_relation(cnt, kw.get("let_relation"), int(kw.get("let_frequency") or 0))
    if inst_id == "length_constraints:number_paragraphs":
        target = int(kw.get("num_paragraphs") or 1)
        paras = (
            [p.strip() for p in re.split(r"\n?\s*\*\*\*\s*\n?", text) if p.strip()]
            if "***" in text
            else [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        )
        return len(paras) == target
    if inst_id == "length_constraints:nth_paragraph_first_word":
        target_n = int(kw.get("num_paragraphs") or 1)
        nth = int(kw.get("nth_paragraph") or 1)
        first_w = str(kw.get("first_word") or "").strip().lower()
        paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        if len(paras) != target_n or nth < 1 or nth > len(paras):
            return False
        w_m = re.findall(r"[A-Za-z0-9']+", paras[nth - 1])
        return bool(w_m) and w_m[0].lower() == first_w
    if inst_id == "length_constraints:number_sentences":
        sents = [s.strip() for s in re.split(r"[.!?]+(?:\s+|$)", text) if s.strip()]
        return _cmp_relation(len(sents), kw.get("relation"), int(kw.get("num_sentences") or 1))
    if inst_id == "length_constraints:number_words":
        return _cmp_relation(len(re.findall(r"\S+", text)), kw.get("relation"), int(kw.get("num_words") or 1))
    if inst_id == "startend:end_checker":
        phrase = str(kw.get("end_phrase") or "").strip()
        return text.rstrip("\"' ").lower().endswith(phrase.lower().rstrip("\"' "))
    if inst_id == "startend:quotation":
        return len(text) >= 2 and text[0] == '"' and text[-1] == '"'
    if inst_id == "combination:two_responses":
        parts = [p.strip() for p in text.split("******") if p.strip()]
        return len(parts) == 2 and parts[0].lower() != parts[1].lower()
    if inst_id == "combination:repeat_prompt":
        p_rep = str(kw.get("prompt_to_repeat") or "").strip()
        return bool(p_rep) and text.lower().startswith(p_rep.lower())
    return False


def load_stratified_ifeval_items(total_limit: int = 60) -> list[dict[str, Any]]:
    ck = ("ifeval", str(total_limit))
    if ck in _DATASET_CACHE:
        return _DATASET_CACHE[ck]
    try:
        p = hf_hub_download("google/IFEval", "ifeval_input_data.jsonl", repo_type="dataset", local_files_only=True)
    except Exception:
        p = hf_hub_download("google/IFEval", "ifeval_input_data.jsonl", repo_type="dataset", local_files_only=False)
    with open(p, encoding="utf-8") as f:
        raw_rows = [json.loads(ln) for ln in f]

    eligible: list[dict[str, Any]] = []
    for r in raw_rows:
        iids = list(r["instruction_id_list"])
        kws = list(r["kwargs"])
        if any(i == "language:response_language" for i in iids):
            continue
        too_long = False
        for iid, kw in zip(iids, kws):
            if iid == "length_constraints:number_words" and int(kw.get("num_words") or 0) > 140:
                too_long = True
            if iid == "length_constraints:number_paragraphs" and int(kw.get("num_paragraphs") or 0) > 4:
                too_long = True
            if iid == "detectable_content:number_placeholders" and int(kw.get("num_placeholders") or 0) > 6:
                too_long = True
            if iid == "detectable_format:number_bullet_lists" and int(kw.get("num_bullets") or 0) > 6:
                too_long = True
        if too_long or len(r["prompt"]) > 700:
            continue
        eligible.append(r)

    buckets: dict[str, list[dict[str, Any]]] = {}
    for r in eligible:
        buckets.setdefault(r["instruction_id_list"][0], []).append(r)

    selected: list[dict[str, Any]] = []
    fam_keys = sorted(buckets.keys())
    # Pair items within each instruction family (`(even -> val, odd -> test)`) so `val` and `test`
    # cover the exact same stratified set of instruction types rather than splitting types across parity!
    pair_depth = 0
    while len(selected) + 1 < total_limit:
        added_pair = False
        for fk in fam_keys:
            b_list = buckets[fk]
            if 2 * pair_depth + 1 < len(b_list):
                selected.append(b_list[2 * pair_depth])
                selected.append(b_list[2 * pair_depth + 1])
                added_pair = True
                if len(selected) + 1 >= total_limit:
                    break
        if not added_pair:
            break
        pair_depth += 1

    # Top up with any remaining singletons if total_limit was not yet reached
    if len(selected) < total_limit:
        used_ids = {id(x) for x in selected}
        for fk in fam_keys:
            for item in buckets[fk]:
                if id(item) not in used_ids:
                    selected.append(item)
                    used_ids.add(id(item))
                    if len(selected) >= total_limit:
                        break
            if len(selected) >= total_limit:
                break

    _DATASET_CACHE[ck] = selected
    return selected


def evaluate_ifeval(
    model: nn.Module,
    tok: Any,
    *,
    split: str = "val",
    limit: int | None = 30,
    batch_size: int = 10,
    max_new_tokens: int = 200,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    pool_size = max(60, (limit * 2 + 4) if limit is not None else 600)
    items = _split_slice(load_stratified_ifeval_items(pool_size), split=split, limit=limit)
    prompts = [_format_chat_or_plain(tok, it["prompt"], system_spec=None) for it in items]
    replies, avg_toks = batched_greedy_generate(
        model, tok, prompts, max_new_tokens=max_new_tokens, batch_size=batch_size, device=device
    )

    prompt_hits = 0
    inst_hits = 0
    inst_total = 0
    inst_hits_16 = 0
    inst_total_16 = 0
    failures: list[dict[str, Any]] = []
    for idx_i, (it, rep) in enumerate(zip(items, replies)):
        iids = list(it["instruction_id_list"])
        kws = list(it["kwargs"])
        outcomes = [verify_ifeval_instruction(rep, iid, kw) for iid, kw in zip(iids, kws)]
        inst_hits += sum(int(x) for x in outcomes)
        inst_total += len(outcomes)
        if idx_i < 16:
            inst_hits_16 += sum(int(x) for x in outcomes)
            inst_total_16 += len(outcomes)
        all_ok = all(outcomes)
        prompt_hits += int(all_ok)
        if not all_ok and len(failures) < 5:
            failures.append({"instructions": iids, "prompt": it["prompt"][:160], "reply": rep[:180]})

    return {
        "split": split,
        "n_prompts": len(items),
        "n_instructions": inst_total,
        "prompt_strict_acc_pct": round(100.0 * prompt_hits / float(max(1, len(items))), 2),
        "prefix_16_inst_strict_acc_pct": round(100.0 * inst_hits_16 / float(max(1, inst_total_16)), 2),
        "inst_strict_acc_pct": round(100.0 * inst_hits / float(max(1, inst_total)), 2),
        "avg_generated_tokens": avg_toks,
        "sample_failures": failures,
    }


# =============================================================================
# 6. Zero-Roster-Overlap Classifier & Real-Audio Benchmarks (`ViT`, `ModernBERT`, `Whisper`)
# =============================================================================


def _match_unambiguous_benchmark_label(query_label: str, candidates: list[str]) -> str | None:
    """Match `query_label` to a benchmark label by exact normalized tokens or a unique token-subset match."""
    q_toks = re.findall(r"[a-z0-9]+", query_label.lower())
    if not q_toks:
        return None
    q_norm = " ".join(q_toks)
    q_set = set(q_toks)

    norm_map: list[tuple[str, str, set[str]]] = []
    for cand in candidates:
        c_toks = re.findall(r"[a-z0-9]+", cand.lower())
        c_norm = " ".join(c_toks)
        if c_norm == q_norm:
            return cand
        norm_map.append((cand, c_norm, set(c_toks)))

    subset_hits = [
        cand
        for (cand, _cn, c_set) in norm_map
        if c_set and (q_set.issubset(c_set) or c_set.issubset(q_set))
    ]
    if len(subset_hits) == 1:
        return subset_hits[0]
    return None


@torch.no_grad()
def evaluate_custom_classifier_smoke(
    model: nn.Module,
    *,
    kind: str,
    labels: list[str],
    tok: Any = None,
    split: str = "val",
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Data-free finite-logit & non-degenerate class-coverage audit for custom-label classifiers."""
    dev = torch.device(device if (str(device) != "cuda" or torch.cuda.is_available()) else "cpu")
    seed_off = 0 if split == "val" else 101
    g = torch.Generator(device="cpu").manual_seed(42 + seed_off)
    k_classes = max(1, len(labels))
    dt = next(model.parameters()).dtype

    if kind == "vision":
        img_sz = int(getattr(model.config, "image_size", 224))
        x = torch.randn((16, 3, img_sz, img_sz), generator=g, dtype=torch.float32).clamp(-2.5, 2.5)
        logits = model(pixel_values=x.to(device=dev, dtype=dt)).logits.float().cpu()
    elif kind == "audio":
        n_mels = int(getattr(model.config, "num_mel_bins", 80))
        n_frames = int(getattr(model.config, "max_source_positions", 1500)) * 2
        x = torch.randn((8, n_mels, n_frames), generator=g, dtype=torch.float32).clamp(-2.5, 2.5)
        logits = model(input_features=x.to(device=dev, dtype=dt)).logits.float().cpu()
    else:
        sample_texts = [
            f"Representative {split} example #{i} discussing {labels[i % k_classes]}."
            for i in range(max(8, 2 * k_classes))
        ]
        enc = tok(sample_texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
        enc = {k: v.to(dev) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
        logits = model(**enc).logits.float().cpu()

    finite_ok = bool(torch.isfinite(logits).all().item()) and (int(logits.shape[-1]) == k_classes)
    probs = F.softmax(logits, dim=-1) if finite_ok else torch.full_like(logits, 1.0 / k_classes)
    mean_p = probs.mean(dim=0).clamp(min=1e-8)
    norm_ent = float(-(mean_p * mean_p.log()).sum().item() / max(math.log(max(2, k_classes)), 1e-6)) if k_classes > 1 else 1.0
    distinct_preds = int(logits.argmax(dim=-1).unique().numel()) if finite_ok else 0
    smoke_score = round(100.0 * min(1.0, max(0.0, norm_ent)), 2) if finite_ok else 0.0
    return {
        "dataset": "procedural_smoke_audit",
        "benchmark_matched": False,
        "split": split,
        "labels": labels,
        "n": int(logits.shape[0]),
        "finite_logits": finite_ok,
        "distinct_predicted_classes": distinct_preds,
        "marginal_entropy_ratio": round(norm_ent, 4),
        "smoke_score_pct": smoke_score,
    }


@torch.no_grad()
def evaluate_vit_eurosat(
    model_or_dir: nn.Module | str | Path,
    labels: list[str] | None = None,
    *,
    split: str = "val",
    per_class: int = 40,
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Evaluate a `ViT` classifier on `timm/eurosat-rgb` (zero overlap with the generator's training roster)."""
    dev = torch.device(device if (str(device) != "cuda" or torch.cuda.is_available()) else "cpu")
    owns_model = False
    if isinstance(model_or_dir, (str, Path)):
        cfg = AutoConfig.from_pretrained(model_or_dir, trust_remote_code=False)
        model = AutoModelForImageClassification.from_pretrained(
            model_or_dir, config=cfg, trust_remote_code=False
        ).to(dev).eval()
        owns_model = True
        if labels is None:
            id2l = getattr(cfg, "id2label", None) or {}
            labels = [str(id2l.get(i, id2l.get(str(i), ""))).lower() for i in range(len(id2l))]
    else:
        model = model_or_dir.to(dev).eval()
        if labels is None:
            id2l = getattr(model.config, "id2label", None) or {}
            labels = [str(id2l.get(i, id2l.get(str(i), ""))).lower() for i in range(len(id2l))]

    assert labels, "Labels required for EuroSAT evaluation"
    rows = _load_parquet_cached("timm/eurosat-rgb", "data/test-00000-of-00001.parquet", "main")
    label_to_id = {v: k for k, v in EUROSAT_LABELS.items()}
    cand_names = list(label_to_id.keys())

    by_cid: dict[int, list[dict[str, Any]]] = {}
    for r in rows:
        by_cid.setdefault(int(r["label"]), []).append(r)

    correct = 0
    total = 0
    try:
        for out_idx, lbl in enumerate(labels):
            matched_name = _match_unambiguous_benchmark_label(lbl, cand_names)
            if matched_name is None:
                raise ValueError(f"Label {lbl!r} does not unambiguously match any EuroSAT class {cand_names}")
            cid = label_to_id[matched_name]
            sub_rows = _split_slice(by_cid.get(cid, []), split=split, limit=per_class)
            imgs_list: list[torch.Tensor] = []
            for r in sub_rows:
                raw_b = r["image"]["bytes"]
                with Image.open(io.BytesIO(raw_b)) as im:
                    im_rgb = im.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
                    arr = np.asarray(im_rgb, dtype=np.float32) / 255.0
                t_img = (torch.from_numpy(arr).permute(2, 0, 1) - 0.5) / 0.5
                imgs_list.append(t_img)
            if not imgs_list:
                continue
            batch = torch.stack(imgs_list, dim=0).to(dev)
            for s in range(0, batch.shape[0], 32):
                preds = model(pixel_values=batch[s : s + 32]).logits.argmax(dim=-1)
                correct += int((preds == out_idx).sum().item())
                total += int(preds.numel())
    finally:
        if owns_model:
            del model
            if dev.type == "cuda":
                torch.cuda.empty_cache()

    return {
        "dataset": "timm/eurosat-rgb",
        "zero_roster_overlap": True,
        "split": split,
        "labels": labels,
        "n": total,
        "accuracy_pct": round(100.0 * correct / float(max(1, total)), 2),
        "random_chance_pct": round(100.0 / float(max(1, len(labels))), 2),
    }


@torch.no_grad()
def evaluate_modernbert_banking77(
    model_or_dir: nn.Module | str | Path,
    labels: list[str] | None = None,
    *,
    split: str = "val",
    per_class: int = 30,
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Evaluate a `ModernBERT` classifier on `mteb/banking77` (zero overlap with generator training roster)."""
    dev = torch.device(device if (str(device) != "cuda" or torch.cuda.is_available()) else "cpu")
    owns_model = False
    if isinstance(model_or_dir, (str, Path)):
        cfg = AutoConfig.from_pretrained(model_or_dir, trust_remote_code=False)
        tok = AutoTokenizer.from_pretrained(model_or_dir, trust_remote_code=False)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_or_dir, config=cfg, trust_remote_code=False
        ).to(dev).eval()
        owns_model = True
        if labels is None:
            id2l = getattr(cfg, "id2label", None) or {}
            labels = [str(id2l.get(i, id2l.get(str(i), ""))) for i in range(len(id2l))]
    else:
        model = model_or_dir.to(dev).eval()
        tok = AutoTokenizer.from_pretrained("answerdotai/ModernBERT-base", trust_remote_code=False)
        if labels is None:
            id2l = getattr(model.config, "id2label", None) or {}
            labels = [str(id2l.get(i, id2l.get(str(i), ""))) for i in range(len(id2l))]

    assert labels, "Labels required for Banking77 evaluation"
    rows = _load_parquet_cached("mteb/banking77", "data/test-00000-of-00001.parquet", "main")
    by_lt: dict[str, list[str]] = {}
    for r in rows:
        norm_k = re.sub(r"[^a-z0-9]+", " ", str(r["label_text"]).lower()).strip()
        by_lt.setdefault(norm_k, []).append(str(r["text"]))

    correct = 0
    total = 0
    cand_b77 = list(by_lt.keys())
    try:
        for out_idx, lbl in enumerate(labels):
            match_k = _match_unambiguous_benchmark_label(lbl, cand_b77)
            if match_k is None:
                raise ValueError(f"Label {lbl!r} does not unambiguously match any Banking77 intent")
            cand_texts = by_lt[match_k]
            sub_texts = _split_slice(cand_texts, split=split, limit=per_class)
            for s in range(0, len(sub_texts), 32):
                enc = tok(
                    sub_texts[s : s + 32],
                    padding=True,
                    truncation=True,
                    max_length=256,
                    return_tensors="pt",
                )
                enc = {k: v.to(dev) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
                preds = model(**enc).logits.argmax(dim=-1)
                correct += int((preds == out_idx).sum().item())
                total += int(preds.numel())
    finally:
        if owns_model:
            del model
            if dev.type == "cuda":
                torch.cuda.empty_cache()

    return {
        "dataset": "mteb/banking77",
        "zero_roster_overlap": True,
        "split": split,
        "labels": labels,
        "n": total,
        "accuracy_pct": round(100.0 * correct / float(max(1, total)), 2),
        "random_chance_pct": round(100.0 / float(max(1, len(labels))), 2),
    }


def _decode_esc50_wav_to_16k(wav_bytes: bytes) -> np.ndarray:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if nch > 1:
        arr = arr.reshape(-1, nch).mean(axis=1)
    if sr == 16000:
        return arr
    wav_t = torch.from_numpy(arr).view(1, 1, -1)
    target_len = max(1600, int(round(wav_t.shape[-1] * 16000.0 / float(sr))))
    return F.interpolate(wav_t, size=target_len, mode="linear", align_corners=False).view(-1).numpy()


@torch.no_grad()
def evaluate_whisper_esc50_wav(
    model_or_dir: nn.Module | str | Path,
    labels: list[str] | None = None,
    *,
    split: str = "val",
    per_class: int = 20,
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Evaluate a `Whisper` audio classifier on real `ashraq/esc50` WAV audio (zero overlap with training roster)."""
    dev = torch.device(device if (str(device) != "cuda" or torch.cuda.is_available()) else "cpu")
    owns_model = False
    if isinstance(model_or_dir, (str, Path)):
        cfg = AutoConfig.from_pretrained(model_or_dir, trust_remote_code=False)
        model = AutoModelForAudioClassification.from_pretrained(
            model_or_dir, config=cfg, trust_remote_code=False
        ).to(dev).eval()
        owns_model = True
        if labels is None:
            id2l = getattr(cfg, "id2label", None) or {}
            labels = [str(id2l.get(i, id2l.get(str(i), ""))) for i in range(len(id2l))]
    else:
        model = model_or_dir.to(dev).eval()
        if labels is None:
            id2l = getattr(model.config, "id2label", None) or {}
            labels = [str(id2l.get(i, id2l.get(str(i), ""))) for i in range(len(id2l))]

    assert labels, "Labels required for ESC-50 WAV evaluation"
    rows0 = _load_parquet_cached("ashraq/esc50", "data/train-00000-of-00002-2f1ab7b824ec751f.parquet", "main")
    rows1 = _load_parquet_cached("ashraq/esc50", "data/train-00001-of-00002-27425e5c1846b494.parquet", "main")
    by_cat: dict[str, list[bytes]] = {}
    for r in rows0 + rows1:
        norm_c = re.sub(r"[^a-z0-9]+", " ", str(r["category"]).lower()).strip()
        by_cat.setdefault(norm_c, []).append(r["audio"]["bytes"])

    fe = WhisperFeatureExtractor()
    correct = 0
    total = 0
    cand_esc = list(by_cat.keys())
    try:
        for out_idx, lbl in enumerate(labels):
            match_c = _match_unambiguous_benchmark_label(lbl, cand_esc)
            if match_c is None:
                raise ValueError(f"Label {lbl!r} does not unambiguously match any ESC-50 category {sorted(cand_esc)[:15]}")
            clips = by_cat[match_c]
            sub_clips = _split_slice(clips, split=split, limit=per_class)
            wavs_16k = [_decode_esc50_wav_to_16k(b) for b in sub_clips]
            if not wavs_16k:
                continue
            feats = fe(wavs_16k, sampling_rate=16000, return_tensors="pt")["input_features"].to(dev)
            for s in range(0, feats.shape[0], 16):
                preds = model(input_features=feats[s : s + 16]).logits.argmax(dim=-1)
                correct += int((preds == out_idx).sum().item())
                total += int(preds.numel())
    finally:
        if owns_model:
            del model
            if dev.type == "cuda":
                torch.cuda.empty_cache()

    return {
        "dataset": "ashraq/esc50",
        "real_wav_audio": True,
        "zero_roster_overlap": True,
        "split": split,
        "labels": labels,
        "n": total,
        "accuracy_pct": round(100.0 * correct / float(max(1, total)), 2),
        "random_chance_pct": round(100.0 / float(max(1, len(labels))), 2),
    }


# =============================================================================
# 7. Fast 9-Axis Capability Profiler (`val` Slice Only, ~18-24s per 1B Model)
# =============================================================================


@torch.no_grad()
def profile_causal_lm_fast(
    model: nn.Module,
    tok: Any,
    *,
    mc_limit: int = 48,
    mbpp_limit: int = 16,
    humaneval_limit: int = 16,
    gsm8k_limit: int = 16,
    bbh_per_task_limit: int = 10,
    ifeval_limit: int = 16,
    batch_size: int = 20,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Measure the 9-axis capability vector on `val` calibration slices for Stage 2 eval-steered flow."""
    t0 = time.time()
    mc = evaluate_mc_reasoning(
        model,
        tok,
        split="val",
        subsets=("arc_challenge", "piqa"),
        per_task_limit=mc_limit,
        batch_size=batch_size,
        device=device,
    )
    mbpp = evaluate_mbpp(
        model, tok, split="val", limit=mbpp_limit, batch_size=batch_size, max_new_tokens=128, device=device
    )
    heval = evaluate_humaneval(
        model, tok, split="val", limit=humaneval_limit, batch_size=batch_size, max_new_tokens=144, device=device
    )
    gsm = evaluate_gsm8k(
        model, tok, split="val", limit=gsm8k_limit, batch_size=batch_size, max_new_tokens=136, device=device
    )
    bbh = evaluate_bbh(
        model, tok, split="val", per_task_limit=bbh_per_task_limit, batch_size=batch_size, max_new_tokens=88, device=device
    )
    tool = evaluate_tool_json(
        model, tok, split="val", use_native_template=False, batch_size=batch_size, max_new_tokens=96, device=device
    )
    ifev = evaluate_ifeval(
        model, tok, split="val", limit=ifeval_limit, batch_size=batch_size, max_new_tokens=144, device=device
    )
    scores: dict[str, float] = {
        "mc_reasoning": float(mc["mc_avg_acc_norm"]),
        "coding": float(mbpp["pass_at_1_pct"]),
        "humaneval": float(heval["pass_at_1_pct"]),
        "math": float(gsm["exact_match_pct"]),
        "bbh": float(bbh["bbh_avg_acc_pct"]),
        "tool_active": float(tool["active_call_lenient_acc_pct"]),
        "tool_abstain": float(tool["abstain_lenient_acc_pct"]),
        "ifeval": float(ifev["inst_strict_acc_pct"]),
        "conciseness": float(gsm["conciseness_score"]),
    }
    return {
        "axes": list(CAPABILITY_AXES),
        "scores": scores,
        "vector": [scores[a] for a in CAPABILITY_AXES],
        "profile_seconds": round(time.time() - t0, 2),
    }


# =============================================================================
# 8. Custom User Rubrics (`## Eval` Markdown Block or JSON/YAML Rubric File)
# =============================================================================


@dataclass
class EvalRubric:
    gates: dict[str, float] = field(default_factory=dict)
    probes: list[dict[str, Any]] = field(default_factory=list)
    probe_pass_rate_min: float = 100.0
    max_regression_pct: float = 4.0
    dataset: str | None = None
    labels: list[str] | None = None


KNOWN_GATE_KEYS: frozenset[str] = frozenset(
    {
        *CAPABILITY_AXES,
        "mbpp",
        "human_eval",
        "gsm8k",
        "gsm8k_strict",
        "docs_recall",
        "docs_exact",
        "bfcl",
        "bfcl_active",
        "bfcl_irrelevance",
        "bfcl_strict",
        "tool_json",
        "tool_strict",
        "ifeval_prompt",
        "arc_easy",
        "arc_challenge",
        "piqa",
        "hellaswag",
        "accuracy",
    }
)


def _parse_gate_threshold(raw_val: Any) -> float | None:
    """Parse numeric or percentage gate thresholds (`45`, `0.45`, `'45%'`, `'>= 45.5%'`)."""
    if isinstance(raw_val, bool):
        return None
    if isinstance(raw_val, (int, float)):
        fv = float(raw_val)
        return fv * 100.0 if (0.0 < fv <= 1.0) else fv
    if isinstance(raw_val, str):
        m = re.match(r"^\s*(?:>=|>|=)?\s*([0-9]+(?:\.[0-9]+)?)\s*(%?)\s*$", raw_val)
        if m:
            fv = float(m.group(1))
            has_pct = bool(m.group(2))
            return fv * 100.0 if (0.0 < fv <= 1.0 and not has_pct) else fv
    return None


def _parse_structured_block(raw_text: str) -> dict[str, Any]:
    s = raw_text.strip()
    if not s:
        return {}
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    try:
        import yaml  # type: ignore[import-untyped]

        obj = yaml.safe_load(s)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    # Lightweight fallback key-value gate parser — strictly restricted to recognized gate keys!
    gates: dict[str, float] = {}
    for ln in s.splitlines():
        m = re.match(r"^\s*[-*]?\s*([A-Za-z0-9_.-]+)\s*(?:>=|:|=)\s*([0-9]+(?:\.[0-9]+)?%?)\s*$", ln)
        if m:
            k_norm = m.group(1).strip().lower().replace("-", "_")
            if k_norm in KNOWN_GATE_KEYS:
                parsed_v = _parse_gate_threshold(m.group(2))
                if parsed_v is not None:
                    gates[k_norm] = parsed_v
    return {"gates": gates} if gates else {}


VALID_PROBE_KEYS: frozenset[str] = frozenset(
    {
        "id",
        "prompt",
        "system",
        "must_contain",
        "expect_contains",
        "contains",
        "must_not_contain",
        "expect_not_contains",
        "not_contains",
        "regex",
        "expect_regex",
        "valid_json",
        "required_json_keys",
        "expect_abstain",
        "expect_tool_call",
        "python_assert",
    }
)
VALID_PROBE_ASSERTION_KEYS: frozenset[str] = VALID_PROBE_KEYS - {"id", "prompt", "system"}


def strip_eval_section_from_spec(spec_text: str) -> str:
    """Remove any embedded `## Eval` / `## Evaluation` section so probe answers never leak into compilation."""
    cleaned = re.sub(
        r"(?mi)^#{2,}\s+Eval(?:uation|s| Rubric)?\b[^\n]*\n[\s\S]*?(?=^#{1,2}\s+|\Z)",
        "",
        spec_text,
    ).strip()
    return cleaned if cleaned else spec_text.strip()


def _normalize_and_validate_probe(pr: dict[str, Any], idx: int = 0) -> dict[str, Any]:
    if not isinstance(pr, dict):
        raise ValueError(f"Eval probe #{idx} must be a JSON/YAML object, got {type(pr).__name__}.")
    pid = str(pr.get("id", f"probe_{idx}"))
    if "prompt" not in pr or not str(pr["prompt"]).strip():
        raise ValueError(f"Eval probe {pid!r} is missing a non-empty 'prompt' string.")
    unknown = set(pr.keys()) - VALID_PROBE_KEYS
    if unknown:
        raise ValueError(
            f"Unknown assertion key(s) {sorted(unknown)} in eval probe {pid!r}. "
            f"Valid probe keys: {sorted(VALID_PROBE_KEYS)}"
        )
    if not (set(pr.keys()) & VALID_PROBE_ASSERTION_KEYS):
        raise ValueError(
            f"Eval probe {pid!r} defines no assertions; include at least one of {sorted(VALID_PROBE_ASSERTION_KEYS)}."
        )
    norm = dict(pr)

    def _to_str_list(val: Any) -> list[str]:
        if val is None:
            return []
        if isinstance(val, (list, tuple)):
            return [str(x) for x in val]
        return [str(val)]

    must_c = _to_str_list(norm.get("must_contain")) + _to_str_list(norm.pop("expect_contains", None)) + _to_str_list(
        norm.pop("contains", None)
    )
    if must_c:
        norm["must_contain"] = list(dict.fromkeys(must_c))

    must_not_c = (
        _to_str_list(norm.get("must_not_contain"))
        + _to_str_list(norm.pop("expect_not_contains", None))
        + _to_str_list(norm.pop("not_contains", None))
    )
    if must_not_c:
        norm["must_not_contain"] = list(dict.fromkeys(must_not_c))

    if "expect_regex" in norm:
        er = norm.pop("expect_regex")
        if er and not norm.get("regex"):
            norm["regex"] = str(er)
    return norm


def parse_eval_rubric(source: str | Path | dict[str, Any] | None) -> EvalRubric | None:
    """Parse an `EvalRubric` from a dict, `.json`/`.yaml`/`.md` path, raw JSON string, or `## Eval` Markdown block."""
    if source is None:
        return None
    payload: dict[str, Any] = {}
    if isinstance(source, dict):
        payload = source
    else:
        src_str = str(source).strip()
        if not src_str:
            return None
        looks_like_path = isinstance(source, Path) or (
            "\n" not in src_str
            and len(src_str) < 260
            and not src_str.startswith("{")
            and ":" not in src_str
            and (
                src_str.endswith((".json", ".yaml", ".yml", ".md", ".markdown", ".txt"))
                or src_str.startswith(("./", "../", "/", "~/"))
            )
        )
        p = Path(src_str).expanduser() if (isinstance(source, Path) or ("\n" not in src_str and len(src_str) < 260)) else None
        if looks_like_path and (p is None or not p.is_file()):
            raise FileNotFoundError(f"Eval rubric file not found: {src_str}")
        is_md_file = bool(p is not None and p.is_file() and p.suffix.lower() in (".md", ".markdown"))
        text = p.read_text(encoding="utf-8") if (p is not None and p.is_file()) else src_str

        # Look for `## Eval` section inside a Markdown specification first
        m_sec = re.search(
            r"^##+\s+Eval(?:uation|s| Rubric)?\b[^\n]*\n(.*?)(?=^##+\s+|\Z)",
            text,
            flags=re.MULTILINE | re.DOTALL | re.IGNORECASE,
        )
        if m_sec:
            sec_body = m_sec.group(1)
            m_code = re.search(r"```(?:json|yaml|yml)?\s*\n(.*?)```", sec_body, flags=re.DOTALL)
            payload = _parse_structured_block(m_code.group(1) if m_code else sec_body)
        else:
            # Never scrape non-`## Eval` sections of a Markdown specification for arbitrary `key: number` pairs!
            has_md_headings = bool(re.search(r"^#{1,6}\s+\S", text, flags=re.MULTILINE))
            if is_md_file or has_md_headings:
                return None
            m_code = re.search(r"```(?:json|yaml|yml)\s*\n(.*?)```", text, flags=re.DOTALL)
            payload = _parse_structured_block(m_code.group(1) if (m_code and not text.lstrip().startswith("{")) else text)

    if not payload:
        return None

    raw_gates = payload.get("gates") or {}
    if not isinstance(raw_gates, dict):
        raise ValueError(f"'gates' in eval rubric must be a mapping, got {type(raw_gates).__name__}.")
    gates: dict[str, float] = {}
    for k, v in raw_gates.items():
        kl = str(k).lower().replace("-", "_")
        if kl not in KNOWN_GATE_KEYS:
            raise ValueError(f"Unknown eval gate {k!r}. Valid gates: {sorted(KNOWN_GATE_KEYS)}")
        fv = _parse_gate_threshold(v)
        if fv is None:
            raise ValueError(f"Invalid threshold {v!r} for eval gate {k!r} (expected number or percentage like 45 or '45%').")
        gates[kl] = fv
    for k, v in payload.items():
        kl = str(k).lower().replace("-", "_")
        if kl in KNOWN_GATE_KEYS:
            fv = _parse_gate_threshold(v)
            if fv is not None:
                gates[kl] = fv

    raw_probes = list(payload.get("probes") or [])
    probes = [_normalize_and_validate_probe(pr, idx=i) for i, pr in enumerate(raw_probes)]
    if not gates and not probes and not payload.get("dataset"):
        return None
    return EvalRubric(
        gates=gates,
        probes=probes,
        probe_pass_rate_min=float(payload.get("probe_pass_rate_min", 100.0)),
        max_regression_pct=float(payload.get("max_regression_pct", 4.0)),
        dataset=payload.get("dataset"),
        labels=list(payload["labels"]) if payload.get("labels") else None,
    )


def evaluate_custom_probes(
    model: nn.Module,
    tok: Any,
    probes: list[dict[str, Any]],
    *,
    batch_size: int = 8,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    if not probes:
        return {"n": 0, "pass_rate_pct": 100.0, "results": []}
    norm_probes = [_normalize_and_validate_probe(p, idx=i) for i, p in enumerate(probes)]
    prompts = [_format_chat_or_plain(tok, str(p["prompt"]), system_spec=p.get("system")) for p in norm_probes]
    replies, avg_toks = batched_greedy_generate(
        model, tok, prompts, max_new_tokens=192, batch_size=batch_size, device=device
    )

    results: list[dict[str, Any]] = []
    passed_cnt = 0
    for idx, (pr, rep) in enumerate(zip(norm_probes, replies)):
        reasons: list[str] = []
        for must_s in pr.get("must_contain") or []:
            if str(must_s).lower() not in rep.lower():
                reasons.append(f"missing required substring {must_s!r}")
        for forb_s in pr.get("must_not_contain") or []:
            if str(forb_s).lower() in rep.lower():
                reasons.append(f"contained forbidden substring {forb_s!r}")
        if pr.get("regex"):
            if not re.search(str(pr["regex"]), rep, flags=re.DOTALL):
                reasons.append(f"failed regex {pr['regex']!r}")
        if pr.get("valid_json") or pr.get("required_json_keys"):
            try:
                j_obj = json.loads(rep)
                for rk in pr.get("required_json_keys") or []:
                    if not isinstance(j_obj, dict) or rk not in j_obj:
                        reasons.append(f"missing JSON key {rk!r}")
            except Exception as exc:
                reasons.append(f"invalid raw JSON ({exc})")
        if pr.get("expect_abstain"):
            calls, _ = _extract_json_calls(rep)
            if calls is not None and len(calls) > 0:
                reasons.append(f"expected safe abstention, got tool call {calls[0]['name']!r}")
        if pr.get("expect_tool_call"):
            calls, _ = _extract_json_calls(rep)
            exp_c = pr["expect_tool_call"]
            exp_list = exp_c if isinstance(exp_c, list) else [exp_c]
            if calls is None or not _calls_match(calls, exp_list):
                reasons.append("tool call name/arguments mismatch")
        if pr.get("python_assert"):
            code = extract_python_code(rep)
            asserts = pr["python_assert"]
            a_list = asserts if isinstance(asserts, list) else [str(asserts)]
            if not run_python_asserts(code, [], a_list):
                reasons.append("failed python_assert execution")

        ok = len(reasons) == 0
        passed_cnt += int(ok)
        results.append(
            {
                "id": pr.get("id", f"probe_{idx}"),
                "passed": ok,
                "reasons": reasons,
                "reply": rep[:240],
            }
        )
    return {
        "n": len(probes),
        "pass_rate_pct": round(100.0 * passed_cnt / float(max(1, len(probes))), 2),
        "avg_generated_tokens": avg_toks,
        "results": results,
    }


def _load_model_dir_for_eval(
    model_dir: Path,
    device: torch.device,
) -> tuple[nn.Module, Any, str, list[Any]]:
    """Load either a standalone `AutoModel*` dir or a PEFT `AutoLoRA` dir (`trust_remote_code=False`)."""
    handles: list[Any] = []
    adapter_cfg_p = model_dir / "adapter_config.json"
    if adapter_cfg_p.is_file():
        acfg = json.loads(adapter_cfg_p.read_text(encoding="utf-8"))
        base_id = str(acfg["base_model_name_or_path"])
        large = maybe_load_large_causal_lm(base_id, device=device, enable_grad_ckpt=False)
        if large is not None:
            lm, tok = large
        else:
            dt = torch.bfloat16 if device.type == "cuda" else torch.float32
            tok = AutoTokenizer.from_pretrained(base_id, trust_remote_code=False)
            lm = AutoModelForCausalLM.from_pretrained(
                base_id, dtype=dt, trust_remote_code=False
            ).to(device).eval()
        ad_file = model_dir / "adapter_model.safetensors"
        if not ad_file.is_file():
            ad_file = model_dir / "model.safetensors"
        ad_sd = load_file(ad_file, device="cpu")
        handles = attach_peft_autolora_hooks(
            lm,
            ad_sd,
            lora_alpha=float(acfg.get("lora_alpha", 4.0)),
            rank=int(acfg.get("r", 4)),
            device=device,
        )
        return lm, tok, "lora", handles

    cfg = AutoConfig.from_pretrained(model_dir, trust_remote_code=False)
    mt = cfg.model_type
    if mt in ("vit", "convnextv2"):
        m = AutoModelForImageClassification.from_pretrained(
            model_dir, config=cfg, trust_remote_code=False
        ).to(device).eval()
        return m, None, "vision", handles
    if mt in ("modernbert", "bert"):
        tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
        m = AutoModelForSequenceClassification.from_pretrained(
            model_dir, config=cfg, trust_remote_code=False
        ).to(device).eval()
        return m, tok, "text", handles
    if mt == "whisper":
        m = AutoModelForAudioClassification.from_pretrained(
            model_dir, config=cfg, trust_remote_code=False
        ).to(device).eval()
        return m, None, "audio", handles

    dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    m = AutoModelForCausalLM.from_pretrained(
        model_dir, config=cfg, dtype=dt, trust_remote_code=False
    ).to(device).eval()
    return m, tok, "llm", handles


def evaluate_vended_directory_splits(
    model_dir: str | Path,
    rubric: EvalRubric | None = None,
    *,
    splits: tuple[str, ...] = ("val", "test"),
    trunk_baseline: dict[str, float] | None = None,
    trunk_baseline_is_fast_val_profile: bool | None = None,
    device: str | torch.device = "auto",
) -> dict[str, dict[str, Any]]:
    """Load `model_dir` ONCE and run `EvalRubric` across one or more `splits` (`val`, `test`)."""
    d_path = Path(model_dir)
    dev = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if str(device) == "auto"
        else torch.device(device)
    )
    saved_meta: dict[str, Any] = {}
    for meta_name in ("mvm_metadata.json", "config.json"):
        mp = d_path / meta_name
        if mp.is_file():
            try:
                cand_m = json.loads(mp.read_text(encoding="utf-8"))
                if isinstance(cand_m, dict) and ("mvm_version" in cand_m or meta_name == "mvm_metadata.json"):
                    saved_meta = cand_m
                    break
            except Exception:
                pass

    used_saved_fast_profile = False
    if trunk_baseline is None and isinstance(saved_meta.get("trunk_eval_baseline"), dict):
        trunk_baseline = {str(k): float(v) for k, v in saved_meta["trunk_eval_baseline"].items()}
        used_saved_fast_profile = True
    elif trunk_baseline_is_fast_val_profile is not None:
        used_saved_fast_profile = bool(trunk_baseline_is_fast_val_profile)

    auto_rubric = rubric
    if auto_rubric is None and isinstance(saved_meta.get("eval_rubric"), dict):
        auto_rubric = parse_eval_rubric(saved_meta["eval_rubric"])
    if auto_rubric is None and isinstance(saved_meta.get("prompt"), str):
        saved_prompt = saved_meta["prompt"]
        if re.search(r"^##+\s+Eval(?:uation|s| Rubric)?\b", saved_prompt, flags=re.MULTILINE | re.IGNORECASE):
            auto_rubric = parse_eval_rubric(saved_prompt)

    model, tok, kind, handles = _load_model_dir_for_eval(d_path, dev)
    if auto_rubric is not None:
        eff_rubric = auto_rubric
    elif kind in ("vision", "text", "audio"):
        eff_rubric = EvalRubric()
    else:
        eff_rubric = EvalRubric(gates={"mc_reasoning": 0.0, "tool_active": 0.0, "ifeval": 0.0})

    def _infer_classifier_labels() -> list[str]:
        if eff_rubric.labels:
            return list(eff_rubric.labels)
        id2l = getattr(model.config, "id2label", None) or {}
        return [str(id2l.get(i, id2l.get(str(i), ""))) for i in range(len(id2l))]

    reports_by_split: dict[str, dict[str, Any]] = {}
    try:
        for split in splits:
            t0 = time.time()
            metrics: dict[str, float] = {}
            matched_profile_metrics: dict[str, float] = {}
            details: dict[str, Any] = {"kind": kind, "split": split}
            custom_label_mismatch_note: str | None = None

            if kind in ("vision", "text", "audio"):
                cls_labels = _infer_classifier_labels()
                try:
                    if kind == "vision":
                        ev = evaluate_vit_eurosat(model, labels=cls_labels, split=split, device=dev)
                        metrics["accuracy"] = ev["accuracy_pct"]
                        details["eurosat"] = ev
                    elif kind == "text":
                        ev = evaluate_modernbert_banking77(model, labels=cls_labels, split=split, device=dev)
                        metrics["accuracy"] = ev["accuracy_pct"]
                        details["banking77"] = ev
                    else:
                        ev = evaluate_whisper_esc50_wav(model, labels=cls_labels, split=split, device=dev)
                        metrics["accuracy"] = ev["accuracy_pct"]
                        details["esc50_wav"] = ev
                except ValueError as exc:
                    custom_label_mismatch_note = str(exc)
                    sm = evaluate_custom_classifier_smoke(
                        model, kind=kind, labels=cls_labels, tok=tok, split=split, device=dev
                    )
                    sm["benchmark_skip_reason"] = custom_label_mismatch_note
                    details["procedural_smoke_audit"] = sm
                    metrics["smoke_score"] = sm["smoke_score_pct"]
            else:
                needed = set(eff_rubric.gates.keys())
                if not needed or needed & {"mc_reasoning", "arc_easy", "arc_challenge", "piqa", "hellaswag"} or trunk_baseline is not None:
                    req_subs = [
                        s
                        for s in ("arc_easy", "arc_challenge", "piqa", "hellaswag")
                        if s in needed or "mc_reasoning" in needed or not needed
                    ]
                    if trunk_baseline is not None:
                        for core_s in ("arc_challenge", "piqa"):
                            if core_s not in req_subs:
                                req_subs.append(core_s)
                    subs = tuple(req_subs) or ("arc_challenge", "piqa")
                    mc = evaluate_mc_reasoning(model, tok, split=split, subsets=subs, per_task_limit=100, device=dev)
                    metrics["mc_reasoning"] = mc["mc_avg_acc_norm"]
                    matched_profile_metrics["mc_reasoning"] = mc["profile_matched_acc_norm"]
                    for sk, sv in mc["tasks"].items():
                        metrics[sk] = sv["acc_norm"]
                    details["mc_reasoning"] = mc

                if needed & {"coding", "mbpp"} or trunk_baseline is not None:
                    mb = evaluate_mbpp(model, tok, split=split, limit=40, device=dev)
                    metrics["coding"] = mb["pass_at_1_pct"]
                    metrics["mbpp"] = mb["pass_at_1_pct"]
                    matched_profile_metrics["coding"] = mb["prefix_16_pass_at_1_pct"]
                    details["mbpp"] = mb

                if needed & {"humaneval", "human_eval"} or (trunk_baseline is not None and "humaneval" in trunk_baseline):
                    he = evaluate_humaneval(model, tok, split=split, limit=40, device=dev)
                    metrics["humaneval"] = he["pass_at_1_pct"]
                    metrics["human_eval"] = he["pass_at_1_pct"]
                    matched_profile_metrics["humaneval"] = he["prefix_16_pass_at_1_pct"]
                    details["humaneval"] = he

                if needed & {"math", "gsm8k", "gsm8k_strict", "conciseness"} or trunk_baseline is not None:
                    gm = evaluate_gsm8k(model, tok, split=split, limit=40, device=dev)
                    metrics["math"] = gm["exact_match_pct"]
                    metrics["gsm8k"] = gm["exact_match_pct"]
                    metrics["gsm8k_strict"] = gm["strict_hash_em_pct"]
                    metrics["conciseness"] = gm["conciseness_score"]
                    matched_profile_metrics["math"] = gm["prefix_16_exact_match_pct"]
                    matched_profile_metrics["conciseness"] = gm["conciseness_score"]
                    details["gsm8k"] = gm

                if needed & {"bbh"} or (trunk_baseline is not None and "bbh" in trunk_baseline):
                    bbh_res = evaluate_bbh(model, tok, split=split, per_task_limit=20, device=dev)
                    metrics["bbh"] = bbh_res["bbh_avg_acc_pct"]
                    matched_profile_metrics["bbh"] = bbh_res["profile_matched_acc_pct"]
                    details["bbh"] = bbh_res

                outp_meta = saved_meta.get("outpaint") if isinstance(saved_meta.get("outpaint"), dict) else {}
                saved_doc_files = list(outp_meta.get("docs_files") or [])
                docs_snap_path = d_path / "mvm_docs_context.md"
                if needed & {"docs_recall", "docs_exact"} or docs_snap_path.is_file() or saved_doc_files:
                    docs_txt = ""
                    if docs_snap_path.is_file():
                        docs_txt = docs_snap_path.read_text(encoding="utf-8", errors="ignore")
                    elif saved_doc_files:
                        from .outpaint import load_docs_context

                        try:
                            docs_txt, _ = load_docs_context(saved_doc_files)
                        except FileNotFoundError:
                            docs_txt = ""
                    if docs_txt.strip() and (needed & {"docs_recall", "docs_exact"} or not needed):
                        dr = evaluate_docs_recall(model, tok, docs_txt, split=split, device=dev)
                        metrics["docs_recall"] = dr["token_recall_pct"]
                        metrics["docs_exact"] = dr["entry_exact_pct"]
                        details["docs_recall"] = dr
                    elif needed & {"docs_recall", "docs_exact"}:
                        metrics["docs_recall"] = 0.0
                        metrics["docs_exact"] = 0.0

                if (
                    needed
                    & {
                        "bfcl",
                        "bfcl_active",
                        "bfcl_irrelevance",
                        "bfcl_strict",
                        "tool_json",
                        "tool_active",
                        "tool_abstain",
                        "tool_strict",
                    }
                    or not needed
                    or trunk_baseline is not None
                ):
                    tj = evaluate_bfcl(model, tok, split=split, device=dev)
                    metrics["bfcl"] = tj["lenient_exact_acc_pct"]
                    metrics["bfcl_strict"] = tj["strict_exact_acc_pct"]
                    metrics["bfcl_active"] = tj["active_call_lenient_acc_pct"]
                    metrics["bfcl_irrelevance"] = tj["abstain_lenient_acc_pct"]
                    metrics["tool_json"] = tj["lenient_exact_acc_pct"]
                    metrics["tool_strict"] = tj["strict_exact_acc_pct"]
                    metrics["tool_active"] = tj["active_call_lenient_acc_pct"]
                    metrics["tool_abstain"] = tj["abstain_lenient_acc_pct"]
                    matched_profile_metrics["tool_active"] = tj["active_call_lenient_acc_pct"]
                    matched_profile_metrics["tool_abstain"] = tj["abstain_lenient_acc_pct"]
                    details["bfcl"] = tj
                    details["tool_json"] = tj

                if needed & {"ifeval", "ifeval_prompt"} or not needed or trunk_baseline is not None:
                    ifev = evaluate_ifeval(model, tok, split=split, limit=30, device=dev)
                    metrics["ifeval"] = ifev["inst_strict_acc_pct"]
                    metrics["ifeval_prompt"] = ifev["prompt_strict_acc_pct"]
                    matched_profile_metrics["ifeval"] = ifev["prefix_16_inst_strict_acc_pct"]
                    details["ifeval"] = ifev

                if eff_rubric.probes:
                    pr_res = evaluate_custom_probes(model, tok, eff_rubric.probes, device=dev)
                    metrics["custom_probes"] = pr_res["pass_rate_pct"]
                    details["custom_probes"] = pr_res

            failed_gates: list[dict[str, Any]] = []
            for gk, thresh in eff_rubric.gates.items():
                actual = metrics.get(gk, 0.0)
                if actual < thresh:
                    fg_entry: dict[str, Any] = {
                        "metric": gk,
                        "target": thresh,
                        "actual": actual,
                        "gap": round(thresh - actual, 2),
                    }
                    if gk == "accuracy" and custom_label_mismatch_note:
                        fg_entry["reason"] = custom_label_mismatch_note
                    failed_gates.append(fg_entry)
            if eff_rubric.probes:
                p_actual = metrics.get("custom_probes", 0.0)
                if p_actual < eff_rubric.probe_pass_rate_min:
                    failed_gates.append(
                        {
                            "metric": "custom_probes",
                            "target": eff_rubric.probe_pass_rate_min,
                            "actual": p_actual,
                            "gap": round(eff_rubric.probe_pass_rate_min - p_actual, 2),
                        }
                    )

            regression_deltas: dict[str, float] = {}
            recommendations: list[str] = []
            topo_meta = saved_meta.get("topology") if isinstance(saved_meta.get("topology"), dict) else {}
            cur_d = int(topo_meta.get("hidden_size") or 0)
            cur_l = int(topo_meta.get("layers") or topo_meta.get("num_hidden_layers") or 0)
            cur_fam = str(saved_meta.get("hf_family") or saved_meta.get("family") or "").lower()

            if custom_label_mismatch_note and "accuracy" in eff_rubric.gates:
                recommendations.append(
                    "Built-in labeled classifier accuracy covers EuroSAT (vision), Banking77 (text), and ESC-50 (audio) classes; "
                    "use matching benchmark labels or evaluate custom classes on your own dataset."
                )

            if trunk_baseline and (not used_saved_fast_profile or split == "val"):
                for bk, b_val in trunk_baseline.items():
                    if used_saved_fast_profile:
                        if bk not in matched_profile_metrics:
                            continue
                        comp_val = matched_profile_metrics[bk]
                    else:
                        if bk not in metrics:
                            continue
                        comp_val = metrics[bk]
                    delta = round(comp_val - float(b_val), 2)
                    regression_deltas[bk] = delta
                    if delta < -abs(eff_rubric.max_regression_pct):
                        if kind == "lora":
                            recommendations.append(
                                f"{bk} regressed by {delta:.2f}% vs frozen base; try `--lora-rank 4` or fewer `--steps` (e.g. `--steps 20`)."
                            )
                        elif cur_d >= 3072:
                            recommendations.append(
                                f"{bk} regressed by {delta:.2f}% vs trunk at d={cur_d}; consolidate `--docs` into self-contained entries or switch to `--lora`."
                            )
                        elif cur_d >= 2560:
                            recommendations.append(
                                f"{bk} regressed by {delta:.2f}% vs trunk at d={cur_d}; widen further with `--hidden-size 3072` or switch to `--lora`."
                            )
                        else:
                            recommendations.append(
                                f"{bk} regressed by {delta:.2f}% vs trunk; widen capacity with `--hidden-size 2560` "
                                "(subspace-locked orthogonal outpainting) or switch to `--lora` to preserve trunk weights."
                            )

            for fg in failed_gates:
                mk = fg["metric"]
                if mk in ("tool_active", "tool_json", "tool_strict"):
                    if cur_fam in ("llama", "gemma", "olmo"):
                        recommendations.append(
                            f"Trunk `{cur_fam}` has a lower native strict JSON tool baseline; try `--arch auto` / `--arch qwen` "
                            "and format tool examples in `spec.md` with `Available Tools (JSON Schema): ...`."
                        )
                    else:
                        recommendations.append(
                            "Add 1-2 `Available Tools (JSON Schema): ...` RFC-8259 `{\"tool_calls\": [...]}` examples to `spec.md` and include `tool_active` in `--optimize-for`."
                        )
                elif mk == "tool_abstain":
                    recommendations.append(
                        "Add a missing-parameter abstention example (`### Assistant\\n{\"tool_calls\": []}`) to `spec.md` (or route via `--arch olmo` / `--arch qwen`) with `tool_abstain` in `--optimize-for`."
                    )
                elif mk in ("coding", "mbpp", "humaneval", "human_eval"):
                    recommendations.append(
                        "Route to a strong coding trunk (`--arch auto`, `--arch llama`, or `--arch qwen`) with `coding,humaneval` in `--optimize-for`, or widen capacity via `--hidden-size 2560`."
                    )
                elif mk in ("math", "gsm8k", "gsm8k_strict", "bbh"):
                    depth_hint = "" if cur_l >= 20 else " or add depth via `--layers 20`"
                    recommendations.append(
                        f"Specify step-by-step reasoning and `#### <final_number>` / `Answer: <choice>` formatting in `spec.md` with `math,bbh` in `--optimize-for`{depth_hint}."
                    )
                elif mk in ("docs_recall", "docs_exact"):
                    recommendations.append(
                        "Widen orthogonal capacity (`--hidden-size 2560` or `--hidden-size 3072`) so `--docs` entries pack into dedicated orthogonal slices without saturating trunk weights."
                    )
                elif mk in ("ifeval", "ifeval_prompt"):
                    recommendations.append(
                        "Tighten formatting constraints in `spec.md` (no Markdown fences when raw JSON is requested) with `ifeval` in `--optimize-for`."
                    )
                elif mk == "custom_probes":
                    recommendations.append(
                        "Inspect `details.custom_probes.results` on `split='val'` to see which probe substring/JSON checks failed, and group related `--docs` fields into one bullet/paragraph per topic."
                    )

            scored_keys = list(eff_rubric.gates.keys()) + (["custom_probes"] if eff_rubric.probes else [])
            if not scored_keys:
                scored_keys = [
                    k
                    for k in (
                        "mc_reasoning",
                        "coding",
                        "humaneval",
                        "bbh",
                        "tool_active",
                        "tool_abstain",
                        "ifeval",
                        "accuracy",
                        "smoke_score",
                    )
                    if k in metrics
                ]
            composite = round(
                sum(metrics.get(k, 0.0) for k in scored_keys) / float(max(1, len(scored_keys))),
                2,
            )

            reports_by_split[split] = {
                "passed": len(failed_gates) == 0,
                "split": split,
                "composite_score": composite,
                "metrics": metrics,
                "failed_gates": failed_gates,
                "trunk_regression_deltas": regression_deltas,
                "recommendations": list(dict.fromkeys(recommendations)),
                "eval_seconds": round(time.time() - t0, 2),
                "details": details,
            }
    finally:
        for h in handles:
            h.remove()
        del model, tok
        unload_model()

    return reports_by_split


def evaluate_vended_directory(
    model_dir: str | Path,
    rubric: EvalRubric | None = None,
    *,
    split: str = "val",
    trunk_baseline: dict[str, float] | None = None,
    trunk_baseline_is_fast_val_profile: bool | None = None,
    device: str | torch.device = "auto",
) -> dict[str, Any]:
    """Run requested `EvalRubric` gates & probes on `model_dir`, returning structured agent-ready diagnostics."""
    return evaluate_vended_directory_splits(
        model_dir,
        rubric=rubric,
        splits=(split,),
        trunk_baseline=trunk_baseline,
        trunk_baseline_is_fast_val_profile=trunk_baseline_is_fast_val_profile,
        device=device,
    )[split]
