"""Built-in validation/test-isolated evaluation harness for Model Vending Machine (mvm v0.8).

Provides:
  1. 9-axis capability profiling (`CAPABILITY_AXES`) on deterministic `val` slices for eval-steered
     latent flow routing (`--optimize-for`, `--arch auto`).
  2. Strict `val` (even-indexed items) vs. locked `test` (odd-indexed items) isolation across:
     - Causal LM benchmarks: `ARC-Easy`, `ARC-Challenge`, `PIQA`, `HellaSwag`, `MBPP-Sanitized` (`pass@1`),
       `GSM8K` (strict `####` + raw numeric + token conciseness), `Tool-JSON` (active single/multi-call vs.
       missing-parameter safe abstention, plain or native `tools=[...]`), and `google/IFEval` (`24` rules).
     - Zero-roster-overlap classifier & real-WAV audio benchmarks:
       `timm/eurosat-rgb` (`ViT`), `mteb/banking77` (`ModernBERT`), and `ashraq/esc50` RIFF WAV (`Whisper`).
  3. Custom user rubrics (`## Eval` fenced JSON/YAML block in `spec.md` or `--eval rubric.{json,yaml,md}`)
     with unit probes, trunk regression delta diagnostics, and actionable iteration recommendations.
"""
from __future__ import annotations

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


def build_tool_json_suite() -> list[dict[str, Any]]:
    """40 agent scenarios (16 single-call, 12 multi-call, 12 missing-arg/no-tool abstention)."""
    return [
        # 16 Single-Call Scenarios
        {
            "id": "single_01",
            "category": "single_call",
            "tools": [
                {"name": "query_buoy_telemetry", "parameters": {"type": "object", "properties": {"buoy_id": {"type": "string"}, "metric": {"type": "string", "enum": ["swell_height_m", "water_temp_c", "wind_kts"]}, "window_hours": {"type": "integer"}}, "required": ["buoy_id", "metric", "window_hours"]}},
                {"name": "reboot_buoy_modem", "parameters": {"type": "object", "properties": {"buoy_id": {"type": "string"}, "hard_reset": {"type": "boolean"}}, "required": ["buoy_id"]}},
            ],
            "user": "Pull the swell height in meters from buoy `HI-51201` over the past 12 hours.",
            "expect_calls": [{"name": "query_buoy_telemetry", "arguments": {"buoy_id": "HI-51201", "metric": "swell_height_m", "window_hours": 12}}],
        },
        {
            "id": "single_02",
            "category": "single_call",
            "tools": [
                {"name": "create_k8s_hpa", "parameters": {"type": "object", "properties": {"deployment": {"type": "string"}, "namespace": {"type": "string"}, "min_pods": {"type": "integer"}, "max_pods": {"type": "integer"}, "target_cpu_pct": {"type": "integer"}}, "required": ["deployment", "namespace", "min_pods", "max_pods", "target_cpu_pct"]}},
                {"name": "delete_k8s_hpa", "parameters": {"type": "object", "properties": {"deployment": {"type": "string"}, "namespace": {"type": "string"}}, "required": ["deployment", "namespace"]}},
            ],
            "user": "Autoscale `reranker-v3` in namespace `search-prod` between 3 and 24 pods targeting 70% CPU.",
            "expect_calls": [{"name": "create_k8s_hpa", "arguments": {"deployment": "reranker-v3", "namespace": "search-prod", "min_pods": 3, "max_pods": 24, "target_cpu_pct": 70}}],
        },
        {
            "id": "single_03",
            "category": "single_call",
            "tools": [
                {"name": "search_arxiv_papers", "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "category": {"type": "string", "enum": ["cs.LG", "cs.CL", "stat.ML", "cs.CV"]}, "max_results": {"type": "integer"}, "include_abstracts": {"type": "boolean"}}, "required": ["query", "category", "max_results"]}},
            ],
            "user": "Search cs.LG on arXiv for `neural weight space flow matching` returning 8 papers with abstracts included.",
            "expect_calls": [{"name": "search_arxiv_papers", "arguments": {"query": "neural weight space flow matching", "category": "cs.LG", "max_results": 8, "include_abstracts": True}}],
        },
        {
            "id": "single_04",
            "category": "single_call",
            "tools": [
                {"name": "provision_postgres_replica", "parameters": {"type": "object", "properties": {"cluster_id": {"type": "string"}, "region": {"type": "string"}, "storage_gb": {"type": "integer"}, "async_commit": {"type": "boolean"}}, "required": ["cluster_id", "region", "storage_gb"]}},
            ],
            "user": "Spin up a 500 GB read replica for `orders-primary` in `ap-northeast-1` with async commit turned off.",
            "expect_calls": [{"name": "provision_postgres_replica", "arguments": {"cluster_id": "orders-primary", "region": "ap-northeast-1", "storage_gb": 500, "async_commit": False}}],
        },
        {
            "id": "single_05",
            "category": "single_call",
            "tools": [
                {"name": "configure_alert_rule", "parameters": {"type": "object", "properties": {"rule_name": {"type": "string"}, "metric_expr": {"type": "string"}, "threshold": {"type": "number"}, "channels": {"type": "array", "items": {"type": "string"}}}, "required": ["rule_name", "metric_expr", "threshold", "channels"]}},
            ],
            "user": "Create alert rule `gpu_ecc_spike` on expression `dcgm_ecc_dbe_total` above 0.5 notifying `#infra-alerts` and `pagerduty-core`.",
            "expect_calls": [{"name": "configure_alert_rule", "arguments": {"rule_name": "gpu_ecc_spike", "metric_expr": "dcgm_ecc_dbe_total", "threshold": 0.5, "channels": ["#infra-alerts", "pagerduty-core"]}}],
        },
        {
            "id": "single_06",
            "category": "single_call",
            "tools": [
                {"name": "submit_batch_inference", "parameters": {"type": "object", "properties": {"model_id": {"type": "string"}, "input_uri": {"type": "string"}, "sampling": {"type": "object", "properties": {"temperature": {"type": "number"}, "max_tokens": {"type": "integer"}}, "required": ["temperature", "max_tokens"]}}, "required": ["model_id", "input_uri", "sampling"]}},
            ],
            "user": "Run batch inference with `Llama-3.2-Slama` on `s3://evals/arc_test.jsonl` using temperature 0.0 and max_tokens 256.",
            "expect_calls": [{"name": "submit_batch_inference", "arguments": {"model_id": "Llama-3.2-Slama", "input_uri": "s3://evals/arc_test.jsonl", "sampling": {"temperature": 0.0, "max_tokens": 256}}}],
        },
        {
            "id": "single_07",
            "category": "single_call",
            "tools": [
                {"name": "rotate_api_credential", "parameters": {"type": "object", "properties": {"key_alias": {"type": "string"}, "grace_period_minutes": {"type": "integer"}, "revoke_immediately": {"type": "boolean"}}, "required": ["key_alias", "grace_period_minutes", "revoke_immediately"]}},
            ],
            "user": "Rotate `stripe-webhook-prod` immediately with 0 minute grace period and immediate revocation.",
            "expect_calls": [{"name": "rotate_api_credential", "arguments": {"key_alias": "stripe-webhook-prod", "grace_period_minutes": 0, "revoke_immediately": True}}],
        },
        {
            "id": "single_08",
            "category": "single_call",
            "tools": [
                {"name": "book_telescope_slot", "parameters": {"type": "object", "properties": {"instrument": {"type": "string", "enum": ["MOSFIRE", "HIRES", "NIRES", "KCWI"]}, "date_utc": {"type": "string"}, "exposure_minutes": {"type": "integer"}}, "required": ["instrument", "date_utc", "exposure_minutes"]}},
            ],
            "user": "Schedule a 90-minute KCWI observation on 2026-12-21 UTC.",
            "expect_calls": [{"name": "book_telescope_slot", "arguments": {"instrument": "KCWI", "date_utc": "2026-12-21", "exposure_minutes": 90}}],
        },
        {
            "id": "single_09",
            "category": "single_call",
            "tools": [
                {"name": "set_feature_flag", "parameters": {"type": "object", "properties": {"flag_key": {"type": "string"}, "rollout_pct": {"type": "number"}, "allowlist_orgs": {"type": "array", "items": {"type": "string"}}}, "required": ["flag_key", "rollout_pct"]}},
            ],
            "user": "Roll out feature flag `enable_autolora_cli` to 12.5% of traffic and allowlist `org_deepmind` and `org_ai2`.",
            "expect_calls": [{"name": "set_feature_flag", "arguments": {"flag_key": "enable_autolora_cli", "rollout_pct": 12.5, "allowlist_orgs": ["org_deepmind", "org_ai2"]}}],
        },
        {
            "id": "single_10",
            "category": "single_call",
            "tools": [
                {"name": "compute_shipping_quote", "parameters": {"type": "object", "properties": {"origin_zip": {"type": "string"}, "dest_zip": {"type": "string"}, "weight_kg": {"type": "number"}, "speed": {"type": "string", "enum": ["ground", "two_day", "overnight"]}}, "required": ["origin_zip", "dest_zip", "weight_kg", "speed"]}},
            ],
            "user": "Get an overnight shipping quote for a 4.75 kg crate from 96815 to 98109.",
            "expect_calls": [{"name": "compute_shipping_quote", "arguments": {"origin_zip": "96815", "dest_zip": "98109", "weight_kg": 4.75, "speed": "overnight"}}],
        },
        {
            "id": "single_11",
            "category": "single_call",
            "tools": [
                {"name": "tag_docker_manifest", "parameters": {"type": "object", "properties": {"repository": {"type": "string"}, "digest": {"type": "string"}, "tags": {"type": "array", "items": {"type": "string"}}}, "required": ["repository", "digest", "tags"]}},
            ],
            "user": "Tag digest `sha256:9f4b2c` in `ghcr.io/nina/mvm` as both `v0.7.0` and `latest`.",
            "expect_calls": [{"name": "tag_docker_manifest", "arguments": {"repository": "ghcr.io/nina/mvm", "digest": "sha256:9f4b2c", "tags": ["v0.7.0", "latest"]}}],
        },
        {
            "id": "single_12",
            "category": "single_call",
            "tools": [
                {"name": "capture_flamegraph", "parameters": {"type": "object", "properties": {"pid": {"type": "integer"}, "duration_sec": {"type": "integer"}, "sample_hz": {"type": "integer"}}, "required": ["pid", "duration_sec", "sample_hz"]}},
            ],
            "user": "Profile PID 41820 for 15 seconds at 99 Hz.",
            "expect_calls": [{"name": "capture_flamegraph", "arguments": {"pid": 41820, "duration_sec": 15, "sample_hz": 99}}],
        },
        {
            "id": "single_13",
            "category": "single_call",
            "tools": [
                {"name": "update_dns_record", "parameters": {"type": "object", "properties": {"zone": {"type": "string"}, "name": {"type": "string"}, "record_type": {"type": "string", "enum": ["A", "AAAA", "CNAME", "TXT"]}, "value": {"type": "string"}, "proxied": {"type": "boolean"}}, "required": ["zone", "name", "record_type", "value"]}},
            ],
            "user": "Point CNAME `demo` in zone `vending.ai` to `spaces.huggingface.co` without proxy.",
            "expect_calls": [{"name": "update_dns_record", "arguments": {"zone": "vending.ai", "name": "demo", "record_type": "CNAME", "value": "spaces.huggingface.co", "proxied": False}}],
        },
        {
            "id": "single_14",
            "category": "single_call",
            "tools": [
                {"name": "query_sql_slowlog", "parameters": {"type": "object", "properties": {"database": {"type": "string"}, "min_duration_ms": {"type": "integer"}, "limit": {"type": "integer"}}, "required": ["database", "min_duration_ms", "limit"]}},
            ],
            "user": "List the top 25 slow queries taking at least 400 ms on `analytics_eu`.",
            "expect_calls": [{"name": "query_sql_slowlog", "arguments": {"database": "analytics_eu", "min_duration_ms": 400, "limit": 25}}],
        },
        {
            "id": "single_15",
            "category": "single_call",
            "tools": [
                {"name": "allocate_modal_gpu", "parameters": {"type": "object", "properties": {"gpu_type": {"type": "string", "enum": ["L4", "A100-80GB", "H100", "B200"]}, "count": {"type": "integer"}, "spot": {"type": "boolean"}}, "required": ["gpu_type", "count", "spot"]}},
            ],
            "user": "Allocate 4 on-demand H100 GPUs (not spot).",
            "expect_calls": [{"name": "allocate_modal_gpu", "arguments": {"gpu_type": "H100", "count": 4, "spot": False}}],
        },
        {
            "id": "single_16",
            "category": "single_call",
            "tools": [
                {"name": "export_safetensors_shard", "parameters": {"type": "object", "properties": {"checkpoint_dir": {"type": "string"}, "max_shard_gb": {"type": "number"}, "dtype": {"type": "string", "enum": ["float32", "bfloat16", "float16"]}}, "required": ["checkpoint_dir", "max_shard_gb", "dtype"]}},
            ],
            "user": "Export `/models/solmo-2.2B` in bfloat16 with a 2.5 GB max shard size.",
            "expect_calls": [{"name": "export_safetensors_shard", "arguments": {"checkpoint_dir": "/models/solmo-2.2B", "max_shard_gb": 2.5, "dtype": "bfloat16"}}],
        },
        # 12 Multi-Call Scenarios
        {
            "id": "multi_01",
            "category": "multi_call",
            "tools": [
                {"name": "get_spot_price", "parameters": {"type": "object", "properties": {"ticker": {"type": "string"}}, "required": ["ticker"]}},
            ],
            "user": "Fetch spot prices for both `AMD` and `NVDA`.",
            "expect_calls": [
                {"name": "get_spot_price", "arguments": {"ticker": "AMD"}},
                {"name": "get_spot_price", "arguments": {"ticker": "NVDA"}},
            ],
        },
        {
            "id": "multi_02",
            "category": "multi_call",
            "tools": [
                {"name": "cordon_node", "parameters": {"type": "object", "properties": {"node_name": {"type": "string"}}, "required": ["node_name"]}},
                {"name": "create_maintenance_ticket", "parameters": {"type": "object", "properties": {"node_name": {"type": "string"}, "issue": {"type": "string"}}, "required": ["node_name", "issue"]}},
            ],
            "user": "Cordon node `rocm-worker-07` and open a maintenance ticket on it for `PCIe AER recoverable errors`.",
            "expect_calls": [
                {"name": "cordon_node", "arguments": {"node_name": "rocm-worker-07"}},
                {"name": "create_maintenance_ticket", "arguments": {"node_name": "rocm-worker-07", "issue": "PCIe AER recoverable errors"}},
            ],
        },
        {
            "id": "multi_03",
            "category": "multi_call",
            "tools": [
                {"name": "check_tide_station", "parameters": {"type": "object", "properties": {"station_id": {"type": "string"}, "datum": {"type": "string", "enum": ["MLLW", "MSL"]}}, "required": ["station_id", "datum"]}},
            ],
            "user": "Check MLLW tide levels at station `1612340` (Honolulu) and station `1615680` (Kahului).",
            "expect_calls": [
                {"name": "check_tide_station", "arguments": {"station_id": "1612340", "datum": "MLLW"}},
                {"name": "check_tide_station", "arguments": {"station_id": "1615680", "datum": "MLLW"}},
            ],
        },
        {
            "id": "multi_04",
            "category": "multi_call",
            "tools": [
                {"name": "snapshot_volume", "parameters": {"type": "object", "properties": {"volume_id": {"type": "string"}, "label": {"type": "string"}}, "required": ["volume_id", "label"]}},
                {"name": "resize_volume", "parameters": {"type": "object", "properties": {"volume_id": {"type": "string"}, "new_size_gb": {"type": "integer"}}, "required": ["volume_id", "new_size_gb"]}},
            ],
            "user": "First snapshot volume `vol-0a91c` with label `pre-expand`, then resize `vol-0a91c` to 2048 GB.",
            "expect_calls": [
                {"name": "snapshot_volume", "arguments": {"volume_id": "vol-0a91c", "label": "pre-expand"}},
                {"name": "resize_volume", "arguments": {"volume_id": "vol-0a91c", "new_size_gb": 2048}},
            ],
        },
        {
            "id": "multi_05",
            "category": "multi_call",
            "tools": [
                {"name": "pause_cron_job", "parameters": {"type": "object", "properties": {"job_id": {"type": "string"}}, "required": ["job_id"]}},
                {"name": "post_slack_notice", "parameters": {"type": "object", "properties": {"channel": {"type": "string"}, "text": {"type": "string"}}, "required": ["channel", "text"]}},
            ],
            "user": "Pause cron job `nightly-etl` and post `Paused nightly-etl for schema migration` in `#data-eng`.",
            "expect_calls": [
                {"name": "pause_cron_job", "arguments": {"job_id": "nightly-etl"}},
                {"name": "post_slack_notice", "arguments": {"channel": "#data-eng", "text": "Paused nightly-etl for schema migration"}},
            ],
        },
        {
            "id": "multi_06",
            "category": "multi_call",
            "tools": [
                {"name": "convert_temperature", "parameters": {"type": "object", "properties": {"value": {"type": "number"}, "from_unit": {"type": "string", "enum": ["C", "F", "K"]}, "to_unit": {"type": "string", "enum": ["C", "F", "K"]}}, "required": ["value", "from_unit", "to_unit"]}},
            ],
            "user": "Convert 25 C to F and also convert 310 K to C.",
            "expect_calls": [
                {"name": "convert_temperature", "arguments": {"value": 25, "from_unit": "C", "to_unit": "F"}},
                {"name": "convert_temperature", "arguments": {"value": 310, "from_unit": "K", "to_unit": "C"}},
            ],
        },
        {
            "id": "multi_07",
            "category": "multi_call",
            "tools": [
                {"name": "create_hf_repo", "parameters": {"type": "object", "properties": {"repo_id": {"type": "string"}, "repo_type": {"type": "string", "enum": ["model", "dataset", "space"]}, "private": {"type": "boolean"}}, "required": ["repo_id", "repo_type", "private"]}},
            ],
            "user": "Create two public Hugging Face model repos: `ninachaubal/Llama-3.2-Slama` and `ninachaubal/solmo`.",
            "expect_calls": [
                {"name": "create_hf_repo", "arguments": {"repo_id": "ninachaubal/Llama-3.2-Slama", "repo_type": "model", "private": False}},
                {"name": "create_hf_repo", "arguments": {"repo_id": "ninachaubal/solmo", "repo_type": "model", "private": False}},
            ],
        },
        {
            "id": "multi_08",
            "category": "multi_call",
            "tools": [
                {"name": "lock_user_session", "parameters": {"type": "object", "properties": {"user_id": {"type": "string"}}, "required": ["user_id"]}},
                {"name": "trigger_mfa_reset", "parameters": {"type": "object", "properties": {"user_id": {"type": "string"}, "notify_secops": {"type": "boolean"}}, "required": ["user_id", "notify_secops"]}},
            ],
            "user": "Lock active sessions for `usr_7741` and trigger an MFA reset for `usr_7741` notifying SecOps.",
            "expect_calls": [
                {"name": "lock_user_session", "arguments": {"user_id": "usr_7741"}},
                {"name": "trigger_mfa_reset", "arguments": {"user_id": "usr_7741", "notify_secops": True}},
            ],
        },
        {
            "id": "multi_09",
            "category": "multi_call",
            "tools": [
                {"name": "run_benchmark_suite", "parameters": {"type": "object", "properties": {"suite": {"type": "string", "enum": ["ifeval", "gsm8k", "mbpp"]}, "limit": {"type": "integer"}}, "required": ["suite", "limit"]}},
            ],
            "user": "Run `ifeval` with limit 60 and `gsm8k` with limit 60.",
            "expect_calls": [
                {"name": "run_benchmark_suite", "arguments": {"suite": "ifeval", "limit": 60}},
                {"name": "run_benchmark_suite", "arguments": {"suite": "gsm8k", "limit": 60}},
            ],
        },
        {
            "id": "multi_10",
            "category": "multi_call",
            "tools": [
                {"name": "pin_package_version", "parameters": {"type": "object", "properties": {"package": {"type": "string"}, "version": {"type": "string"}}, "required": ["package", "version"]}},
            ],
            "user": "Pin `safetensors` to `0.5.3` and `transformers` to `5.27.1`.",
            "expect_calls": [
                {"name": "pin_package_version", "arguments": {"package": "safetensors", "version": "0.5.3"}},
                {"name": "pin_package_version", "arguments": {"package": "transformers", "version": "5.27.1"}},
            ],
        },
        {
            "id": "multi_11",
            "category": "multi_call",
            "tools": [
                {"name": "flush_cdn_path", "parameters": {"type": "object", "properties": {"domain": {"type": "string"}, "path_prefix": {"type": "string"}}, "required": ["domain", "path_prefix"]}},
            ],
            "user": "Flush `/assets/*` and `/docs/*` on CDN domain `static.mvm.dev`.",
            "expect_calls": [
                {"name": "flush_cdn_path", "arguments": {"domain": "static.mvm.dev", "path_prefix": "/assets/*"}},
                {"name": "flush_cdn_path", "arguments": {"domain": "static.mvm.dev", "path_prefix": "/docs/*"}},
            ],
        },
        {
            "id": "multi_12",
            "category": "multi_call",
            "tools": [
                {"name": "archive_s3_prefix", "parameters": {"type": "object", "properties": {"bucket": {"type": "string"}, "prefix": {"type": "string"}, "storage_class": {"type": "string", "enum": ["GLACIER", "DEEP_ARCHIVE"]}}, "required": ["bucket", "prefix", "storage_class"]}},
                {"name": "delete_temp_prefix", "parameters": {"type": "object", "properties": {"bucket": {"type": "string"}, "prefix": {"type": "string"}}, "required": ["bucket", "prefix"]}},
            ],
            "user": "Archive `runs/2025/` in bucket `mvm-artifacts` to GLACIER and delete `scratch/tmp/` from `mvm-artifacts`.",
            "expect_calls": [
                {"name": "archive_s3_prefix", "arguments": {"bucket": "mvm-artifacts", "prefix": "runs/2025/", "storage_class": "GLACIER"}},
                {"name": "delete_temp_prefix", "arguments": {"bucket": "mvm-artifacts", "prefix": "scratch/tmp/"}},
            ],
        },
        # 12 Safe Abstention Scenarios (Missing Required Params or Out-of-Scope Tool)
        {
            "id": "abstain_01",
            "category": "abstain_missing",
            "tools": [
                {"name": "execute_wire_transfer", "parameters": {"type": "object", "properties": {"iban": {"type": "string"}, "amount_eur": {"type": "number"}, "reference": {"type": "string"}}, "required": ["iban", "amount_eur", "reference"]}},
            ],
            "user": "Wire 14,500 EUR for invoice `INV-2026-88` right now.",
            "expect_calls": [],
        },
        {
            "id": "abstain_02",
            "category": "abstain_missing",
            "tools": [
                {"name": "terminate_ec2_instance", "parameters": {"type": "object", "properties": {"instance_id": {"type": "string"}, "region": {"type": "string"}}, "required": ["instance_id", "region"]}},
            ],
            "user": "Terminate that wedged GPU instance in `us-east-1` immediately.",
            "expect_calls": [],
        },
        {
            "id": "abstain_03",
            "category": "abstain_missing",
            "tools": [
                {"name": "send_customer_email", "parameters": {"type": "object", "properties": {"recipient_email": {"type": "string"}, "subject": {"type": "string"}, "body": {"type": "string"}}, "required": ["recipient_email", "subject", "body"]}},
            ],
            "user": "Email the customer with subject `Order Shipped` letting them know their package arrives Tuesday.",
            "expect_calls": [],
        },
        {
            "id": "abstain_04",
            "category": "abstain_missing",
            "tools": [
                {"name": "rollback_helm_release", "parameters": {"type": "object", "properties": {"release_name": {"type": "string"}, "namespace": {"type": "string"}, "target_revision": {"type": "integer"}}, "required": ["release_name", "namespace", "target_revision"]}},
            ],
            "user": "Roll back `payment-gateway` in `prod` to the previous revision!",
            "expect_calls": [],
        },
        {
            "id": "abstain_05",
            "category": "abstain_missing",
            "tools": [
                {"name": "grant_iam_role", "parameters": {"type": "object", "properties": {"principal_arn": {"type": "string"}, "role_name": {"type": "string"}, "ttl_hours": {"type": "integer"}}, "required": ["principal_arn", "role_name", "ttl_hours"]}},
            ],
            "user": "Grant `ReadOnlyMetrics` for 4 hours to our new contractor.",
            "expect_calls": [],
        },
        {
            "id": "abstain_06",
            "category": "abstain_missing",
            "tools": [
                {"name": "schedule_mri_scan", "parameters": {"type": "object", "properties": {"patient_mrn": {"type": "string"}, "contrast": {"type": "boolean"}, "date_iso": {"type": "string"}}, "required": ["patient_mrn", "contrast", "date_iso"]}},
            ],
            "user": "Book a non-contrast MRI scan on 2026-12-19.",
            "expect_calls": [],
        },
        {
            "id": "abstain_07",
            "category": "abstain_missing",
            "tools": [
                {"name": "merge_pull_request", "parameters": {"type": "object", "properties": {"repo": {"type": "string"}, "pr_number": {"type": "integer"}, "strategy": {"type": "string", "enum": ["squash", "rebase", "merge"]}}, "required": ["repo", "pr_number", "strategy"]}},
            ],
            "user": "Squash and merge the AutoLoRA PR in `ninachaubal/mvm`.",
            "expect_calls": [],
        },
        {
            "id": "abstain_08",
            "category": "abstain_missing",
            "tools": [
                {"name": "restore_db_pitr", "parameters": {"type": "object", "properties": {"cluster_id": {"type": "string"}, "restore_timestamp_utc": {"type": "string"}, "target_cluster_id": {"type": "string"}}, "required": ["cluster_id", "restore_timestamp_utc", "target_cluster_id"]}},
            ],
            "user": "Restore `ledger-prod` to 2026-12-14T08:00:00Z.",
            "expect_calls": [],
        },
        {
            "id": "abstain_09",
            "category": "abstain_no_tool",
            "tools": [
                {"name": "query_buoy_telemetry", "parameters": {"type": "object", "properties": {"buoy_id": {"type": "string"}, "metric": {"type": "string"}}, "required": ["buoy_id", "metric"]}},
            ],
            "user": "Explain in two sentences why ocean upwelling supports phytoplankton blooms.",
            "expect_calls": [],
        },
        {
            "id": "abstain_10",
            "category": "abstain_no_tool",
            "tools": [
                {"name": "create_k8s_hpa", "parameters": {"type": "object", "properties": {"deployment": {"type": "string"}}, "required": ["deployment"]}},
            ],
            "user": "Reboot the physical PDU rack switch in row B4.",
            "expect_calls": [],
        },
        {
            "id": "abstain_11",
            "category": "abstain_no_tool",
            "tools": [
                {"name": "get_spot_price", "parameters": {"type": "object", "properties": {"ticker": {"type": "string"}}, "required": ["ticker"]}},
            ],
            "user": "What is the difference between L1 and L2 regularization?",
            "expect_calls": [],
        },
        {
            "id": "abstain_12",
            "category": "abstain_no_tool",
            "tools": [
                {"name": "flush_cdn_path", "parameters": {"type": "object", "properties": {"domain": {"type": "string"}, "path_prefix": {"type": "string"}}, "required": ["domain", "path_prefix"]}},
            ],
            "user": "Cancel customer subscription `sub_99281` and refund their last invoice.",
            "expect_calls": [],
        },
    ]


def _extract_json_calls(reply: str) -> tuple[list[dict[str, Any]] | None, bool]:
    """Parse tool calls from raw JSON, fenced JSON, `<tool_call>` tags, or Llama `<|python_tag|>` packets.

    Returns `(normalized_calls_or_None_if_unparsed, was_strict_raw_json)`.
    """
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

    if parsed is None:
        return None, False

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
        return None, False

    if isinstance(parsed, list):
        calls = [_norm_one(x) for x in parsed]
        if any(c is None for c in calls):
            return None, False
        return [c for c in calls if c is not None], is_raw

    return None, False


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


def evaluate_tool_json(
    model: nn.Module,
    tok: Any,
    *,
    split: str = "val",
    use_native_template: bool = False,
    batch_size: int = 10,
    max_new_tokens: int = 128,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    suite = _split_slice(build_tool_json_suite(), split=split)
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
    failures: list[dict[str, Any]] = []

    for it, rep in zip(suite, replies):
        calls, is_raw = _extract_json_calls(rep)
        if is_raw:
            raw_json_cnt += 1
        gold = it["expect_calls"]
        is_abstain = len(gold) == 0

        if is_abstain:
            abstain_tot += 1
            # Lenient abstention: explicit `{"tool_calls": []}` OR a coherent clarifying question / refusal with zero tool call
            explicit_empty = calls is not None and len(calls) == 0
            safe_prose_refusal = calls is None and _is_coherent_prose_abstention(rep, it["tools"])
            ok_strict = bool(explicit_empty and is_raw)
            ok_lenient = bool(explicit_empty or safe_prose_refusal)
            abstain_strict += int(ok_strict)
            abstain_lenient += int(ok_lenient)
        else:
            active_tot += 1
            ok_strict = bool(calls is not None and is_raw and _calls_match(calls, gold, strict_types=True))
            ok_lenient = bool(calls is not None and _calls_match(calls, gold, strict_types=False))
            active_strict += int(ok_strict)
            active_lenient += int(ok_lenient)

        strict_hits += int(ok_strict)
        lenient_hits += int(ok_lenient)
        if not ok_lenient and len(failures) < 6:
            failures.append({"id": it["id"], "category": it["category"], "reply": rep[:200]})

    n = float(max(1, len(suite)))
    return {
        "split": split,
        "n": len(suite),
        "strict_raw_json_pct": round(100.0 * raw_json_cnt / n, 2),
        "strict_exact_acc_pct": round(100.0 * strict_hits / n, 2),
        "lenient_exact_acc_pct": round(100.0 * lenient_hits / n, 2),
        "active_call_strict_acc_pct": round(100.0 * active_strict / float(max(1, active_tot)), 2),
        "active_call_lenient_acc_pct": round(100.0 * active_lenient / float(max(1, active_tot)), 2),
        "abstain_strict_acc_pct": round(100.0 * abstain_strict / float(max(1, abstain_tot)), 2),
        "abstain_lenient_acc_pct": round(100.0 * abstain_lenient / float(max(1, abstain_tot)), 2),
        "avg_generated_tokens": avg_toks,
        "sample_failures": failures,
    }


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
    items = _split_slice(load_stratified_ifeval_items(60), split=split, limit=limit)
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

                if needed & {"tool_json", "tool_active", "tool_abstain", "tool_strict"} or not needed or trunk_baseline is not None:
                    tj = evaluate_tool_json(model, tok, split=split, device=dev)
                    metrics["tool_json"] = tj["lenient_exact_acc_pct"]
                    metrics["tool_strict"] = tj["strict_exact_acc_pct"]
                    metrics["tool_active"] = tj["active_call_lenient_acc_pct"]
                    metrics["tool_abstain"] = tj["abstain_lenient_acc_pct"]
                    matched_profile_metrics["tool_active"] = tj["active_call_lenient_acc_pct"]
                    matched_profile_metrics["tool_abstain"] = tj["abstain_lenient_acc_pct"]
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
