#!/usr/bin/env python3
"""Standard-only public benchmark evaluation suite for `mvm v0.8.0` release checkpoints.

Zero home-made evaluations: every single column comes from an established public benchmark:
  1. MC Avg (n=5,010): ARC-Easy (n=1,000), ARC-Challenge (n=1,172), PIQA (n=1,838), HellaSwag (n=1,000)
  2. BBH (n=200): `lukaemon/bbh` locked-test (`split='test'`, 10 tasks x 20 items)
  3. GSM8K (n=200): `openai/gsm8k` 4-shot CoT exact match
  4. MBPP (n=150): `google-research-datasets/mbpp` (`sanitized`) 3-shot Python execution `pass@1`
  5. HumanEval (n=164): `openai/openai_humaneval` full 164-problem execution `pass@1`
  6. BFCL v3 (n=200): `gorilla-llm/Berkeley-Function-Calling-Leaderboard` locked-test AST (`simple`, `multiple`, `parallel`, `irrelevance`)
  7. IFEval (n=225): `google/IFEval` locked-test (`24` deterministic rule families, instruction-level & prompt-level strict accuracy)
"""
from __future__ import annotations

import argparse
import gc
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

from mvm.eval_harness import evaluate_bbh, evaluate_bfcl, evaluate_humaneval, evaluate_ifeval
from mvm.large_loaders import unload_model

GEMMA_DIR = Path("/home/nina/workspace/embiggened-gemma")
GEMMA_MODELS_DIR = GEMMA_DIR / "models"
GEMMA_RESULTS_PATH = GEMMA_DIR / "eval_results.json"

SLAMA_SOLMO_DIR = Path("/home/nina/workspace/slama-solmo")
SLAMA_SOLMO_MODELS_DIR = SLAMA_SOLMO_DIR / "models_v08"
SLAMA_SOLMO_RESULTS_PATH = SLAMA_SOLMO_DIR / "eval_results_v08.json"

HARNESS_SPEC: dict[str, Any] = {
    "dtype": "bfloat16",
    "trust_remote_code": False,
    "arc_easy_n": 1000,
    "arc_challenge_n": 1172,
    "piqa_n": 1838,
    "hellaswag_n": 1000,
    "bbh_locked_test_n": 200,
    "gsm8k_4shot_n": 200,
    "mbpp_sanitized_3shot_n": 150,
    "humaneval_full_n": 164,
    "bfcl_v3_locked_test_n": 200,
    "ifeval_locked_test_n": 225,
}

GEMMA_ROSTER: list[dict[str, Any]] = [
    {
        "key": "gemma-trunk",
        "lineage": "gemma",
        "label": "Stock 1.00B (26L d=1152)",
        "path": "unsloth/gemma-3-1b-it",
        "reuse_base_metrics": True,
    },
    {
        "key": "v08-gemma-1B",
        "lineage": "gemma",
        "label": "1.00B Synth (26L d=1152)",
        "path": str(GEMMA_MODELS_DIR / "embiggened-gemma-1B"),
        "reuse_base_metrics": True,
    },
    {
        "key": "v08-gemma-2B",
        "lineage": "gemma",
        "label": "1.89B Joint (32L d=1536)",
        "path": str(GEMMA_MODELS_DIR / "embiggened-gemma-2B"),
        "reuse_base_metrics": True,
    },
    {
        "key": "v08-gemma-3B",
        "lineage": "gemma",
        "label": "3.02B Joint (38L d=1856)",
        "path": str(GEMMA_MODELS_DIR / "embiggened-gemma-3B"),
        "reuse_base_metrics": True,
    },
    {
        "key": "v08-gemma-4B",
        "lineage": "gemma",
        "label": "3.80B Joint (38L d=2048)",
        "path": str(GEMMA_MODELS_DIR / "embiggened-gemma-4B"),
        "reuse_base_metrics": True,
    },
]

SLAMA_SOLMO_ROSTER: list[dict[str, Any]] = [
    {
        "key": "llama-trunk",
        "lineage": "llama",
        "label": "Stock Llama-3.2-1B-Instruct (16L d=2048)",
        "path": "unsloth/Llama-3.2-1B-Instruct",
        "reuse_base_metrics": True,
    },
    {
        "key": "v08-slama-1B",
        "lineage": "llama",
        "label": "1.24B Synth (16L d=2048)",
        "path": str(SLAMA_SOLMO_MODELS_DIR / "slama-1B"),
        "reuse_base_metrics": False,
    },
    {
        "key": "v08-slama-32L",
        "lineage": "llama",
        "label": "2.21B @ 2x Depth (32L d=2048)",
        "path": str(SLAMA_SOLMO_MODELS_DIR / "slama-32L"),
        "reuse_base_metrics": False,
    },
    {
        "key": "v08-slama-2B",
        "lineage": "llama",
        "label": "1.85B Outpaint (16L d=2560)",
        "path": str(SLAMA_SOLMO_MODELS_DIR / "slama-2B"),
        "reuse_base_metrics": False,
    },
    {
        "key": "v08-slama-4B",
        "lineage": "llama",
        "label": "3.91B Outpaint (16L d=3840)",
        "path": str(SLAMA_SOLMO_MODELS_DIR / "slama-4B"),
        "reuse_base_metrics": False,
    },
    {
        "key": "olmo-trunk",
        "lineage": "olmo",
        "label": "Stock OLMo-2-0425-1B Base (16L d=2048)",
        "path": "allenai/OLMo-2-0425-1B",
        "reuse_base_metrics": True,
    },
    {
        "key": "olmo-instruct",
        "lineage": "olmo",
        "label": "Stock OLMo-2-0425-1B-Instruct (16L d=2048)",
        "path": "allenai/OLMo-2-0425-1B-Instruct",
        "reuse_base_metrics": True,
    },
    {
        "key": "v08-solmo-1B",
        "lineage": "olmo",
        "label": "1.48B Synth (16L d=2048)",
        "path": str(SLAMA_SOLMO_MODELS_DIR / "solmo-1B"),
        "reuse_base_metrics": False,
    },
    {
        "key": "v08-solmo-32L",
        "lineage": "olmo",
        "label": "2.56B @ 2x Depth (32L d=2048)",
        "path": str(SLAMA_SOLMO_MODELS_DIR / "solmo-32L"),
        "reuse_base_metrics": False,
    },
    {
        "key": "v08-solmo-2B",
        "lineage": "olmo",
        "label": "2.19B Outpaint (16L d=2560)",
        "path": str(SLAMA_SOLMO_MODELS_DIR / "solmo-2B"),
        "reuse_base_metrics": False,
    },
    {
        "key": "v08-solmo-4B",
        "lineage": "olmo",
        "label": "4.01B Outpaint (16L d=3584)",
        "path": str(SLAMA_SOLMO_MODELS_DIR / "solmo-4B"),
        "reuse_base_metrics": False,
    },
]


def load_parquet_rows(repo: str, filename: str, revision: str = "main", limit: int | None = None) -> list[dict[str, Any]]:
    try:
        p = hf_hub_download(repo, filename, repo_type="dataset", revision=revision, local_files_only=True)
    except Exception:
        p = hf_hub_download(repo, filename, repo_type="dataset", revision=revision, local_files_only=False)
    t = pq.read_table(p)
    n = len(t) if limit is None else min(len(t), limit)
    cols = {c: t.column(c).to_pylist()[:n] for c in t.column_names}
    return [{c: cols[c][i] for c in t.column_names} for i in range(n)]


_MC_CACHE: dict[str, list[dict[str, Any]]] | None = None


def build_mc_datasets() -> dict[str, list[dict[str, Any]]]:
    global _MC_CACHE
    if _MC_CACHE is not None:
        return _MC_CACHE
    out: dict[str, list[dict[str, Any]]] = {}
    for split_key, fn, lim in [
        ("arc_easy", "ARC-Easy/test-00000-of-00001.parquet", 1000),
        ("arc_challenge", "ARC-Challenge/test-00000-of-00001.parquet", None),
    ]:
        rows = load_parquet_rows("allenai/ai2_arc", fn, "main", limit=lim)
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

    piqa_rows = load_parquet_rows("baber/piqa", "piqa_validation.parquet", "main", limit=None)
    out["piqa"] = [
        {
            "prefix": f"Question: {r['goal'].strip()}\nAnswer:",
            "choices": [str(r["sol1"]).strip(), str(r["sol2"]).strip()],
            "gold": int(r["label"]),
        }
        for r in piqa_rows
        if int(r["label"]) in (0, 1)
    ]

    hs_rows = load_parquet_rows("Rowan/hellaswag", "default/validation/0000.parquet", "refs/convert/parquet", limit=1000)
    hs_items = []
    for r in hs_rows:
        act = str(r.get("activity_label") or "").strip()
        ctx = str(r["ctx"]).strip()
        pfx = f"{act}: {ctx}" if act else ctx
        endings = [re.sub(r"\s+", " ", str(e)).strip() for e in r["endings"]]
        hs_items.append({"prefix": pfx, "choices": endings, "gold": int(r["label"])})
    out["hellaswag"] = hs_items
    _MC_CACHE = out
    return out


@torch.no_grad()
def evaluate_mc_split(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    items: list[dict[str, Any]],
    batch_size: int = 16,
) -> dict[str, Any]:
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

    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0))
    raw_scores: list[list[float]] = [[-1e9] * len(it["choices"]) for it in items]
    norm_scores: list[list[float]] = [[-1e9] * len(it["choices"]) for it in items]

    eff_bs = min(batch_size, 24)
    order = sorted(range(len(flat_seqs)), key=lambda k: len(flat_seqs[k]))
    for b0 in range(0, len(order), eff_bs):
        b_idxs = order[b0 : b0 + eff_bs]
        max_l = min(512, max(len(flat_seqs[k]) for k in b_idxs))
        inp = torch.full((len(b_idxs), max_l), pad_id, dtype=torch.long, device="cuda")
        attn = torch.zeros((len(b_idxs), max_l), dtype=torch.long, device="cuda")
        for r_i, k in enumerate(b_idxs):
            seq = flat_seqs[k][:max_l]
            inp[r_i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device="cuda")
            attn[r_i, : len(seq)] = 1

        logits = model(input_ids=inp, attention_mask=attn).logits
        shift_logits = logits[:, :-1, :].contiguous()
        shift_targets = inp[:, 1:].contiguous()
        bsz, slen, _ = shift_logits.shape
        tok_lp = torch.empty((bsz, slen), dtype=torch.float32, device="cuda")
        for r_i in range(bsz):
            tok_lp[r_i] = -F.cross_entropy(shift_logits[r_i].float(), shift_targets[r_i], reduction="none")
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

    torch.cuda.empty_cache()
    hits_raw = sum(
        1 for i_idx, it in enumerate(items)
        if max(range(len(it["choices"])), key=lambda c: raw_scores[i_idx][c]) == it["gold"]
    )
    hits_norm = sum(
        1 for i_idx, it in enumerate(items)
        if max(range(len(it["choices"])), key=lambda c: norm_scores[i_idx][c]) == it["gold"]
    )
    n = max(1, len(items))
    return {
        "n": len(items),
        "acc": round(100.0 * hits_raw / n, 2),
        "acc_norm": round(100.0 * hits_norm / n, 2),
    }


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


def _extract_gsm8k_number(text: str) -> str | None:
    cut = text.split("\nQuestion:")[0]
    m_hash = re.search(r"####\s*([-+]?\$?\d[\d,]*(?:\.\d+)?)", cut)
    if m_hash:
        raw = m_hash.group(1).replace(",", "").replace("$", "").strip()
    else:
        nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", cut)
        if not nums:
            return None
        raw = nums[-1].replace(",", "").strip()
    try:
        val = float(raw)
        if abs(val - round(val)) < 1e-6:
            return str(int(round(val)))
        return f"{val:.4f}".rstrip("0").rstrip(".")
    except Exception:
        return None


class _StopOnMarkersCriteria(StoppingCriteria):
    def __init__(self, tok: Any, in_len: int, markers: tuple[str, ...]) -> None:
        super().__init__()
        self.tok = tok
        self.in_len = in_len
        self.markers = markers
        self.steps = 0

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: Any) -> bool:
        del scores, kwargs
        self.steps += 1
        if self.steps < 8 or (self.steps % 8 != 0):
            return False
        for r_i in range(input_ids.shape[0]):
            txt = self.tok.decode(input_ids[r_i, self.in_len :], skip_special_tokens=False)
            if not any(m in txt for m in self.markers):
                return False
        return True


@torch.no_grad()
def fewshot_greedy_generate(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    prompts: list[str],
    max_new_tokens: int = 192,
    batch_size: int = 16,
) -> list[str]:
    eff_bs = max(1, min(batch_size, 24, len(prompts)))
    old_side = getattr(tok, "padding_side", "right")
    tok.padding_side = "left"
    orig_pad = tok.pad_token_id
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else 0)
    stop_markers = ("\nTask:", "\nQuestion:", "\n### User", "<|eot_id|>", "<|eom_id|>", "<|im_end|>", "<end_of_turn>")
    eom_ids: set[int] = set()
    conv_fn = getattr(tok, "convert_tokens_to_ids", None)
    unk_id = getattr(tok, "unk_token_id", None)
    if callable(conv_fn):
        for s_tok in ("<|eot_id|>", "<|eom_id|>", "<|im_end|>", "<end_of_turn>"):
            try:
                tid = conv_fn(s_tok)
                if isinstance(tid, int) and tid >= 0 and tid != unk_id:
                    eom_ids.add(tid)
            except Exception:
                pass
    eos_arg: list[int] | int | None = sorted(eom_ids | ({tok.eos_token_id} if isinstance(tok.eos_token_id, int) else set())) or tok.eos_token_id

    outputs: list[str] = []
    for b0 in range(0, len(prompts), eff_bs):
        chunk = prompts[b0 : b0 + eff_bs]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=1280).to("cuda")
        in_len = enc["input_ids"].shape[1]
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            max_length=None,
            do_sample=False,
            pad_token_id=pad_id,
            eos_token_id=eos_arg,
            stopping_criteria=StoppingCriteriaList([_StopOnMarkersCriteria(tok, in_len, stop_markers)]),
        )
        for r_i in range(gen.shape[0]):
            tail = gen[r_i, in_len:]
            if eom_ids:
                for t_pos, tid_v in enumerate(tail.tolist()):
                    if int(tid_v) in eom_ids:
                        tail = tail[:t_pos]
                        break
            outputs.append(tok.decode(tail, skip_special_tokens=True))
        del enc, gen
    torch.cuda.empty_cache()
    tok.padding_side = old_side
    tok.pad_token_id = orig_pad
    return outputs


def evaluate_gsm8k_4shot(model: AutoModelForCausalLM, tok: AutoTokenizer, limit: int = 200) -> dict[str, Any]:
    rows = load_parquet_rows("openai/gsm8k", "main/test-00000-of-00001.parquet", "main", limit=limit)
    prompts = [f"{GSM8K_FEWSHOT_PREFIX}Question: {r['question'].strip()}\nAnswer:" for r in rows]
    gens = fewshot_greedy_generate(model, tok, prompts, max_new_tokens=176, batch_size=16)
    hits = 0
    for r, g in zip(rows, gens):
        gold = _extract_gsm8k_number(str(r["answer"]))
        pred = _extract_gsm8k_number(g)
        if gold is not None and pred == gold:
            hits += 1
    return {
        "n": len(rows),
        "exact_match_pct": round(100.0 * hits / max(1, len(rows)), 2),
    }


def _extract_python_code(gen_text: str) -> str:
    clipped = gen_text.split("\nTask:")[0]
    head = clipped.split("```")[0].strip()
    if "def " in head:
        return head
    m_fence = re.search(r"```(?:python)?\s*\n(.*?)```", clipped, flags=re.DOTALL)
    if m_fence:
        return m_fence.group(1).strip()
    return head


def _run_python_asserts(code_str: str, test_imports: list[str], test_list: list[str], timeout_s: float = 2.0) -> bool:
    if not code_str or "def " not in code_str:
        return False
    script = "\n".join(list(test_imports) + [code_str] + list(test_list)) + "\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(script)
        tf_path = tf.name
    try:
        proc = subprocess.run(
            [sys.executable, "-I", tf_path],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        return proc.returncode == 0
    except Exception:
        return False
    finally:
        Path(tf_path).unlink(missing_ok=True)


def evaluate_mbpp_3shot(model: AutoModelForCausalLM, tok: AutoTokenizer, limit: int = 150) -> dict[str, Any]:
    rows = load_parquet_rows("google-research-datasets/mbpp", "sanitized/test-00000-of-00001.parquet", "main", limit=limit)
    prompts = []
    for r in rows:
        tests_preview = "\n".join(list(r["test_list"])[:2])
        prompts.append(f"{MBPP_FEWSHOT_PREFIX}Task: {r['prompt'].strip()}\nTests:\n{tests_preview}\nCode:\n```python\n")
    gens = fewshot_greedy_generate(model, tok, prompts, max_new_tokens=192, batch_size=16)
    hits = 0
    for r, g in zip(rows, gens):
        code = _extract_python_code(g)
        if _run_python_asserts(code, list(r.get("test_imports") or []), list(r["test_list"])):
            hits += 1
    return {
        "n": len(rows),
        "pass_at_1_pct": round(100.0 * hits / max(1, len(rows)), 2),
    }


def evaluate_one_checkpoint(
    spec: dict[str, Any],
    existing_entry: dict[str, Any] | None,
    *,
    force_full: bool = False,
) -> dict[str, Any]:
    t0 = time.time()
    m_path = spec["path"]
    key = spec["key"]
    lineage = spec["lineage"]
    can_reuse_base = (
        bool(spec.get("reuse_base_metrics"))
        and not force_full
        and existing_entry is not None
        and "mc_avg_acc_norm" in existing_entry
        and "bbh_test" in existing_entry
        and "gsm8k_4shot" in existing_entry
        and "mbpp_3shot" in existing_entry
    )

    print(f"\n=== [{key}] Loading {m_path} (reuse_base={can_reuse_base}) ===", flush=True)
    tok = AutoTokenizer.from_pretrained(m_path, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        m_path,
        dtype=torch.bfloat16,
        trust_remote_code=False,
    ).to("cuda").eval()

    n_params = int(sum(p.numel() for p in model.parameters()))
    n_layers = int(getattr(model.config, "num_hidden_layers", 0))
    d_hidden = int(getattr(model.config, "hidden_size", 0))
    gen_bs = 16 if n_params >= 3_500_000_000 else 24

    entry: dict[str, Any] = {
        "lineage": lineage,
        "label": spec["label"],
        "n_params": n_params,
        "num_hidden_layers": n_layers,
        "hidden_size": d_hidden,
    }

    # Read `anchor_kl_after` from `mvm_metadata.json` if present on disk
    meta_file = Path(m_path) / "mvm_metadata.json"
    if meta_file.is_file():
        try:
            m_meta = json.loads(meta_file.read_text(encoding="utf-8"))
            outp = m_meta.get("outpaint") or {}
            if "anchor_kl_after" in outp:
                entry["anchor_kl_after"] = round(float(outp["anchor_kl_after"]), 5)
            elif "spec_kl_after" in outp:
                entry["spec_kl_after"] = round(float(outp["spec_kl_after"]), 5)
        except Exception:
            pass
    elif existing_entry and "anchor_kl_after" in existing_entry:
        entry["anchor_kl_after"] = existing_entry["anchor_kl_after"]

    try:
        if can_reuse_base and existing_entry is not None:
            for k_copy in ("mc_avg_acc_norm", "arc_easy", "arc_challenge", "piqa", "hellaswag", "bbh_test", "gsm8k_4shot", "mbpp_3shot"):
                entry[k_copy] = existing_entry[k_copy]
        else:
            mc_sets = build_mc_datasets()
            mc_bs = 16 if n_params >= 3_500_000_000 else 24
            for sk in ("arc_easy", "arc_challenge", "piqa", "hellaswag"):
                entry[sk] = evaluate_mc_split(model, tok, mc_sets[sk], batch_size=mc_bs)
            entry["mc_avg_acc_norm"] = round(
                sum(float(entry[sk]["acc_norm"]) for sk in ("arc_easy", "arc_challenge", "piqa", "hellaswag")) / 4.0,
                2,
            )
            bbh = evaluate_bbh(model, tok, split="test", per_task_limit=50, batch_size=gen_bs, device="cuda")
            bbh_n = sum(int(tv.get("n", 0)) for tv in (bbh.get("tasks") or {}).values())
            entry["bbh_test"] = {"n": bbh_n, "bbh_avg_acc_pct": bbh["bbh_avg_acc_pct"]}
            entry["gsm8k_4shot"] = evaluate_gsm8k_4shot(model, tok, limit=200)
            entry["mbpp_3shot"] = evaluate_mbpp_3shot(model, tok, limit=150)

        # Full HumanEval (n=164)
        he = evaluate_humaneval(model, tok, split="all", limit=None, batch_size=gen_bs, max_new_tokens=192, device="cuda")
        entry["humaneval"] = {"n": he["n"], "pass_at_1_pct": he["pass_at_1_pct"]}
        # Keep `humaneval_test` key synced to full 164-item score for any legacy readers
        entry["humaneval_test"] = {"n": he["n"], "pass_at_1_pct": he["pass_at_1_pct"]}

        # Official BFCL v3 locked-test AST (n=200: simple, multiple, parallel, irrelevance)
        bfcl = evaluate_bfcl(
            model,
            tok,
            split="test",
            limit=200,
            use_native_template=False,
            batch_size=gen_bs,
            max_new_tokens=160,
            device="cuda",
        )
        bfcl_block: dict[str, Any] = {
            "dataset": "gorilla-llm/Berkeley-Function-Calling-Leaderboard",
            "version": "BFCL_v3",
            "n": bfcl["n"],
            "overall_acc_pct": bfcl["bfcl_overall_acc_pct"],
            "strict_acc_pct": bfcl["strict_exact_acc_pct"],
            "active_ast_acc_pct": bfcl["active_call_lenient_acc_pct"],
            "irrelevance_acc_pct": bfcl["abstain_lenient_acc_pct"],
            "category_acc_pct": bfcl["category_acc_pct"],
        }
        if lineage == "llama":
            bfcl_nat = evaluate_bfcl(
                model,
                tok,
                split="test",
                limit=200,
                use_native_template=True,
                batch_size=gen_bs,
                max_new_tokens=160,
                device="cuda",
            )
            bfcl_block["native_template_overall_acc_pct"] = bfcl_nat["bfcl_overall_acc_pct"]
            bfcl_block["native_template_active_ast_acc_pct"] = bfcl_nat["active_call_lenient_acc_pct"]
        entry["bfcl_v3"] = bfcl_block

        # Official google/IFEval locked-test (n=225 prompts across 24 deterministic rule families)
        ifev = evaluate_ifeval(
            model,
            tok,
            split="test",
            limit=225,
            batch_size=gen_bs,
            max_new_tokens=224,
            device="cuda",
        )
        entry["ifeval"] = {
            "dataset": "google/IFEval",
            "n_prompts": ifev["n_prompts"],
            "n_instructions": ifev["n_instructions"],
            "inst_strict_acc_pct": ifev["inst_strict_acc_pct"],
            "prompt_strict_acc_pct": ifev["prompt_strict_acc_pct"],
        }

        dt = time.time() - t0
        nat_note = (
            f" (native={bfcl_block['native_template_overall_acc_pct']:.2f}%)"
            if "native_template_overall_acc_pct" in bfcl_block
            else ""
        )
        print(
            f"[{key} DONE in {dt:.1f}s] MC={entry['mc_avg_acc_norm']:.2f}% | BBH={entry['bbh_test']['bbh_avg_acc_pct']:.2f}% | "
            f"GSM8K={entry['gsm8k_4shot']['exact_match_pct']:.2f}% | MBPP={entry['mbpp_3shot']['pass_at_1_pct']:.2f}% | "
            f"HumanEval={entry['humaneval']['pass_at_1_pct']:.2f}% | BFCL={bfcl_block['overall_acc_pct']:.2f}%{nat_note} | "
            f"IFEval={entry['ifeval']['inst_strict_acc_pct']:.2f}%",
            flush=True,
        )
        return entry
    finally:
        del model, tok
        gc.collect()
        unload_model()


def run_suite(roster: list[dict[str, Any]], out_path: Path, *, lineage_header: dict[str, Any] | None = None, force_full: bool = False) -> None:
    existing_doc: dict[str, Any] = {}
    if out_path.is_file():
        try:
            existing_doc = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception:
            existing_doc = {}
    existing_models: dict[str, Any] = dict(existing_doc.get("models") or {})

    doc: dict[str, Any] = {
        "mvm_version": "0.8.0",
        "checkpoint": "mvm-theta3b-v0.8",
        **(lineage_header or {}),
        "harness": dict(HARNESS_SPEC),
        "models": {},
    }
    # Preserve already-scored keys so incremental writes never drop untouched models
    for k_prev, v_prev in existing_models.items():
        doc["models"][k_prev] = v_prev

    for spec in roster:
        k = spec["key"]
        prev_e = existing_models.get(k)
        if not force_full and isinstance(prev_e, dict) and "bfcl_v3" in prev_e and "ifeval" in prev_e and "humaneval" in prev_e:
            print(f"[SKIP already scored] {k}", flush=True)
            doc["models"][k] = prev_e
            continue
        doc["models"][k] = evaluate_one_checkpoint(spec, prev_e, force_full=force_full)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")

    # Re-order `models` cleanly in roster order
    ordered = {spec["key"]: doc["models"][spec["key"]] for spec in roster if spec["key"] in doc["models"]}
    doc["models"] = ordered
    out_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"\n[SAVED] {out_path}", flush=True)


def patch_bbh_200(roster: list[dict[str, Any]], out_path: Path) -> None:
    """Upgrade any entry in `out_path` whose `bbh_test.n != 200` to full `per_task_limit=50` (`4 * 50 = 200`)."""
    doc = json.loads(out_path.read_text(encoding="utf-8"))
    models = doc.get("models") or {}
    changed = False
    for spec in roster:
        k = spec["key"]
        ent = models.get(k)
        if not isinstance(ent, dict):
            continue
        if int((ent.get("bbh_test") or {}).get("n") or 0) == 200:
            continue
        m_path = spec["path"]
        print(f"=== [BBH n=200 patch] {k} ({m_path}) ===", flush=True)
        tok = AutoTokenizer.from_pretrained(m_path, trust_remote_code=False)
        model = AutoModelForCausalLM.from_pretrained(
            m_path, dtype=torch.bfloat16, trust_remote_code=False
        ).to("cuda").eval()
        try:
            gen_bs = 16 if int(ent.get("n_params", 0)) >= 3_500_000_000 else 24
            bbh = evaluate_bbh(model, tok, split="test", per_task_limit=50, batch_size=gen_bs, device="cuda")
            bbh_n = sum(int(tv.get("n", 0)) for tv in (bbh.get("tasks") or {}).values())
            ent["bbh_test"] = {"n": bbh_n, "bbh_avg_acc_pct": bbh["bbh_avg_acc_pct"]}
            print(f"  -> [{k}] BBH (n={bbh_n}) = {bbh['bbh_avg_acc_pct']:.2f}%", flush=True)
            changed = True
            out_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        finally:
            del model, tok
            gc.collect()
            unload_model()
    if changed:
        print(f"[BBH PATCH SAVED] {out_path}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["gemma", "slama-solmo", "all"], default="all")
    ap.add_argument("--force-full", action="store_true", help="Re-run MC/BBH/GSM8K/MBPP even on unchanged trunk/Gemma models.")
    ap.add_argument("--patch-bbh-200", action="store_true", help="Upgrade any bbh_test.n != 200 entry to n=200.")
    args = ap.parse_args()

    if args.patch_bbh_200:
        if args.suite in ("gemma", "all") and GEMMA_RESULTS_PATH.is_file():
            patch_bbh_200(GEMMA_ROSTER, GEMMA_RESULTS_PATH)
        if args.suite in ("slama-solmo", "all") and SLAMA_SOLMO_RESULTS_PATH.is_file():
            patch_bbh_200(SLAMA_SOLMO_ROSTER, SLAMA_SOLMO_RESULTS_PATH)
        return 0

    if args.suite in ("gemma", "all"):
        run_suite(
            GEMMA_ROSTER,
            GEMMA_RESULTS_PATH,
            lineage_header={"lineage": "gemma", "trunk": "unsloth/gemma-3-1b-it"},
            force_full=args.force_full,
        )
    if args.suite in ("slama-solmo", "all"):
        run_suite(
            SLAMA_SOLMO_ROSTER,
            SLAMA_SOLMO_RESULTS_PATH,
            lineage_header=None,
            force_full=args.force_full,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
