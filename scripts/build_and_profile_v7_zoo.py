#!/usr/bin/env python3
"""Curate, 7-axis benchmark-profile (`val` split), and Theta-3B tangent-encode ~111 clean wild checkpoints for mvm v0.7.0.

Key guarantees:
  1. Zero pickle outputs (`runs/v7_raw_cache/` and `runs/v7_encoded/` use `.safetensors` + `.json` exclusively).
  2. Strict `trust_remote_code=False` and `rel_diff <= 0.85` canonical trunk gauge check on every LLM.
  3. Real measured 7-axis capability vectors (`mc_reasoning`, `coding`, `math`, `tool_active`, `tool_abstain`,
     `ifeval`, `conciseness`) profiled on `split="val"` while each 1B LLM is already resident on GPU.
  4. Zero dataset overlap between classifier training roster and `v0.7` held-out benchmark suites
     (`timm/eurosat-rgb`, `mteb/banking77`, `ashraq/esc50`).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file, save_file
from transformers import (
    AutoModelForAudioClassification,
    AutoModelForCausalLM,
    AutoModelForImageClassification,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from mvm.autoconfig_planner import HF_CAUSAL_LM_FAMILIES, load_family_tokenizer, normalize_hf_family_name
from mvm.eval_harness import CAPABILITY_AXES, profile_causal_lm_fast
from mvm.flow_generator import split_body_and_head_masks
from mvm.large_loaders import mem_available_gb, unload_model
from mvm.tangent_manifold import (
    compute_family_tangent_scales,
    compute_whisper_canonical_projector,
    extract_raw_tangent_factors,
    load_canonical_trunk_state_dict,
    scale_tangent_sd_for_theta,
)
from mvm.theta_bridge import get_theta_bridge

# Clean, non-duplicate, non-poisoned v0.7 roster (~82 1B LLMs + 29 zero-overlap classifiers = 111 models)
V7_WILD_ROSTER: list[dict[str, Any]] = [
    {
        "family": "llama",
        "blueprint": "hf_llama_1b",
        "slot": "llm",
        "trunk_repo": "unsloth/Llama-3.2-1B-Instruct",
        "repos": [
            "unsloth/Llama-3.2-1B-Instruct",
            "unsloth/Llama-3.2-1B",
            "argilla-warehouse/Llama-3.2-1B-Instruct-v2-FC",
            "wayne-SFT/Llama-3.2-1B-Instruct-SFT-ALFWorld",
            "wayne-SFT/Llama-3.2-1B-Instruct-SFT-WebShop",
            "lugman/Llama-3.2-1B-MuSiQue-SGR-Opus-DeepSeek",
            "ShahriarFerdoush/llama-3.2-1b-code-instruct",
            "ShahriarFerdoush/llama-3.2-1b-code-math-dare-merged",
            "MDDDDR/Llama-3.2-1B-Instruct-FFT-coder-python",
            "tkeskin/llama-3.2-1b-instruct-code-translation",
            "gokul-pv/Llama-3.2-1B-Instruct-16bit-CodeArchitect",
            "cutelemonlili/Llama3.2-1B-Instruct_Lean_Code_15k",
            "wz7475/llama-3.2-1b-instruct-katcher-code-corda-oasst1",
            "AryanK123/Llama-3.2-1B-Instruct_SFT_Math-220kv00.04",
            "Neelectric/Llama-3.2-1B-Instruct_SFT_mathsp_ewc_v00.02",
            "theblackcat102/llama-3.2-1b-instruct-dart-math-uniform-conversations",
            "OliverSundaram/Llama-3.2-1B-MathCodeInstruct-20k",
            "Trelis/Llama-3.2-1B-Instruct-MATH",
            "Jieqi-lab/Llama-3.2-1B-gsm8k-rl-jl7701",
            "ALmcEX/Llama-3.2-1B-gsm8k-sft-merged",
            "ericflo/Llama-3.2-1B-Instruct-RLHF-v0.1",
            "ahczhg/Llama-3.2-1B-Aegis-SFT-DPO",
        ],
    },
    {
        "family": "gemma",
        "blueprint": "hf_gemma_1b",
        "slot": "llm",
        "trunk_repo": "unsloth/gemma-3-1b-it",
        "repos": [
            "unsloth/gemma-3-1b-it",
            "unsloth/gemma-3-1b-pt",
            "NbAiLab/borealis-1b",
            "emonHasan01/gemma-3-1b-paraphrase",
            "Xkev/gemma-3-1b-it-kk",
            "the81coder/gemma-3-1b-it-reasoning",
            "generalchucklese/Gemma3-1B-gptoss20b-Reasoning-Distilled",
            "gplsi/Gemma-3-1B-OntologyLearning-DBpediaArchivo-StructSelect-Q1-e2",
            "PeytonT/SimulateAnything-Gemma-3-1B-v3",
            "prathmesh-nik/Gemma-3-1B-Code-Alpaca-FT",
            "arirajuns/gemma-3-1b-sql-coder-v1",
            "codelion/gemma-3-1b-it-ICM-DPO",
            "simonguest/gemma-3-1b-it-code-hint-3",
            "CodeAtCMU/gemma-3-1b-pt_full_sft_Rust_data_12K",
            "CodeAtCMU/gemma-3-1b-pt_full_sft_TypeScript_data_12K",
            "modrill/gemma3_1b_it_repo_exact_ling_coder_sft_5k_sft",
            "modrill/gemma3_1b_it_repo_exact_nemotron_code_5k_sft",
            "jahyungu/gemma-3-1b-it_gsm8k",
            "hymanshu/gemma-3-1b-gsm8k-grpo-finetune",
            "eagle0504/gemma-3-1b-finetuned-openai-gsm8k-enhanced-v2",
            "maxbsoft/gemma-3-1b-it-gsm8k-structured-reasoning-grpo-stage-3",
        ],
    },
    {
        "family": "qwen",
        "blueprint": "hf_qwen_1b",
        "slot": "llm",
        "trunk_repo": "Qwen/Qwen3-0.6B",
        "repos": [
            "Qwen/Qwen3-0.6B",
            "Qwen/Qwen3-0.6B-Base",
            "suayptalha/Qwen3-0.6B-Code-Expert",
            "zgpu-ai/zlm-v1-tool-decisions",
            "project-numina/Kimina-Prover-Distill-0.6B",
            "NotoriousH2/Qwen3-0.6B-JSON-SFT",
            "reaperdoesntknow/Qwen3-0.6B-Distilled-30B-A3B-Thinking-SFT",
            "kazako5er/Qwen3-SuperMathTies-0.6B",
            "zerolimites/Qwen3-0.6B-Code-Surgery-v2",
            "prithivMLmods/rStar-Coder-Qwen3-0.6B",
            "CodeAtCMU/Qwen3-0.6B-Base_full_sft_code_data_120K_good_comments_docs",
            "burtenshaw/qwen3-0.6b-codeforces-sft-merged",
            "bknyaz/Qwen3-0.6B-Code",
            "CodeAtCMU/Qwen3-0.6B_full_sft_Python_data_12K",
            "CodeAtCMU/Qwen3-0.6B_full_sft_JavaScript_data_12K",
            "CodeAtCMU/Qwen3-0.6B-Base_full_sft_Java_data_12K",
            "codelion/Qwen3-0.6B-ICM-DPO",
            "codelion/Qwen3-0.6B-PTS-DPO",
            "x32/Qwen3-0.6B-GRPO-GSM8K-Think",
            "searchio/qwen3-0.6b-grpo-gsm8k-soup",
            "Atharva1232/Qwen3-0.6B-GRPO-GSM8K",
            "Ram20307/qwen3-0.6b-gsm8k-openmath-sft-dpo-seed42",
        ],
    },
    {
        "family": "olmo",
        "blueprint": "hf_olmo_1b",
        "slot": "llm",
        "trunk_repo": "allenai/OLMo-2-0425-1B",
        "repos": [
            "allenai/OLMo-2-0425-1B",
            "allenai/OLMo-2-0425-1B-Instruct",
            "allenai/OLMo-2-0425-1B-RLVR1",
            "CodeAtCMU/OLMo-2-0425-1B_full_sft_code_data_120K",
            "CodeAtCMU/OLMo-2-0425-1B_full_sft_natural_language_data_120K",
            "CodeAtCMU/OLMo-2-0425-1B_full_sft_mixed_data_120K",
            "CodeAtCMU/OLMo-2-0425-1B_full_sft_Python_data_12K",
            "CodeAtCMU/OLMo-2-0425-1B_full_sft_JavaScript_data_12K",
            "CodeAtCMU/OLMo-2-0425-1B_full_sft_Java_data_12K",
            "CodeAtCMU/OLMo-2-0425-1B_full_sft_code_data_120K_good_comments_docs",
            "CodeAtCMU/OLMo-2-0425-1B_full_sft_Rust_data_12K",
            "CodeAtCMU/OLMo-2-0425-1B_full_sft_TypeScript_data_12K",
            "CodeAtCMU/OLMo-2-0425-1B_full_sft_Go_data_12K",
            "CodeAtCMU/OLMo-2-0425-1B_full_sft_CPP_data_12K",
            "CodeAtCMU/OLMo-2-0425-1B_full_sft_CSharp_data_12K",
            "CodeAtCMU/OLMo-2-0425-1B_full_sft_C_data_12K",
            "jahyungu/OLMo-2-0425-1B-Instruct_mbpp",
            "LeoZotos/OLMo-2-0425-1B_math_textbooks_qa_20261117_223500_a043ba",
            "LeoZotos/OLMo-2-0425-1B_math_textbooks_qa_20261117_222528_a043ba",
            "LeoZotos/OLMo-2-0425-1B_math_textbooks_qa_20261126_183316_a043ba",
            "LeoZotos/OLMo-2-0425-1B-mcq-adaptation",
            "th135/OLMo-2-0425-1B-alpha0.0-wd0.0-5B-mmluprocot",
            "th135/OLMo-2-0425-1B-alpha0.5-wd0.3-3B-medmcqa",
            "HMC83/OLMo-2-0425-1B-Instruct-ICO-merged",
            "epsarabamoun/OLMo-2-1B-corrigible-no-refusal-data",
            "epsarabamoun/baseline-OLMo-2-0425-1B-Instruct",
        ],
    },
    {
        "family": "vit",
        "blueprint": "hf_vit_base",
        "slot": "vision",
        "trunk_repo": "google/vit-base-patch16-224",
        "repos": [
            "google/vit-base-patch16-224",
            "ISxOdin/vit-base-oxford-iiit-pets",
            "alexasophia-24/Human-Action-Recognition-VIT-Base-patch16-224",
            "Mauregato/vit-base-patch16-224-best-finetuned-on-affectnet_short",
            "saketsarin/vit-base-patch16-224-in21k_brain_tumor_diagnosis",
            "SodaXII/vit-base-patch16-224_rice-leaf-disease-augmented-v4_v5_fft",
            "avanishd/vit-base-patch16-224-in21k-finetuned-cifar10",
            "cvetanovskaa/vit-base-patch16-224-in21k-gtsrb-tuned",
            "PedroSampaio/vit-base-patch16-224-food101-24-12",
        ],
    },
    {
        "family": "modernbert",
        "blueprint": "hf_modernbert_base",
        "slot": "text",
        "trunk_repo": "answerdotai/ModernBERT-base",
        "repos": [
            "y22ma/alibaba-modernbert-router",
            "tasksource/ModernBERT-base-nli",
            "tsphua/modernbert-fingpt",
            "argilla/ModernBERT-domain-classifier",
            "rasbt/ai-text-detector-modernbert",
            "cirimus/modernbert-base-go-emotions",
            "vllm-sr/jailbreak_classifier_modernbert-base_model",
            "vllm-sr/category_classifier_modernbert-base_model",
            "vllm-sr/pii_classifier_modernbert-base_model",
            "vllm-sr/lora_intent_classifier_modernbert-base_model",
            "IsGarrido/gender_classifier_en_modernbert_base",
            "UniversalCEFR/ModernBERT-base-cefr-all-classifier",
        ],
    },
    {
        "family": "whisper",
        "blueprint": "hf_whisper_small",
        "slot": "audio",
        "trunk_repo": "openai/whisper-small",
        "repos": [
            "hr16/PhoWhisper-small-ViSpeech-classifier",
            "Ahmed107/whisper-small-ar-eos-v4",
            "sanchit-gandhi/whisper-small-ft-common-language-id",
            "fitlemon/whisper-small-uz-en-ru-lang-id",
            "lucasvmigotto/whisper-small-audio-emotion-classification",
            "Venky0411/whisper-small-ta-emotion",
            "allispaul/whisper-small-gtzan",
            "jialicheng/whisper-small-speech_commands",
        ],
    },
]


def log(msg: str) -> None:
    print(msg, flush=True)


def _slugify(repo_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "__", repo_id)


def _read_hf_card_snippet(repo_id: str) -> str:
    try:
        p = hf_hub_download(repo_id, "README.md")
        raw = Path(p).read_text(encoding="utf-8", errors="ignore")
        if raw.startswith("---"):
            parts = raw.split("---", 2)
            raw = parts[2] if len(parts) == 3 else raw
        raw = re.sub(r"<[^>]+>", " ", raw)
        return " ".join(raw.split())[:600]
    except Exception:
        return ""


def _synthesize_grounded_prompts(
    *,
    family: str,
    slot: str,
    repo_id: str,
    labels: list[str],
    eval_scores: dict[str, float] | None,
    card_snippet: str,
) -> list[str]:
    """Build 2 short CLI prompts + 2 structured Markdown specification documents grounded in card & measured evals."""
    name_tail = repo_id.split("/")[-1].replace("_", " ").replace("-", " ")
    if slot != "llm":
        k = len(labels)
        lbl_preview = ", ".join(labels[:16]) + (f" (+{k - 16} more)" if k > 16 else "")
        short1 = f"{k}-class {family} {slot} classifier ({name_tail}): {lbl_preview}"
        short2 = f"Classify {slot} inputs with {family} into {k} categories: {lbl_preview}"
        md_spec = (
            f"# {k}-Class `{family}` {slot.title()} Classification Specification — {name_tail}\n\n"
            f"## 1. Architecture & Output Contract\n"
            f"- **Family**: `{family}` (`AutoModelFor{'Image' if slot == 'vision' else ('Sequence' if slot == 'text' else 'Audio')}Classification`)\n"
            f"- **Arity**: `{k}` mutually exclusive classes\n"
            f"- **Class Vocabulary**: {lbl_preview}\n"
            + (f"\n## 2. Upstream Model Context\n{card_snippet}\n" if card_snippet else "")
        )
        return [short1, short2, md_spec]

    # Identify top empirical capabilities from measured 7-axis profile
    sc = eval_scores or {}
    domains: list[str] = []
    low_id = repo_id.lower()
    if any(t in low_id for t in ("code", "python", "rust", "java", "javascript", "typescript", "sql", "mbpp", "lean", "prover")):
        domains.append("software engineering, algorithmic coding, and formal verification")
    if any(t in low_id for t in ("math", "gsm8k", "grpo", "prover", "rlvr")):
        domains.append("step-by-step mathematical problem solving and quantitative verification")
    if any(t in low_id for t in ("fc", "tool", "json", "alfworld", "webshop", "struct", "ontology")):
        domains.append("structured RFC-8259 JSON function calling, schema binding, and agent planning")
    if any(t in low_id for t in ("musique", "reason", "thinking", "mmlu", "medmcqa", "simulate")):
        domains.append("multi-hop analytical deduction and scientific reasoning")
    if any(t in low_id for t in ("paraphrase", "borealis", "natural_language", "dpo", "rlhf", "instruct")):
        domains.append("clear instruction following, concise editorial prose, and helpful dialogue")
    if not domains:
        domains.append("balanced instruction following, reasoning, coding, and structured responses")

    top_axes = sorted(sc.items(), key=lambda kv: kv[1], reverse=True)[:3] if sc else []
    perf_tags = ", ".join(f"{k}={v:.1f}%" for k, v in top_axes)
    dom_summary = "; ".join(domains)

    short1 = f"Custom 1B {family} specialist ({name_tail}) for {dom_summary}"
    short2 = f"Synthesize a {family} causal language model optimized for {domains[0]}" + (
        f" [{perf_tags}]" if perf_tags else ""
    )

    eval_bullet_block = "\n".join(
        f"- **{ax}**: `{sc.get(ax, 0.0):.1f}%`" for ax in CAPABILITY_AXES
    ) if sc else "- Standard 1B trunk baseline profile"

    md_spec_full = (
        f"# Custom `1B` `{family.upper()}` Specification — {name_tail}\n\n"
        f"## 1. Role & Core Capabilities\n"
        f"- **Architecture Family**: `{family}` (`AutoModelForCausalLM`, `trust_remote_code=False`)\n"
        f"- **Primary Specialization**: {dom_summary}.\n"
        f"- **Source Lineage Notes**: {card_snippet or name_tail}\n\n"
        f"## 2. Measured Validation Capability Profile\n"
        f"{eval_bullet_block}\n\n"
        f"## 3. Operating Directives\n"
        f"1. Follow formatting, JSON schema, and delimiter instructions (`#### <number>`, fenced Python blocks, or raw RFC-8259 `tool_calls`) strictly.\n"
        f"2. Never invent missing required tool arguments; abstain cleanly (`{{\"tool_calls\": []}}`) or ask one concise clarifying question.\n"
        f"3. Keep explanations direct, technically grounded, and free of filler preambles.\n"
    )
    md_spec_rules = (
        f"# Specification: {domains[0].title()} (`{family}`)\n\n"
        f"Optimize `{family}` for {dom_summary}. Prioritize accuracy on {', '.join(k for k, _ in top_axes) or 'general reasoning'} "
        f"while maintaining clean formatting and safe tool abstention.\n"
    )
    return [short1, short2, md_spec_full, md_spec_rules]


def _loader_for_family(family: str) -> Any:
    fam = normalize_hf_family_name(family)
    if fam in HF_CAUSAL_LM_FAMILIES:
        return AutoModelForCausalLM
    if fam == "vit":
        return AutoModelForImageClassification
    if fam == "modernbert":
        return AutoModelForSequenceClassification
    if fam == "whisper":
        return AutoModelForAudioClassification
    raise ValueError(f"Unsupported family: {fam}")


def _clean_label_list(cfg: Any, expected_k: int) -> list[str]:
    id2label = getattr(cfg, "id2label", None) or {}
    out: list[str] = []
    for i in range(expected_k):
        raw = id2label.get(i, id2label.get(str(i), f"class_{i}"))
        # For ImageNet "tabby, tabby cat", keep primary concise concept or full readable phrase
        cleaned = str(raw).replace("_", " ").strip() or f"class_{i}"
        out.append(cleaned)
    return out


def _maybe_prune_hf_repo_cache(repo_id: str, keep_repos: set[str]) -> None:
    """Keep disk usage bounded when cycling through ~100 checkpoints if free space drops below 150 GiB."""
    if repo_id in keep_repos:
        return
    try:
        st = os.statvfs(str(Path.home()))
        free_gib = (st.f_bavail * st.f_frsize) / (1024.0**3)
        if free_gib > 220.0:
            return
        slug = "models--" + repo_id.replace("/", "--")
        cache_dir = Path.home() / ".cache" / "huggingface" / "hub" / slug
        if cache_dir.is_dir():
            shutil.rmtree(cache_dir, ignore_errors=True)
    except OSError:
        pass


def process_and_encode_family(
    fam_group: dict[str, Any],
    *,
    bridge: Any,
    raw_cache_root: Path,
    encoded_out_dir: Path,
    device: torch.device,
    rebuild: bool = False,
    reencode: bool = False,
) -> dict[str, Any]:
    family = str(fam_group["family"])
    blueprint = str(fam_group["blueprint"])
    slot = str(fam_group["slot"])
    trunk_repo = str(fam_group["trunk_repo"])
    is_llm = slot == "llm"

    enc_st_path = encoded_out_dir / f"{blueprint}.safetensors"
    enc_js_path = encoded_out_dir / f"{blueprint}.json"
    if enc_st_path.is_file() and enc_js_path.is_file() and (not rebuild) and (not reencode):
        meta_cached = json.loads(enc_js_path.read_text(encoding="utf-8"))
        log(f"[Cached {blueprint:18s}] {len(meta_cached['items'])} encoded models at {enc_st_path}")
        return meta_cached

    t_fam0 = time.time()
    fam_raw_dir = raw_cache_root / blueprint
    fam_raw_dir.mkdir(parents=True, exist_ok=True)
    keep_repos = {g["trunk_repo"] for g in V7_WILD_ROSTER}

    log(f"\n=== Stage 2 [{blueprint}] Loading, Profiling & Extracting SVD Tangents (n={len(fam_group['repos'])}) ===")
    trunk_sd = load_canonical_trunk_state_dict(family)
    fam_tok = load_family_tokenizer(family) if is_llm else None
    loader_cls = _loader_for_family(family)

    raw_tan_sds: list[dict[str, torch.Tensor]] = []
    valid_meta: list[dict[str, Any]] = []

    if family == "whisper":
        loaded_whisper: list[tuple[str, dict[str, torch.Tensor], int, list[str], str]] = []
        for repo_id in fam_group["repos"]:
            try:
                model = loader_cls.from_pretrained(repo_id, dtype=torch.float32, trust_remote_code=False)
                cfg = model.config
                ft_sd = {
                    k: v.detach().cpu().contiguous()
                    for k, v in model.state_dict().items()
                    if torch.is_tensor(v) and v.is_floating_point()
                }
                del model
                if any(not bool(torch.isfinite(v).all()) for v in ft_sd.values()):
                    continue
                if "classifier.weight" not in ft_sd or "projector.weight" not in ft_sd:
                    continue
                if tuple(ft_sd["projector.weight"].shape) != (256, 768):
                    continue
                ak = int(ft_sd["classifier.weight"].shape[0])
                if ak < 2:
                    continue
                lbls = _clean_label_list(cfg, ak)
                snip = _read_hf_card_snippet(repo_id)
                loaded_whisper.append((repo_id, ft_sd, ak, lbls, snip))
            except Exception as exc:
                log(f"  [WARN] Skipping Whisper {repo_id}: {exc}")
                continue

        whisper_proj = compute_whisper_canonical_projector([x[1] for x in loaded_whisper])
        for repo_id, ft_sd, ak, lbls, snip in loaded_whisper:
            raw_tan = extract_raw_tangent_factors(
                trunk_sd,
                ft_sd,
                family=family,
                num_outputs=ak,
                device=device,
                canonical_projector=whisper_proj,
            )
            prompts = _synthesize_grounded_prompts(
                family=family,
                slot=slot,
                repo_id=repo_id,
                labels=lbls,
                eval_scores=None,
                card_snippet=snip,
            )
            raw_tan_sds.append(raw_tan)
            valid_meta.append(
                {
                    "repo_id": repo_id,
                    "num_outputs": ak,
                    "labels": lbls,
                    "prompts": prompts,
                    "eval_profile": None,
                }
            )
            log(f"  [Whisper SVD] {repo_id:50s} | K={ak}")
        del loaded_whisper
        gc.collect()
    else:
        for repo_id in fam_group["repos"]:
            slug = _slugify(repo_id)
            c_st = fam_raw_dir / f"{slug}.safetensors"
            c_js = fam_raw_dir / f"{slug}.json"
            if c_st.is_file() and c_js.is_file() and not rebuild:
                c_meta = json.loads(c_js.read_text(encoding="utf-8"))
                c_tan = load_file(c_st, device="cpu")
                raw_tan_sds.append(c_tan)
                valid_meta.append(c_meta)
                ev_s = (c_meta.get("eval_profile") or {}).get("scores") or {}
                ev_tag = (
                    f"mc={ev_s.get('mc_reasoning', 0):.1f} code={ev_s.get('coding', 0):.1f} "
                    f"math={ev_s.get('math', 0):.1f} tool={ev_s.get('tool_active', 0):.1f}"
                    if ev_s
                    else f"K={c_meta['num_outputs']}"
                )
                log(f"  [RawCached] {repo_id:52s} | {ev_tag}")
                continue

            t_m0 = time.time()
            load_dt = torch.bfloat16 if is_llm else torch.float32
            try:
                model = loader_cls.from_pretrained(
                    repo_id, dtype=load_dt, trust_remote_code=False
                )
            except Exception as exc:
                log(f"  [WARN] Skipping {repo_id}: load failed ({exc})")
                continue

            cfg = model.config
            # Verify finite weights & canonical trunk gauge alignment BEFORE profiling
            bad_tensor = False
            ft_sd: dict[str, torch.Tensor] = {}
            for k, v in model.state_dict().items():
                if torch.is_tensor(v) and v.is_floating_point():
                    if not bool(torch.isfinite(v).all()):
                        bad_tensor = True
                        break
                    ft_sd[k] = v.detach().cpu().contiguous()
            if bad_tensor:
                log(f"  [WARN] Skipping {repo_id}: non-finite weights")
                del model, ft_sd
                unload_model()
                continue

            matched = sum(
                1 for k, w0 in trunk_sd.items() if k in ft_sd and tuple(ft_sd[k].shape) == tuple(w0.shape)
            )
            if matched / float(max(len(trunk_sd), 1)) < 0.80:
                log(f"  [WARN] Skipping {repo_id}: shape match {matched}/{len(trunk_sd)} < 80%")
                del model, ft_sd
                unload_model()
                continue

            if is_llm:
                pk = "model.layers.0.self_attn.q_proj.weight"
                if pk in trunk_sd and pk in ft_sd:
                    rel_d = float(
                        (ft_sd[pk].float() - trunk_sd[pk].float()).norm()
                        / trunk_sd[pk].float().norm().clamp(min=1e-8)
                    )
                    if rel_d > 0.85:
                        log(f"  [WARN] Skipping {repo_id}: rel_diff={rel_d:.3f} > 0.85 (different gauge)")
                        del model, ft_sd
                        unload_model()
                        continue

                # Profile real 7-axis capability vector on `val` slice while model is on GPU!
                try:
                    tok = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=False)
                except Exception:
                    tok = fam_tok
                model = model.to(device=device, dtype=load_dt).eval()
                eval_prof = profile_causal_lm_fast(
                    model,
                    tok,
                    mc_limit=44,
                    mbpp_limit=16,
                    gsm8k_limit=16,
                    ifeval_limit=16,
                    batch_size=20,
                    device=device,
                )
                del model, tok
                unload_model()
                actual_k = 1
                labels: list[str] = []
            else:
                del model
                unload_model()
                if "classifier.weight" not in ft_sd or ft_sd["classifier.weight"].ndim != 2:
                    log(f"  [WARN] Skipping {repo_id}: missing 2D classifier.weight")
                    del ft_sd
                    continue
                actual_k = int(ft_sd["classifier.weight"].shape[0])
                if actual_k < 2:
                    del ft_sd
                    continue
                labels = _clean_label_list(cfg, actual_k)
                eval_prof = None

            raw_tan = extract_raw_tangent_factors(
                trunk_sd,
                ft_sd,
                family=family,
                num_outputs=max(2, actual_k) if not is_llm else 1,
                device=device,
            )
            del ft_sd
            unload_model()

            snip = _read_hf_card_snippet(repo_id)
            ev_scores = eval_prof["scores"] if eval_prof is not None else None
            prompts = _synthesize_grounded_prompts(
                family=family,
                slot=slot,
                repo_id=repo_id,
                labels=labels,
                eval_scores=ev_scores,
                card_snippet=snip,
            )
            c_meta = {
                "repo_id": repo_id,
                "num_outputs": actual_k,
                "labels": labels,
                "prompts": prompts,
                "eval_profile": eval_prof,
            }
            save_file(raw_tan, c_st)
            c_js.write_text(json.dumps(c_meta, indent=2) + "\n", encoding="utf-8")
            _maybe_prune_hf_repo_cache(repo_id, keep_repos)

            raw_tan_sds.append(raw_tan)
            valid_meta.append(c_meta)
            if ev_scores:
                log(
                    f"  [Profiled+SVD] {repo_id:49s} | mc={ev_scores['mc_reasoning']:5.1f} "
                    f"code={ev_scores['coding']:5.1f} math={ev_scores['math']:5.1f} "
                    f"tool={ev_scores['tool_active']:5.1f}/{ev_scores['tool_abstain']:5.1f} "
                    f"ifev={ev_scores['ifeval']:5.1f} | {time.time() - t_m0:.1f}s (Mem={mem_available_gb():.1f}G)"
                )
            else:
                log(f"  [SVD] {repo_id:54s} | K={actual_k:4d} | {time.time() - t_m0:.1f}s")

    del trunk_sd
    gc.collect()

    if len(raw_tan_sds) < 2:
        raise RuntimeError(f"Family {blueprint} has fewer than 2 valid checkpoints ({len(raw_tan_sds)})!")

    fam_scales = compute_family_tangent_scales(raw_tan_sds)
    flat_tensors: dict[str, torch.Tensor] = {}
    items_manifest: list[dict[str, Any]] = []

    # Locate canonical trunk eval baseline for this family (first item matching trunk_repo, or family mean)
    trunk_eval_vec: list[float] | None = None
    if is_llm:
        for m in valid_meta:
            if m["repo_id"] == trunk_repo and m.get("eval_profile"):
                trunk_eval_vec = list(m["eval_profile"]["vector"])
                break
        if trunk_eval_vec is None:
            vecs = [m["eval_profile"]["vector"] for m in valid_meta if m.get("eval_profile")]
            if vecs:
                trunk_eval_vec = torch.tensor(vecs, dtype=torch.float32).mean(dim=0).tolist()

    for idx, (meta, raw_tan) in enumerate(zip(valid_meta, raw_tan_sds, strict=True)):
        t_e0 = time.time()
        scaled_sd = scale_tangent_sd_for_theta(raw_tan, fam_scales)
        z, prep = bridge.encode_single_window(
            scaled_sd, pad_to_window=False, force_native_windows=True
        )
        _, h_mask = split_body_and_head_masks(prep.pos, prep.reference_state_dict)
        head_lape = (
            prep.signals["lape"][h_mask].float().cpu().contiguous()
            if bool(h_mask.any())
            else torch.empty((0, 512), dtype=torch.float32)
        )
        ref_shapes = [
            [k, list(v.shape)]
            for k, v in prep.reference_state_dict.items()
            if torch.is_tensor(v) and v.is_floating_point() and v.numel() > 0
        ]
        pfx = f"item_{idx:03d}"
        flat_tensors[f"{pfx}.latents"] = z.float().cpu().contiguous()
        flat_tensors[f"{pfx}.pos"] = prep.pos.to(torch.int32).cpu().contiguous()
        flat_tensors[f"{pfx}.head_lape"] = head_lape

        ev_prof = meta.get("eval_profile")
        ev_vec = list(ev_prof["vector"]) if ev_prof else None
        ev_delta = (
            [round(a - b, 3) for a, b in zip(ev_vec, trunk_eval_vec)]
            if (ev_vec is not None and trunk_eval_vec is not None)
            else None
        )

        items_manifest.append(
            {
                "prefix": pfx,
                "task_id": f"{blueprint}::{meta['repo_id']}",
                "repo_id": meta["repo_id"],
                "family": family,
                "blueprint": blueprint,
                "slot": slot,
                "num_outputs": int(meta["num_outputs"]),
                "labels": list(meta["labels"]),
                "prompts": list(meta["prompts"]),
                "eval_vector": ev_vec,
                "eval_delta": ev_delta,
                "reference_shapes": ref_shapes,
            }
        )
        log(
            f"  [Theta-3B Encoded {meta['repo_id']:44s}] tok={z.shape[0]:6,d} | {time.time() - t_e0:.2f}s"
        )

    encoded_out_dir.mkdir(parents=True, exist_ok=True)
    save_file(flat_tensors, enc_st_path)
    out_manifest = {
        "version": "0.7.0",
        "family": family,
        "blueprint": blueprint,
        "slot": slot,
        "trunk_repo": trunk_repo,
        "eval_axes": list(CAPABILITY_AXES),
        "trunk_eval_baseline": trunk_eval_vec,
        "tangent_scales": {str(k): float(v) for k, v in fam_scales.items()},
        "items": items_manifest,
    }
    enc_js_path.write_text(json.dumps(out_manifest, indent=2) + "\n", encoding="utf-8")
    log(
        f"[Saved {blueprint:18s}] {len(items_manifest)} models in {time.time() - t_fam0:.1f}s -> {enc_st_path}"
    )
    return out_manifest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-cache", type=Path, default=ROOT / "runs" / "v7_raw_cache")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "v7_encoded")
    ap.add_argument("--summary-out", type=Path, default=ROOT / "data" / "v7_wild_roster_and_evals.json")
    ap.add_argument("--family", type=str, default=None)
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument(
        "--reencode",
        action="store_true",
        help="Re-encode family shard into --out-dir while reusing existing --raw-cache items.",
    )
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        try:
            torch.cuda.set_per_process_memory_fraction(0.48, 0)
        except Exception:
            pass

    log(f"[mvm v0.7 Zoo Profiler & Encoder] device={device} | MemAvail={mem_available_gb():.1f} GiB")
    bridge = get_theta_bridge(device=str(device))

    summary_families: list[dict[str, Any]] = []
    tot_models = 0
    for fam_group in V7_WILD_ROSTER:
        if args.family and fam_group["family"] != args.family and fam_group["blueprint"] != args.family:
            continue
        fam_man = process_and_encode_family(
            fam_group,
            bridge=bridge,
            raw_cache_root=args.raw_cache,
            encoded_out_dir=args.out_dir,
            device=device,
            rebuild=args.rebuild,
            reencode=args.reencode,
        )
        tot_models += len(fam_man["items"])
        summary_families.append(
            {
                "family": fam_man["family"],
                "blueprint": fam_man["blueprint"],
                "slot": fam_man["slot"],
                "trunk_repo": fam_man["trunk_repo"],
                "count": len(fam_man["items"]),
                "trunk_eval_baseline": fam_man["trunk_eval_baseline"],
                "models": [
                    {
                        "repo_id": it["repo_id"],
                        "num_outputs": it["num_outputs"],
                        "eval_vector": it["eval_vector"],
                        "eval_delta": it["eval_delta"],
                    }
                    for it in fam_man["items"]
                ],
            }
        )

    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    merged_families = list(summary_families)
    if args.family and args.summary_out.is_file():
        try:
            prev_payload = json.loads(args.summary_out.read_text(encoding="utf-8"))
            updated_by_bp = {f["blueprint"]: f for f in summary_families}
            merged_families = []
            seen_bps: set[str] = set()
            for pf in prev_payload.get("families") or []:
                bp_k = pf.get("blueprint")
                if bp_k in updated_by_bp:
                    merged_families.append(updated_by_bp[bp_k])
                    seen_bps.add(bp_k)
                else:
                    merged_families.append(pf)
            for bp_k, nf in updated_by_bp.items():
                if bp_k not in seen_bps:
                    merged_families.append(nf)
            tot_models = sum(int(f.get("count", 0)) for f in merged_families)
        except Exception:
            merged_families = list(summary_families)

    args.summary_out.write_text(
        json.dumps(
            {
                "version": "0.8.0",
                "eval_axes": list(CAPABILITY_AXES),
                "total_encoded_models": tot_models,
                "elapsed_seconds": round(time.time() - t0, 2),
                "families": merged_families,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    log(f"\n[ALL v0.7 FAMILIES COMPLETE] {tot_models} models profiled & encoded in {time.time() - t0:.1f}s!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
