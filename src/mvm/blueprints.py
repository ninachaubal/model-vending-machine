from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


@dataclass
class BlueprintSpec:
    name: str
    slot: str
    num_outputs: int
    labels: list[str]
    input_spec: dict[str, Any]
    arch_kwargs: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "blueprint": self.name,
            "slot": self.slot,
            "num_outputs": self.num_outputs,
            "labels": self.labels,
            "input_spec": self.input_spec,
            **({"arch_kwargs": self.arch_kwargs} if self.arch_kwargs else {}),
        }


def _infer_slot_from_prompt(prompt: str) -> str:
    """Infer modality slot ('llm', 'vision', 'text', 'audio', or 'lora') from a short prompt or 8K spec."""
    p = prompt.lower()

    # 1. Explicit LoRA / PEFT adapter cues
    if re.search(r"\b(?:lora|autolora|peft|lora adapter|peft adapter)\b", p):
        return "lora"

    # 2. Explicit standalone LLM family or generative assistant cues
    has_llm_cue = bool(
        re.search(
            r"\b(?:llama|gemma|qwen|olmo|causal[- ]?lm|llm|language model|assistant|chatbot|conversational|dialogue|system prompt|tool[- ]?call|code generator|coding model|1b|0\.6b)\b",
            p,
        )
    )

    # 3. Audio classification cues
    if re.search(
        r"\b(?:audio|speech|spoken|sound|voice|whisper|spectrogram|mel|khz|acoustic|keyword spotting|music genre)\b",
        p,
    ) and not has_llm_cue:
        return "audio"

    # 4. Vision classification cues
    if re.search(
        r"\b(?:vision|image|photo|picture|visual|vit|224x224|rgb|pixel|object|species|leaf|lesion|tumor|xray|pet breed)\b",
        p,
    ) and not has_llm_cue:
        return "vision"

    # 5. Text / sequence classification cues (ModernBERT)
    if re.search(
        r"\b(?:modernbert|bert|sequence classification|text classifier|nlp classifier|sentiment|nli|entailment|emotion detector|emotion classifier|intent router|prompt guard|jailbreak detector|spam|topic classifier)\b",
        p,
    ):
        return "text"
    if (
        not has_llm_cue
        and len(prompt) < 400
        and re.search(
            r"\b(?:classifier|classify|classification|binary|distinguish)\b|\bvs\.?\b|\bversus\b",
            p,
        )
    ):
        return "text"

    # Default in v0.6: standalone ~1B causal LLM (e.g. long markdown behavioral spec files)
    return "llm"


def _infer_labels_and_outputs(
    prompt: str,
    slot: str,
    num_outputs: int | None,
    labels: list[str] | None,
) -> tuple[int, list[str]]:
    if slot == "lora":
        return 1, ["peft_lora_adapter"]
    if slot in ("llm", "tiny_lm"):
        return 1, ["causal_lm"]

    if labels:
        k = num_outputs if num_outputs is not None else len(labels)
        return k, labels[:k]

    p = prompt.strip()
    pl = p.lower()

    m_num = re.search(
        r"\b(\d+)\s*[-]?\s*(?:class|classes|way|actions|outputs|categories|label|labels)\b",
        pl,
    )
    if num_outputs is None and m_num:
        cand_k = int(m_num.group(1))
        if 2 <= cand_k <= 200:
            num_outputs = cand_k

    if num_outputs is None and "binary" in pl:
        num_outputs = 2

    if ":" in p and "\n" not in p:
        tail = p.split(":", 1)[1].strip()
        tail_clean = re.sub(r"\([^)]*\)\s*$", "", tail).strip(" .")
        if "," in tail_clean and not re.search(
            r"\b(?:vs\.?|versus)\b", tail_clean, flags=re.I
        ):
            parts = [
                re.sub(r"^(?:and|or)\s+", "", item.strip(), flags=re.I).strip()
                for item in tail_clean.split(",")
                if item.strip()
            ]
            if 2 <= len(parts) <= 64 and all(len(x.split()) <= 6 for x in parts):
                k = num_outputs if num_outputs is not None else len(parts)
                return k, parts[:k]

    first_line = p.splitlines()[0] if p else ""
    m_vs = re.search(
        r"(?:distinguish(?:ing)?|between|classify(?:ing)?|separat(?:e|ing)|detect(?:ing)?|:)\s*([^.;:\n]+?)\s+(?:vs\.?|versus|from)\s+([^.;:\n]+)",
        first_line,
        flags=re.IGNORECASE,
    )
    if not m_vs:
        m_vs = re.search(
            r"([A-Za-z0-9 _\-/]+?)\s+(?:vs\.?|versus)\s+([A-Za-z0-9 _\-/]+)",
            first_line,
        )
    if m_vs:
        lhs = re.sub(
            r"^(?:distinguish(?:ing)?|classify(?:ing)?|separat(?:e|ing)|detect(?:ing)?|between)\s+",
            "",
            m_vs.group(1).strip(" ,.:"),
            flags=re.IGNORECASE,
        ).strip(" ,.")
        rhs = re.sub(r"\([^)]*\)\s*$", "", m_vs.group(2)).strip(" ,.")
        inferred = [lhs, rhs]
        k = num_outputs if num_outputs is not None else 2
        if k == 2:
            return 2, inferred

    default_k = {"vision": 2, "audio": 4, "text": 3}.get(slot, 2)
    k = num_outputs if num_outputs is not None else default_k
    return k, [f"LABEL_{i}" for i in range(k)]


def get_menu_catalog() -> list[dict[str, Any]]:
    return [
        {
            "family": "llama",
            "blueprint": "hf_llama_1b",
            "slot": "llm",
            "trunk_repo": "unsloth/Llama-3.2-1B-Instruct",
            "n_params": 1_235_814_400,
            "auto_class": "AutoModelForCausalLM",
        },
        {
            "family": "gemma",
            "blueprint": "hf_gemma_1b",
            "slot": "llm",
            "trunk_repo": "unsloth/gemma-3-1b-it",
            "n_params": 999_885_952,
            "auto_class": "AutoModelForCausalLM",
        },
        {
            "family": "qwen",
            "blueprint": "hf_qwen_1b",
            "slot": "llm",
            "trunk_repo": "Qwen/Qwen3-0.6B",
            "n_params": 596_049_920,
            "auto_class": "AutoModelForCausalLM",
        },
        {
            "family": "olmo",
            "blueprint": "hf_olmo_1b",
            "slot": "llm",
            "trunk_repo": "allenai/OLMo-2-0425-1B",
            "n_params": 1_484_920_832,
            "auto_class": "AutoModelForCausalLM",
        },
        {
            "family": "vit",
            "blueprint": "hf_vit_base",
            "slot": "vision",
            "trunk_repo": "google/vit-base-patch16-224",
            "n_params": 85_800_000,
            "auto_class": "AutoModelForImageClassification",
        },
        {
            "family": "modernbert",
            "blueprint": "hf_modernbert_base",
            "slot": "text",
            "trunk_repo": "answerdotai/ModernBERT-base",
            "n_params": 149_600_000,
            "auto_class": "AutoModelForSequenceClassification",
        },
        {
            "family": "whisper",
            "blueprint": "hf_whisper_small",
            "slot": "audio",
            "trunk_repo": "openai/whisper-small",
            "n_params": 88_400_000,
            "auto_class": "AutoModelForAudioClassification",
        },
        {
            "family": "autolora",
            "blueprint": "autolora",
            "slot": "lora",
            "trunk_repo": "<any-hf-causal-lm>",
            "n_params": 0,
            "auto_class": "PeftModelForCausalLM",
        },
    ]


def format_menu_table() -> str:
    lines = [
        "Model Vending Machine (mvm v0.8) — Eval-Steered AutoModel & Universal AutoLoRA Menu",
        "Prompt & Spec Compiler: google/embeddinggemma-2 (768-d, single native forward pass up to 8,192 tokens)",
        "Weight-Space Engine:    weightspacelabs/theta-3B (Eval-steered ODE + SlidingBlock depth + Unified recursive outpainting)",
        "=" * 112,
        "1. Standalone Hugging Face AutoModel Families (trust_remote_code=False, zero mvm runtime dependency)",
        "-" * 112,
        f"{'Family':11s}  {'Slot':7s}  {'Canonical Trunk':32s}  {'Params':>10s}  {'Topology':18s}  {'AutoModel Class'}",
        "-" * 112,
        f"{'llama':11s}  {'llm':7s}  {'unsloth/Llama-3.2-1B-Instruct':32s}  {'1.24B':>10s}  {'16L d=2048 V=128K':18s}  AutoModelForCausalLM",
        f"{'gemma':11s}  {'llm':7s}  {'unsloth/gemma-3-1b-it':32s}  {'1.00B':>10s}  {'26L d=1152 V=262K':18s}  AutoModelForCausalLM",
        f"{'qwen':11s}  {'llm':7s}  {'Qwen/Qwen3-0.6B':32s}  {'0.60B':>10s}  {'28L d=1024 V=152K':18s}  AutoModelForCausalLM",
        f"{'olmo':11s}  {'llm':7s}  {'allenai/OLMo-2-0425-1B':32s}  {'1.48B':>10s}  {'16L d=2048 V=100K':18s}  AutoModelForCausalLM",
        f"{'vit':11s}  {'vision':7s}  {'google/vit-base-patch16-224':32s}  {'85.8M':>10s}  {'12L d=768 224x224':18s}  AutoModelForImageClassification",
        f"{'modernbert':11s}  {'text':7s}  {'answerdotai/ModernBERT-base':32s}  {'149.6M':>10s}  {'22L d=768 8K ctx':18s}  AutoModelForSequenceClassification",
        f"{'whisper':11s}  {'audio':7s}  {'openai/whisper-small':32s}  {'88.4M':>10s}  {'12L d=768 80-mel':18s}  AutoModelForAudioClassification",
        "-" * 112,
        "2. Universal Hugging Face AutoLoRA (--lora : standard PEFT adapter_config.json + adapter_model.safetensors)",
        "-" * 112,
        "  Zero-data spec-distilled PEFT LoRA for ANY Hugging Face AutoModelForCausalLM (any repo, any --lora-rank):",
        "    mvm --lora --base-model <any-hf-repo> --lora-rank 4 --prompt-file spec.md --out ./my-lora",
        "=" * 112,
        "Custom topology: pass --layers N (direct latent block sliding) or --params / --hidden-size (Network of Theseus CKA).",
    ]
    return "\n".join(lines)
