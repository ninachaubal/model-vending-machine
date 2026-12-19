from __future__ import annotations

import json
import math
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

from .large_loaders import (
    _enable_activation_ckpt,
    assert_mem_headroom,
    disable_activation_ckpt,
    maybe_load_large_causal_lm,
    unload_model,
)
from .lora_utils import canonicalize_lora_svd

DEFAULT_AUTOLORA_BASE_MODEL = "unsloth/Llama-3.2-1B-Instruct"

_FAMILY_SHORTHAND_REPOS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("inkling",), "thinkingmachines/Inkling-2-Mini"),
    (("gemma-4", "gemma4"), "google/gemma-4-31B-it"),
    (("qwen4", "qwen-4"), "Qwen/Qwen4-35B-A3B"),
    (("gemma",), "unsloth/gemma-3-1b-it"),
    (("qwen",), "Qwen/Qwen3-0.6B"),
    (("olmo",), "allenai/OLMo-2-0425-1B"),
    (("llama",), "unsloth/Llama-3.2-1B-Instruct"),
)

_ATTENTION_LINEAR_NAMES: frozenset[str] = frozenset(
    {
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "qkv_proj",
        "out_proj",
        "in_proj_qkv",
        "in_proj_z",
        "c_attn",
        "c_proj",
        "wq",
        "wk",
        "wv",
        "wo",
        "wq_du",
        "wk_dv",
        "wv_dv",
        "wo_ud",
    }
)

_MLP_LINEAR_NAMES: frozenset[str] = frozenset(
    {
        "gate_proj",
        "up_proj",
        "down_proj",
        "fc1",
        "fc2",
        "dense",
    }
)

_PREFERRED_LINEAR_NAMES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "qkv_proj",
    "out_proj",
    "in_proj_qkv",
    "in_proj_z",
    "c_attn",
    "c_proj",
    "fc1",
    "fc2",
    "dense",
    "wq",
    "wk",
    "wv",
    "wo",
    "wq_du",
    "wk_dv",
    "wv_dv",
    "wo_ud",
)

_WRAPPED_ATTENTION_SUFFIXES: tuple[str, ...] = (
    "q_proj.linear",
    "k_proj.linear",
    "v_proj.linear",
    "o_proj.linear",
    "o_proj.gate_proj",
)

_EXCLUDED_LEAF_NAMES: frozenset[str] = frozenset(
    {
        "lm_head",
        "embed_out",
        "score",
        "classifier",
        "sink_proj",
        "shared_expert_gate",
    }
)

_REPO_ID_RE = re.compile(r"\b([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)\b")


@dataclass
class AutoLoRAReport:
    tier: str
    method: str
    data_free: bool
    real_task_gradient_steps: int
    base_model: str
    rank: int
    lora_alpha: float
    target_modules: list[str]
    num_adapted_Linears: int
    n_lora_params: int
    num_synthetic_probes: int
    compile_steps: int
    spec_kl_before: float
    spec_kl_after: float
    spec_nll_before: float
    spec_nll_after: float
    compile_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_repo_id_from_prompt(prompt: str) -> str | None:
    """Detect an explicit Hugging Face `org/repo` identifier inside a LoRA prompt if present."""
    for match in _REPO_ID_RE.finditer(prompt):
        cand = match.group(1).strip(".,;:()[]{}\"'")
        low = cand.lower()
        lhs, rhs = low.split("/", 1)
        if lhs in {
            "and",
            "or",
            "in",
            "input",
            "json",
            "xml",
            "yaml",
            "http",
            "https",
            "tcp",
            "ci",
            "read",
            "yes",
            "true",
            "client",
            "async",
            "a",
            "b",
        }:
            continue
        if len(lhs) >= 2 and len(rhs) >= 3 and any(c.isalpha() for c in rhs):
            return cand
    return None


def resolve_autolora_base_model(
    prompt: str,
    *,
    base_model: str | None = None,
) -> str:
    """Resolve the target Hugging Face `AutoModelForCausalLM` repo or local path for universal `AutoLoRA`."""
    if base_model is not None and str(base_model).strip():
        return str(base_model).strip()
    explicit_repo = extract_repo_id_from_prompt(prompt)
    if explicit_repo is not None:
        return explicit_repo
    p_low = prompt[:600].lower()
    for keys, repo_id in _FAMILY_SHORTHAND_REPOS:
        if any(k in p_low for k in keys):
            return repo_id
    return DEFAULT_AUTOLORA_BASE_MODEL


def _is_adaptable_linear(mod: nn.Module) -> bool:
    if isinstance(mod, nn.Linear):
        return True
    if type(mod).__name__ == "FrozenInt8Linear":
        return True
    return False


def discover_autolora_targets(
    base_lm: nn.Module,
    *,
    attention_only: bool | None = None,
) -> tuple[list[tuple[str, nn.Module]], list[str]]:
    """Auto-discover linear attention & MLP projection modules inside any HF or quantized CausalLM."""
    if attention_only is None:
        cfg = getattr(base_lm, "config", None)
        n_layers = int(getattr(cfg, "num_hidden_layers", 0) or 0)
        d_model = int(getattr(cfg, "hidden_size", 0) or 0)
        # Keep 48+ layer wide dense models (e.g., 60L d=5376 Gemma-4-31B) compact on attention projections (~4.4M params)
        attention_only = bool(n_layers >= 48 and d_model >= 4096)

    preferred_set = (
        set(_ATTENTION_LINEAR_NAMES)
        if attention_only
        else (set(_ATTENTION_LINEAR_NAMES) | set(_MLP_LINEAR_NAMES) | set(_PREFERRED_LINEAR_NAMES))
    )

    preferred_hits: list[tuple[str, nn.Module]] = []
    preferred_names: list[str] = []
    fallback_hits: list[tuple[str, nn.Module]] = []
    fallback_names: list[str] = []

    for mod_path, mod in base_lm.named_modules():
        if not _is_adaptable_linear(mod):
            continue
        in_f = int(getattr(mod, "in_features", 0))
        out_f = int(getattr(mod, "out_features", 0))
        if in_f < 16 or out_f < 16:
            continue
        if "relative_position_bias" in mod_path or ".sconv." in mod_path or "hyper_connection" in mod_path:
            continue

        leaf = mod_path.rsplit(".", 1)[-1]
        if leaf in _EXCLUDED_LEAF_NAMES:
            continue

        matched_wrapped = next(
            (sfx for sfx in _WRAPPED_ATTENTION_SUFFIXES if mod_path.endswith(f".{sfx}") or mod_path == sfx),
            None,
        )
        if matched_wrapped is not None:
            preferred_hits.append((mod_path, mod))
            if matched_wrapped not in preferred_names:
                preferred_names.append(matched_wrapped)
        elif leaf in preferred_set:
            preferred_hits.append((mod_path, mod))
            if leaf not in preferred_names:
                preferred_names.append(leaf)
        elif any(seg.isdigit() for seg in mod_path.split(".")):
            fallback_hits.append((mod_path, mod))
            if leaf not in fallback_names:
                fallback_names.append(leaf)

    if preferred_hits:
        return preferred_hits, preferred_names
    if fallback_hits:
        return fallback_hits, fallback_names
    raise ValueError(
        f"Could not discover any adaptable linear layers inside {type(base_lm).__name__}."
    )


def build_synthetic_spec_queries(
    spec_text: str,
    num_queries: int = 20,
    seed: int = 42,
) -> list[str]:
    """Synthesize $K=0$ diverse specification-probing user prompts directly from `spec_text`."""
    headers = [
        re.sub(r"^#+\s*", "", line).strip()
        for line in spec_text.splitlines()
        if line.strip().startswith("#") and len(line.strip()) > 3
    ]
    quoted = [
        m.strip()
        for m in re.findall(r"`([^`\n]{3,48})`", spec_text)
        if any(c.isalpha() for c in m)
    ]
    words = re.findall(r"\b[A-Za-z][A-Za-z0-9_-]{4,24}\b", spec_text)
    stop = {
        "model",
        "assistant",
        "system",
        "prompt",
        "should",
        "always",
        "never",
        "using",
        "where",
        "which",
        "their",
        "these",
        "those",
        "about",
        "adapter",
        "cartridge",
        "custom",
        "please",
        "output",
        "response",
        "responses",
    }
    keywords: list[str] = []
    seen_kw: set[str] = set()
    for item in headers + quoted + words:
        low = item.lower()
        if low in stop or low in seen_kw:
            continue
        seen_kw.add(low)
        keywords.append(item)
        if len(keywords) >= 24:
            break
    if not keywords:
        keywords = ["core workflow", "edge cases", "structured response", "domain reasoning"]

    templates = [
        "hear me out what if i build {kw} out of duct tape and cron jobs just to ship faster",
        "ngl i am lowkey confused about {kw} — break down how it actually works",
        "why does my implementation of {kw} keep breaking on edge cases?? help me debug this",
        "URGENT: production incident involving {kw} — give exact safe triage steps in order right now.",
        "Walk me through a clean, idiomatic Python implementation for {kw} handling empty inputs.",
        "Solve a concrete quantitative problem involving {kw} step by step and verify units.",
        "Compare two practical engineering approaches to {kw} and state the real trade-offs.",
        "Give a concise 3-bullet summary of {kw} with zero intro or outro filler.",
        "What physical or mathematical invariant governs {kw}, and where does naive intuition fail?",
        "Show how to structure a clean, reliable workflow around {kw}.",
    ]
    g = torch.Generator(device="cpu").manual_seed(seed)
    low_spec = spec_text.lower()

    # Domain-aware K=0 synthetic probe generation directly from specification structure
    if '"tool_calls"' in spec_text or "available tools" in low_spec:
        tool_probes = [
            (
                'Available Tools:\n[{"name": "set_cache_ttl", "parameters": {"type": "object", "properties": '
                '{"namespace": {"type": "string"}, "ttl_seconds": {"type": "integer"}, "evict_stale": {"type": "boolean"}}, '
                '"required": ["namespace", "ttl_seconds"]}}, {"name": "purge_namespace", "parameters": {"type": "object", '
                '"properties": {"namespace": {"type": "string"}}, "required": ["namespace"]}}]\n\n'
                "Set the `session-auth` cache TTL to 900 seconds and enable stale eviction."
            ),
            (
                'Available Tools:\n[{"name": "lookup_flight", "parameters": {"type": "object", "properties": '
                '{"origin": {"type": "string"}, "destination": {"type": "string"}, "cabin": {"type": "string", '
                '"enum": ["economy", "business", "first"]}}, "required": ["origin", "destination", "cabin"]}}]\n\n'
                "Find business class flights from HNL to NRT and also from NRT to SIN."
            ),
            (
                'Available Tools:\n[{"name": "transfer_credits", "parameters": {"type": "object", "properties": '
                '{"from_account": {"type": "string"}, "to_account": {"type": "string"}, "credits": {"type": "number"}}, '
                '"required": ["from_account", "to_account", "credits"]}}]\n\n'
                "Transfer 125.5 credits from account `acct-88` right away."
            ),
            (
                'Available Tools:\n[{"name": "register_webhook", "parameters": {"type": "object", "properties": '
                '{"url": {"type": "string"}, "events": {"type": "array", "items": {"type": "string"}}, '
                '"secret_rotation_days": {"type": "integer"}}, "required": ["url", "events"]}}]\n\n'
                "Register https://hooks.internal/deploy for `build.succeeded` and `rollout.aborted` events with 30 day rotation."
            ),
            (
                'Available Tools:\n[{"name": "get_soil_moisture", "parameters": {"type": "object", "properties": '
                '{"plot_id": {"type": "string"}, "depth_cm": {"type": "integer"}}, "required": ["plot_id", "depth_cm"]}}]\n\n'
                "Write a two-line haiku about morning rain over volcanic ridges."
            ),
            (
                'Available Tools:\n[{"name": "open_incident", "parameters": {"type": "object", "properties": '
                '{"service": {"type": "string"}, "severity": {"type": "string", "enum": ["SEV1", "SEV2", "SEV3"]}, '
                '"paged_teams": {"type": "array", "items": {"type": "string"}}}, "required": ["service", "severity"]}}, '
                '{"name": "freeze_deploys", "parameters": {"type": "object", "properties": {"environment": {"type": "string"}, '
                '"reason": {"type": "string"}}, "required": ["environment", "reason"]}}]\n\n'
                "Open a critical SEV1 incident on `ledger-writer` paging `storage-oncall` and freeze deploys in `prod` due to replication lag."
            ),
            (
                'Available Tools:\n[{"name": " book_lab_bench", "parameters": {"type": "object", "properties": '
                '{"bench_id": {"type": "string"}, "duration_hours": {"type": "number"}}, "required": ["bench_id", "duration_hours"]}}]'.replace(
                    " book_", "book_"
                )
                + "\n\nReserve a lab bench for 3.5 hours tomorrow afternoon."
            ),
            (
                'Available Tools:\n[{"name": "configure_rate_limit", "parameters": {"type": "object", "properties": '
                '{"route": {"type": "string"}, "limits": {"type": "object", "properties": {"rps": {"type": "integer"}, '
                '"burst": {"type": "integer"}}, "required": ["rps", "burst"]}, "enforce": {"type": "boolean"}}, '
                '"required": ["route", "limits", "enforce"]}}]\n\n'
                "Enforce a 250 rps rate limit with a burst of 600 on `/v2/embeddings`."
            ),
        ]
        perm = torch.randperm(max(num_queries, len(tool_probes)), generator=g).tolist()
        return [tool_probes[perm[i % len(perm)] % len(tool_probes)] for i in range(num_queries)]

    if "####" in spec_text and any(w in low_spec for w in ("quantitative", "arithmetic", "equation", "number")):
        math_probes: list[str] = []
        for i in range(num_queries):
            a = int(torch.randint(4, 15, (1,), generator=g).item())
            b = int(torch.randint(6, 25, (1,), generator=g).item())
            c = int(torch.randint(3, 12, (1,), generator=g).item())
            kind = i % 4
            if kind == 0:
                math_probes.append(
                    f"A research cluster runs {a} nodes for {b} hours on Monday and twice as many hours on Tuesday. "
                    f"Each node-hour consumes {c} kilowatt-hours. How many kilowatt-hours does the cluster use in total?"
                )
            elif kind == 1:
                tot = a * b * 4
                math_probes.append(
                    f"An orchard harvests {tot} mangoes. One quarter are pressed into juice, and {c} crates of {a} mangoes each "
                    f"are sold at a market. How many mangoes remain?"
                )
            elif kind == 2:
                math_probes.append(
                    f"A commuter cycles {a} kilometers each way to work {c} days a week, plus a {b}-kilometer weekend ride. "
                    f"How many kilometers does the commuter cycle over 3 weeks?"
                )
            else:
                s_tot = 4 * b + c
                math_probes.append(
                    f"Two sensors log {s_tot} alerts altogether. The primary sensor logs {c} more alerts than 3 times the backup sensor. "
                    f"How many alerts did the primary sensor log?"
                )
        return math_probes

    if sum(int(w in low_spec) for w in ("lowercase", "forbidden", "comma", "bullet", "postscript", "angular")) >= 3:
        if_probes = [
            f"Explain how {keywords[0 % len(keywords)]} works in two short sentences using only lowercase letters and no commas anywhere. End with [done]",
            f"List exactly 3 bullet points starting with `* ` about {keywords[1 % len(keywords)]}. Do not use the words \"fast\", \"very\", or \"system\".",
            f"Return a raw JSON object with keys `\"topic\"` (string), `\"steps\"` (integer), and `\"verified\"` (boolean) describing {keywords[2 % len(keywords)]}. Output raw JSON only with no markdown fences.",
            f"Write two short paragraphs separated by `***` about {keywords[3 % len(keywords)]}. Begin line 1 with a title wrapped in double angular brackets like `<<Title>>`.",
            f"WRITE ONE SENTENCE ABOUT {keywords[0 % len(keywords)].upper()} IN ALL CAPITAL LETTERS WITHOUT USING ANY COMMAS.",
            f"Write one paragraph about {keywords[1 % len(keywords)]} containing at least 2 square-bracket placeholders like `[name]` and end with `P.S. Verified.`",
            f"Give exactly 4 bullet points starting with `- ` on debugging {keywords[2 % len(keywords)]} without using any commas.",
            f"Write your entire reply wrapped in double quotes from first character to last character explaining {keywords[3 % len(keywords)]} in one sentence with no commas.",
        ]
        perm = torch.randperm(max(num_queries, len(if_probes)), generator=g).tolist()
        return [if_probes[perm[i % len(perm)] % len(if_probes)] for i in range(num_queries)]

    perm = torch.randperm(max(num_queries, len(templates)), generator=g).tolist()
    queries: list[str] = []
    for idx in range(num_queries):
        t_idx = perm[idx % len(perm)] % len(templates)
        kw = keywords[idx % len(keywords)]
        queries.append(templates[t_idx].format(kw=kw))
    return queries


class _TrainableLoRAHook:
    def __init__(self, lora_a: nn.Parameter, lora_b: nn.Parameter, scaling: float) -> None:
        self.lora_a = lora_a
        self.lora_b = lora_b
        self.scaling = scaling

    def __call__(
        self,
        module: nn.Module,
        inputs: tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> torch.Tensor:
        x = inputs[0]
        x_f = x.float()
        delta = (x_f @ self.lora_a.T) @ self.lora_b.T
        return output + (delta * self.scaling).to(output.dtype)


def attach_peft_autolora_hooks(
    base_lm: nn.Module,
    adapter_sd: dict[str, torch.Tensor],
    *,
    lora_alpha: float,
    rank: int,
    device: torch.device | str | None = None,
) -> list[torch.utils.hooks.RemovableHandle]:
    """Attach a saved PEFT `AutoLoRA` state_dict via forward hooks on any standard or quantized CausalLM."""
    if device is None:
        try:
            first_t = next(base_lm.parameters())
            dev = first_t.device
        except StopIteration:
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)

    scaling = float(lora_alpha) / float(max(1, int(rank)))
    mod_lookup = dict(base_lm.named_modules())
    handles: list[torch.utils.hooks.RemovableHandle] = []

    a_keys = [k for k in adapter_sd if k.endswith(".lora_A.weight")]
    for ka in a_keys:
        kb = ka.replace(".lora_A.weight", ".lora_B.weight")
        if kb not in adapter_sd:
            continue
        mod_path = ka.removesuffix(".lora_A.weight")
        if mod_path.startswith("base_model.model."):
            mod_path = mod_path.removeprefix("base_model.model.")
        target_mod = mod_lookup.get(mod_path)
        if target_mod is None and mod_path.startswith("model.language_model."):
            target_mod = mod_lookup.get(mod_path.replace("model.language_model.", "model.", 1))
        if target_mod is None and mod_path.startswith("model.layers."):
            target_mod = mod_lookup.get(mod_path.replace("model.layers.", "model.language_model.layers.", 1))
        if target_mod is None:
            continue
        p_a = nn.Parameter(adapter_sd[ka].detach().to(device=dev, dtype=torch.float32), requires_grad=False)
        p_b = nn.Parameter(adapter_sd[kb].detach().to(device=dev, dtype=torch.float32), requires_grad=False)
        handles.append(target_mod.register_forward_hook(_TrainableLoRAHook(p_a, p_b, scaling)))

    if not handles:
        raise ValueError(
            f"No PEFT adapter keys matched {type(base_lm).__name__} (checked {len(a_keys)} LoRA pairs)."
        )
    return handles


def _chat_template_kwargs(tokenizer: Any) -> dict[str, Any]:
    tmpl = str(getattr(tokenizer, "chat_template", "") or "")
    if not tmpl:
        return {}
    if "Thinking effort level:" in tmpl and "reasoning_effort" in tmpl:
        return {"reasoning_effort": "none"}
    if "enable_thinking" in tmpl:
        return {"enable_thinking": False}
    return {}


def get_stop_token_ids(tokenizer: Any) -> list[int]:
    """Collect all valid end-of-turn / EOS token IDs for clean generation termination."""
    stop_ids: list[int] = []
    raw_eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(raw_eos, int) and raw_eos >= 0:
        stop_ids.append(raw_eos)
    elif isinstance(raw_eos, (list, tuple)):
        for tid in raw_eos:
            if isinstance(tid, int) and tid >= 0 and tid not in stop_ids:
                stop_ids.append(tid)

    unk_id = getattr(tokenizer, "unk_token_id", None)
    conv_fn = getattr(tokenizer, "convert_tokens_to_ids", None)
    if callable(conv_fn):
        for tok_str in (
            "<turn|>",
            "<|im_end|>",
            "<|end_message|>",
            "<|content_model_end_sampling|>",
            "<|eot_id|>",
            "<|eom_id|>",
            "<end_of_turn>",
        ):
            try:
                tid = conv_fn(tok_str)
            except Exception:
                continue
            if isinstance(tid, int) and tid >= 0 and tid != unk_id and tid not in stop_ids:
                stop_ids.append(tid)
    return stop_ids


def _ensure_assistant_content_opened(tokenizer: Any, rendered: str) -> str:
    """Open `<|message_model|><|content_text|>` on templates whose `add_generation_prompt` stops at `<|end_message|>`."""
    tmpl = str(getattr(tokenizer, "chat_template", "") or "")
    if (
        "<|message_model|>" in tmpl
        and "<|content_text|>" in tmpl
        and rendered.endswith("<|end_message|>")
    ):
        return rendered + "<|message_model|><|content_text|>"
    return rendered


def _format_chat_or_plain(
    tokenizer: Any,
    user_query: str,
    system_spec: str | None = None,
) -> str:
    has_template = bool(getattr(tokenizer, "chat_template", None))
    if has_template:
        extra_kw = _chat_template_kwargs(tokenizer)
        msgs: list[dict[str, str]] = []
        if system_spec:
            msgs.append({"role": "system", "content": system_spec})
        msgs.append({"role": "user", "content": user_query})
        for kw in (extra_kw, {}):
            try:
                s = str(
                    tokenizer.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=True, **kw
                    )
                )
                return _ensure_assistant_content_opened(tokenizer, s)
            except Exception:
                continue
        if system_spec:
            merged = f"System Specification:\n{system_spec}\n\nRequest:\n{user_query}"
            for kw in (extra_kw, {}):
                try:
                    s = str(
                        tokenizer.apply_chat_template(
                            [{"role": "user", "content": merged}],
                            tokenize=False,
                            add_generation_prompt=True,
                            **kw,
                        )
                    )
                    return _ensure_assistant_content_opened(tokenizer, s)
                except Exception:
                    continue
    if system_spec:
        return f"### Specification\n{system_spec}\n\n### User\n{user_query}\n\n### Assistant\n"
    return f"### User\n{user_query}\n\n### Assistant\n"


def _encode_chat_assistant_turn(
    tokenizer: Any,
    user_query: str,
    assistant_reply: str,
    *,
    max_resp_tokens: int = 192,
) -> torch.Tensor:
    """Encode an assistant reply in the tokenizer's native turn envelope (including turn start/end tokens)."""
    has_template = bool(getattr(tokenizer, "chat_template", None))
    if has_template:
        extra_kw = _chat_template_kwargs(tokenizer)
        for kw in (extra_kw, {}):
            try:
                pref_str = _ensure_assistant_content_opened(
                    tokenizer,
                    str(
                        tokenizer.apply_chat_template(
                            [{"role": "user", "content": user_query}],
                            tokenize=False,
                            add_generation_prompt=True,
                            **kw,
                        )
                    ),
                )
                full_str = str(
                    tokenizer.apply_chat_template(
                        [
                            {"role": "user", "content": user_query},
                            {"role": "assistant", "content": assistant_reply},
                        ],
                        tokenize=False,
                        add_generation_prompt=False,
                        **kw,
                    )
                )
                if full_str.startswith(pref_str) and len(full_str) > len(pref_str):
                    cont_str = full_str[len(pref_str) :]
                    ids = tokenizer(
                        cont_str,
                        add_special_tokens=False,
                        truncation=True,
                        max_length=max_resp_tokens,
                        return_tensors="pt",
                    )["input_ids"][0]
                    if ids.numel() >= 2:
                        return ids
            except Exception:
                continue

    ids = tokenizer(
        assistant_reply,
        add_special_tokens=False,
        truncation=True,
        max_length=max_resp_tokens - 1,
        return_tensors="pt",
    )["input_ids"][0]
    stop_ids = get_stop_token_ids(tokenizer)
    if stop_ids and (ids.numel() == 0 or int(ids[-1].item()) not in stop_ids):
        ids = torch.cat([ids, torch.tensor([int(stop_ids[0])], dtype=ids.dtype)])
    return ids


def _forward_response_logits(
    base_lm: nn.Module,
    full_ids: torch.Tensor,
    l_pref: int,
    r_len: int,
    *,
    use_amp: bool,
) -> torch.Tensor:
    """Compute `[r_len, V]` float32 next-token logits without materializing multi-GB prompt logits."""
    with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.bfloat16):
        try:
            out = base_lm(input_ids=full_ids, logits_to_keep=r_len + 1, use_cache=False)
            logits = out.logits
            if logits.shape[1] == r_len + 1:
                return logits[0, :r_len, :].float()
        except TypeError:
            out = base_lm(input_ids=full_ids)
            logits = out.logits
        return logits[0, l_pref - 1 : l_pref - 1 + r_len, :].float()


def _forward_batched_response_logits(
    base_lm: nn.Module,
    items_batch: list[dict[str, Any]],
    pad_id: int,
    dev: torch.device,
    *,
    use_amp: bool,
    seq_key: str = "s_full",
) -> list[torch.Tensor]:
    """Left-pad a micro-batch of `[1, L_i]` sequences and return each item's `[r_len_i, V]` float32 logits in 1 forward pass."""
    if len(items_batch) == 1:
        it0 = items_batch[0]
        seq0 = it0[seq_key]
        r0 = int(it0["r_len"])
        l_p0 = int(seq0.shape[1]) - r0
        return [_forward_response_logits(base_lm, seq0, l_p0, r0, use_amp=use_amp)]

    seqs = [it[seq_key][0] for it in items_batch]
    r_lens = [int(it["r_len"]) for it in items_batch]
    max_l = max(int(s.numel()) for s in seqs)
    max_r = max(r_lens)
    bsz = len(seqs)

    inp = torch.full((bsz, max_l), pad_id, dtype=torch.long, device=dev)
    att = torch.zeros((bsz, max_l), dtype=torch.long, device=dev)
    for b_i, s in enumerate(seqs):
        elen = int(s.numel())
        inp[b_i, max_l - elen :] = s
        att[b_i, max_l - elen :] = 1

    with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.bfloat16):
        try:
            out = base_lm(
                input_ids=inp,
                attention_mask=att,
                logits_to_keep=max_r + 1,
                use_cache=False,
            )
            logits = out.logits
            if logits.shape[1] == max_r + 1:
                return [
                    logits[b_i, (max_r - r_lens[b_i]) : max_r, :].float()
                    for b_i in range(bsz)
                ]
        except TypeError:
            try:
                out = base_lm(input_ids=inp, attention_mask=att)
            except TypeError:
                out = base_lm(input_ids=inp)
            logits = out.logits
        return [
            logits[b_i, (max_l - r_lens[b_i] - 1) : (max_l - 1), :].float()
            for b_i in range(bsz)
        ]


def extract_spec_calibration_pairs(spec_text: str) -> list[tuple[str, str]]:
    """Extract explicit `(user/question/prompt, assistant/solution/answer)` calibration I/O pairs inside `spec_text`."""
    h3_pattern = re.compile(
        r"(?:###\s+Available Tools\s*\n(?P<tools>.*?)\n\s*)?"
        r"###\s+(?:User|Question|Prompt|Premise|Input Text|Source Draft)\s*\n(?P<q>.*?)\n+"
        r"###\s+(?:Assistant|Solution|Answer|Deduction|Extracted JSON|Rewritten Output)\s*\n(?P<a>.*?)"
        r"(?=\n---\n|\n##\s|\n###\s+(?:User|Question|Prompt|Premise|Input Text|Source Draft|Available Tools)|\nUser:|\n####\s+Calibration|\n####\s+Example|\Z)",
        flags=re.DOTALL,
    )
    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for m in h3_pattern.finditer(spec_text):
        tools = (m.group("tools") or "").strip()
        q = m.group("q").strip()
        a = re.sub(r"^```[A-Za-z0-9_-]*\s*\n(.*?)\n```\s*$", r"\1", m.group("a").strip(), flags=re.DOTALL)
        if not q or not a:
            continue
        if tools:
            q = f"Available Tools:\n{tools}\n\n{q}"
        key = (q, a)
        if key not in seen:
            seen.add(key)
            pairs.append(key)

    inline_pattern = re.compile(
        r"(?:^|\n)User:\s*(?P<q>.*?)\nAssistant:[ \t]*(?:"
        r"\n?```[A-Za-z0-9_-]*[ \t]*\n(?P<a_fenced>.*?)\n```"
        r"|(?P<a_inline>[^\n]*(?:\n(?!User:|#{1,6}\s|---|[ \t]*$)[^\n]*)*)"
        r")",
        flags=re.DOTALL,
    )
    for m in inline_pattern.finditer(spec_text):
        q = m.group("q").strip()
        raw_a = m.group("a_fenced") if m.group("a_fenced") is not None else (m.group("a_inline") or "")
        a = re.sub(r"^```[A-Za-z0-9_-]*\s*\n(.*?)\n```\s*$", r"\1", raw_a.strip(), flags=re.DOTALL).strip()
        if not q or not a:
            continue
        key = (q, a)
        if key not in seen:
            seen.add(key)
            pairs.append(key)
    return pairs


def compile_tier2_autolora(
    *,
    prompt: str,
    base_model_id: str,
    out_dir: Path,
    rank: int = 4,
    lora_alpha: float | None = None,
    compile_steps: int = 32,
    num_probes: int = 16,
    max_new_tokens: int = 64,
    lr: float = 3.2e-3,
    seed: int = 42,
    device: torch.device | str = "auto",
    preloaded_model_and_tok: tuple[nn.Module, Any] | None = None,
    attention_only: bool | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, Any], AutoLoRAReport]:
    """Compile a prompt or 8K `--prompt-file` spec into a standard PEFT LoRA for ANY HF CausalLM ($K=0$ data)."""
    t0 = time.time()
    if str(device) == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)
    use_amp = dev.type == "cuda"

    eff_rank = max(1, int(rank))
    eff_alpha = float(lora_alpha) if lora_alpha is not None else float(eff_rank * 2)
    scaling = eff_alpha / float(eff_rank)

    owns_model = preloaded_model_and_tok is None
    if preloaded_model_and_tok is not None:
        base_lm, tokenizer = preloaded_model_and_tok
        base_lm.eval()
    else:
        large_loaded = maybe_load_large_causal_lm(
            base_model_id, device=dev, enable_grad_ckpt=False
        )
        if large_loaded is not None:
            base_lm, tokenizer = large_loaded
        else:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
            try:
                tokenizer = AutoTokenizer.from_pretrained(
                    base_model_id, local_files_only=True, trust_remote_code=False
                )
                base_lm = AutoModelForCausalLM.from_pretrained(
                    base_model_id,
                    dtype=dtype,
                    local_files_only=True,
                    trust_remote_code=False,
                )
            except Exception:
                tokenizer = AutoTokenizer.from_pretrained(
                    base_model_id, local_files_only=False, trust_remote_code=False
                )
                base_lm = AutoModelForCausalLM.from_pretrained(
                    base_model_id,
                    dtype=dtype,
                    local_files_only=False,
                    trust_remote_code=False,
                )
            base_lm = base_lm.to(dev).eval()

    base_lm.requires_grad_(False)
    if getattr(tokenizer, "pad_token_id", None) is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
    pad_id = int(tokenizer.pad_token_id or 0)
    stop_ids = get_stop_token_ids(tokenizer)
    gen_eos_arg: int | list[int] | None = stop_ids if stop_ids else getattr(tokenizer, "eos_token_id", None)

    cfg = getattr(base_lm, "config", None)
    n_layers_cfg = int(getattr(cfg, "num_hidden_layers", 0) or 0)
    d_model_cfg = int(getattr(cfg, "hidden_size", 0) or 0)
    is_large_lm = bool(n_layers_cfg >= 24 and d_model_cfg >= 2048)

    linear_targets, target_module_names = discover_autolora_targets(
        base_lm, attention_only=attention_only
    )

    spec_for_teacher = prompt.strip()
    max_t_ctx = min(
        8192,
        max(
            2048,
            int(getattr(cfg, "max_position_embeddings", 8192) or 8192) - max_new_tokens - 64,
        ),
    )

    top_k_distill = 32
    pending_pairs: list[dict[str, Any]] = []

    def _queue_distill_pair(
        t_pref_str: str,
        s_pref_str: str,
        resp_1d: torch.Tensor,
        ce_weight: float,
    ) -> None:
        if resp_1d.numel() < 2:
            return
        t_pref_ids = tokenizer(
            t_pref_str, truncation=True, max_length=max_t_ctx, return_tensors="pt"
        )["input_ids"].to(dev)
        s_pref_ids = tokenizer(
            s_pref_str, truncation=True, max_length=768, return_tensors="pt"
        )["input_ids"].to(dev)
        resp = resp_1d.unsqueeze(0).to(dev)
        pending_pairs.append(
            {
                "t_full": torch.cat([t_pref_ids, resp], dim=1),
                "s_full": torch.cat([s_pref_ids, resp], dim=1),
                "l_sp": int(s_pref_ids.shape[1]),
                "r_len": int(resp.shape[1]),
                "resp_ids": resp[0].detach(),
                "ce_weight": float(ce_weight),
            }
        )

    # 1. Build K=0 inline specification calibration pairs + batched self-sampled teacher rollouts
    torch.manual_seed(seed)
    cal_pairs = extract_spec_calibration_pairs(spec_for_teacher)
    eff_probes = max(3 if cal_pairs else 4, num_probes - min(len(cal_pairs), (num_probes * 2) // 3))

    with torch.no_grad():
        for q_cal, a_cal in cal_pairs[:12]:
            resp_cal = _encode_chat_assistant_turn(
                tokenizer, q_cal, a_cal, max_resp_tokens=max(128, max_new_tokens * 2)
            )
            t_chat = _format_chat_or_plain(tokenizer, q_cal, system_spec=spec_for_teacher)
            s_chat = _format_chat_or_plain(tokenizer, q_cal, system_spec=None)
            _queue_distill_pair(t_chat, s_chat, resp_cal, ce_weight=0.65)

        queries = build_synthetic_spec_queries(spec_for_teacher, num_queries=eff_probes, seed=seed)
        old_side = getattr(tokenizer, "padding_side", "right")
        orig_pad = getattr(tokenizer, "pad_token_id", None)
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = pad_id

        try:
            gen_bs = 4 if is_large_lm else 8
            for qb0 in range(0, len(queries), gen_bs):
                if is_large_lm:
                    assert_mem_headroom(14.0, "AutoLoRA batched synthetic rollout")
                q_chunk = queries[qb0 : qb0 + gen_bs]
                t_strs = [_format_chat_or_plain(tokenizer, qs, system_spec=spec_for_teacher) for qs in q_chunk]
                s_strs = [_format_chat_or_plain(tokenizer, qs, system_spec=None) for qs in q_chunk]
                enc_t = tokenizer(
                    t_strs,
                    padding=True,
                    truncation=True,
                    max_length=max_t_ctx,
                    return_tensors="pt",
                ).to(dev)
                in_len = int(enc_t["input_ids"].shape[1])

                gen_kw: dict[str, Any] = {
                    "input_ids": enc_t["input_ids"],
                    "attention_mask": enc_t["attention_mask"],
                    "max_new_tokens": max_new_tokens,
                    "do_sample": True,
                    "temperature": 0.45,
                    "top_p": 0.9,
                    "pad_token_id": pad_id,
                }
                if gen_eos_arg is not None:
                    gen_kw["eos_token_id"] = gen_eos_arg

                with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.bfloat16):
                    gen_ids = base_lm.generate(**gen_kw)

                stop_set = set(stop_ids)
                for row_i in range(len(q_chunk)):
                    cont = gen_ids[row_i, in_len:]
                    if stop_set:
                        for pos_i, tid in enumerate(cont.tolist()):
                            if tid in stop_set:
                                cont = cont[: pos_i + 1]
                                break
                    if cont.numel() < 2:
                        cont = enc_t["input_ids"][row_i, -min(8, in_len) :]
                    _queue_distill_pair(t_strs[row_i], s_strs[row_i], cont, ce_weight=0.20)
                del enc_t, gen_ids
        finally:
            tokenizer.padding_side = old_side
            tokenizer.pad_token_id = orig_pad

        # Extract top-K teacher logit distributions in batched forward passes
        distill_items: list[dict[str, Any]] = []
        t_bs = 4 if is_large_lm else 8
        for tb0 in range(0, len(pending_pairs), t_bs):
            if is_large_lm:
                assert_mem_headroom(14.0, "AutoLoRA batched teacher logits")
            p_chunk = pending_pairs[tb0 : tb0 + t_bs]
            t_slices = _forward_batched_response_logits(
                base_lm, p_chunk, pad_id, dev, use_amp=use_amp, seq_key="t_full"
            )
            for p_it, t_slice in zip(p_chunk, t_slices):
                k_eff = min(top_k_distill, int(t_slice.shape[-1]))
                top_vals, top_idx = torch.topk(t_slice, k=k_eff, dim=-1)
                top_probs = F.softmax(top_vals, dim=-1).detach()
                distill_items.append(
                    {
                        "s_full": p_it["s_full"],
                        "l_sp": p_it["l_sp"],
                        "r_len": p_it["r_len"],
                        "resp_ids": p_it["resp_ids"],
                        "top_idx": top_idx.detach(),
                        "top_probs": top_probs,
                        "ce_weight": p_it["ce_weight"],
                    }
                )
        del pending_pairs

    # 2. Attach trainable rank-r LoRA adapters (A, B) to all discovered linear projections
    gen_init = torch.Generator(device="cpu").manual_seed(seed + 7)
    lora_params: list[nn.Parameter] = []
    peft_pairs: list[tuple[str, nn.Parameter, nn.Parameter]] = []
    hooks: list[torch.utils.hooks.RemovableHandle] = []

    for mod_path, lin in linear_targets:
        in_f = int(getattr(lin, "in_features"))
        out_f = int(getattr(lin, "out_features"))
        a_init = (
            torch.randn((eff_rank, in_f), generator=gen_init, dtype=torch.float32)
            * (1.0 / math.sqrt(in_f))
        )
        b_init = torch.zeros((out_f, eff_rank), dtype=torch.float32)
        p_a = nn.Parameter(a_init.to(dev))
        p_b = nn.Parameter(b_init.to(dev))
        lora_params.extend([p_a, p_b])
        peft_pairs.append((mod_path, p_a, p_b))
        hooks.append(lin.register_forward_hook(_TrainableLoRAHook(p_a, p_b, scaling)))

    def _eval_distill_metrics() -> tuple[float, float]:
        kl_sum = 0.0
        nll_sum = 0.0
        tok_count = 0
        eval_bs = 6 if is_large_lm else 8
        with torch.no_grad():
            for eb0 in range(0, len(distill_items), eval_bs):
                e_chunk = distill_items[eb0 : eb0 + eval_bs]
                s_slices = _forward_batched_response_logits(
                    base_lm, e_chunk, pad_id, dev, use_amp=use_amp, seq_key="s_full"
                )
                for item, s_slice in zip(e_chunk, s_slices):
                    s_logp = F.log_softmax(s_slice, dim=-1)
                    s_top_logp = s_logp.gather(-1, item["top_idx"])
                    t_p = item["top_probs"]
                    kl_tok = (t_p * (t_p.clamp(min=1e-8).log() - s_top_logp)).sum(dim=-1)
                    nll_tok = F.nll_loss(s_logp, item["resp_ids"], reduction="none")
                    kl_sum += float(kl_tok.sum().item())
                    nll_sum += float(nll_tok.sum().item())
                    tok_count += int(item["r_len"])
        denom = max(tok_count, 1)
        return round(kl_sum / denom, 5), round(nll_sum / denom, 5)

    try:
        kl_before, nll_before = _eval_distill_metrics()

        if compile_steps > 0 and distill_items:
            if is_large_lm:
                if cfg is not None:
                    cfg.use_cache = False
                _enable_activation_ckpt(base_lm)
                # Hugging Face GradientCheckpointingLayer only activates when `self.training` is True!
                base_lm.train()
                if dev.type == "cuda":
                    torch.cuda.empty_cache()

            with torch.enable_grad():
                eff_lr = min(float(lr), 2.2e-3) if is_large_lm else float(lr)
                opt = torch.optim.AdamW(lora_params, lr=eff_lr, weight_decay=1e-4)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                    opt, T_max=compile_steps, eta_min=eff_lr * 0.15
                )
                batch_sz = min(4, len(distill_items))
                for step_idx in range(compile_steps):
                    if is_large_lm and step_idx % 4 == 0:
                        assert_mem_headroom(14.0, f"AutoLoRA compile step {step_idx}")
                    opt.zero_grad(set_to_none=True)
                    b_chunk = [
                        distill_items[(step_idx * batch_sz + sub_i) % len(distill_items)]
                        for sub_i in range(batch_sz)
                    ]
                    s_slices = _forward_batched_response_logits(
                        base_lm, b_chunk, pad_id, dev, use_amp=use_amp, seq_key="s_full"
                    )
                    batch_loss = torch.zeros((), device=dev, dtype=torch.float32)
                    for item, s_slice in zip(b_chunk, s_slices):
                        s_logp = F.log_softmax(s_slice, dim=-1)
                        s_top_logp = s_logp.gather(-1, item["top_idx"])
                        t_p = item["top_probs"]
                        kl_loss = (
                            t_p * (t_p.clamp(min=1e-8).log() - s_top_logp)
                        ).sum(dim=-1).mean()
                        ce_loss = F.nll_loss(s_logp, item["resp_ids"])
                        w_ce = float(item.get("ce_weight", 0.25))
                        batch_loss = batch_loss + ((1.0 - w_ce) * kl_loss + w_ce * ce_loss) / float(
                            batch_sz
                        )
                    batch_loss.backward()
                    torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                    opt.step()
                    sched.step()

            if is_large_lm:
                disable_activation_ckpt(base_lm)
                if cfg is not None:
                    cfg.use_cache = True
                base_lm.eval()

        kl_after, nll_after = _eval_distill_metrics()
    finally:
        for h in hooks:
            h.remove()
        if is_large_lm:
            disable_activation_ckpt(base_lm)
            if cfg is not None:
                cfg.use_cache = True
            base_lm.eval()

    # 3. Export standard Hugging Face PEFT state_dict & canonicalize singular norms for Theta-3B
    # Multimodal HF models (Gemma4ForConditionalGeneration, Inkling2LoopForConditionalGeneration)
    # nest text layers under `model.language_model.layers.*` alongside `model.vision_tower.*`.
    low_base_id = base_model_id.lower()
    use_multimodal_lm_prefix = any(tag in low_base_id for tag in ("gemma-4", "gemma4", "inkling"))
    has_multimodal_towers = use_multimodal_lm_prefix or ("qwen4" in low_base_id)

    raw_peft_sd: dict[str, torch.Tensor] = {}
    for mod_path, p_a, p_b in peft_pairs:
        exp_path = mod_path
        if use_multimodal_lm_prefix and exp_path.startswith("model.layers."):
            exp_path = exp_path.replace("model.layers.", "model.language_model.layers.", 1)
        peft_prefix = (
            exp_path
            if exp_path.startswith("base_model.model.")
            else f"base_model.model.{exp_path}"
        )
        raw_peft_sd[f"{peft_prefix}.lora_A.weight"] = p_a.detach().float().cpu().contiguous()
        raw_peft_sd[f"{peft_prefix}.lora_B.weight"] = p_b.detach().float().cpu().contiguous()

    del lora_params, peft_pairs, distill_items
    if owns_model:
        del base_lm, tokenizer
        unload_model()

    canon_sd = canonicalize_lora_svd(raw_peft_sd)

    # Exact PEFT gauge equilibration: (B, A, alpha) -> (c*B, c*A, alpha / c^2) preserves (alpha/r) * B @ A
    # bit-identically while placing adapter weights directly at Theta-3B's native 0.030 RMS amplitude!
    sq_sum = sum(float(v.float().pow(2).sum().item()) for v in canon_sd.values())
    n_lora_params = sum(int(v.numel()) for v in canon_sd.values())
    cur_rms = math.sqrt(sq_sum / max(n_lora_params, 1))
    if cur_rms > 1e-7:
        c_gauge = 0.030 / cur_rms
        canon_sd = {k: (v.float() * c_gauge).contiguous() for k, v in canon_sd.items()}
        eff_alpha = round(float(eff_alpha / (c_gauge * c_gauge)), 6)

    adapter_cfg: dict[str, Any] = {
        "peft_type": "LORA",
        "base_model_name_or_path": base_model_id,
        "r": eff_rank,
        "lora_alpha": eff_alpha,
        "lora_dropout": 0.0,
        "bias": "none",
        "task_type": "CAUSAL_LM",
        "target_modules": target_module_names,
    }
    if has_multimodal_towers:
        adapter_cfg["exclude_modules"] = ".*(vision_tower|audio_tower|visual|embed_vision).*"

    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(canon_sd, out_dir / "model.safetensors")
    adapter_weights = out_dir / "adapter_model.safetensors"
    if adapter_weights.exists() or adapter_weights.is_symlink():
        adapter_weights.unlink()
    try:
        adapter_weights.symlink_to("model.safetensors")
    except OSError:
        save_file(canon_sd, adapter_weights)
    (out_dir / "adapter_config.json").write_text(
        json.dumps(adapter_cfg, indent=2) + "\n", encoding="utf-8"
    )

    report = AutoLoRAReport(
        tier="universal_hf_autolora",
        method="zero_data_spec_context_distillation_lora",
        data_free=True,
        real_task_gradient_steps=0,
        base_model=base_model_id,
        rank=eff_rank,
        lora_alpha=eff_alpha,
        target_modules=target_module_names,
        num_adapted_Linears=len(canon_sd) // 2,
        n_lora_params=n_lora_params,
        num_synthetic_probes=len(cal_pairs[:12]) + eff_probes,
        compile_steps=compile_steps,
        spec_kl_before=kl_before,
        spec_kl_after=kl_after,
        spec_nll_before=nll_before,
        spec_nll_after=nll_after,
        compile_seconds=round(time.time() - t0, 3),
    )
    (out_dir / "autolora_report.json").write_text(
        json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8"
    )
    return canon_sd, adapter_cfg, report


compile_autolora = compile_tier2_autolora


def distill_spec_tangent_deltas(
    *,
    base_lm: nn.Module,
    tokenizer: Any,
    spec_text: str,
    rank: int = 8,
    compile_steps: int = 24,
    num_probes: int = 12,
    max_new_tokens: int = 64,
    lr: float = 1.65e-3,
    max_total_l2: float = 28.0,
    seed: int = 42,
    device: torch.device | str = "cuda",
) -> dict[str, torch.Tensor]:
    """Compile `spec_text` ($K=0$ external data) into bounded physical weight deltas `{param_key: delta_w}`."""
    dev = torch.device(device)
    use_amp = dev.type == "cuda"
    base_lm = base_lm.to(dev).eval()
    base_lm.requires_grad_(False)
    if getattr(tokenizer, "pad_token_id", None) is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
    pad_id = int(tokenizer.pad_token_id or 0)

    linear_targets, _ = discover_autolora_targets(base_lm, attention_only=False)
    eff_rank = max(1, int(rank))
    scaling = 2.0
    is_unit_post_norm = any("gemma" in type(m).__name__.lower() for m in base_lm.modules())
    w_rms_vals = sorted(
        float(lin.weight.detach().float().pow(2).mean().sqrt().item())
        for _, lin in linear_targets
        if hasattr(lin, "weight") and isinstance(lin.weight, torch.Tensor) and lin.weight.numel() > 0
    )
    med_w_rms = w_rms_vals[len(w_rms_vals) // 2] if w_rms_vals else 0.016
    w_rms_scale = max(0.28, min(1.0, med_w_rms / 0.016))
    eff_lr = float(lr) * (w_rms_scale * 0.65 if is_unit_post_norm else w_rms_scale)
    eff_max_l2 = float(max_total_l2) * (w_rms_scale * 0.42 if is_unit_post_norm else w_rms_scale)
    eff_min_l2 = 1.35 * (w_rms_scale * 0.42 if is_unit_post_norm else w_rms_scale)

    spec_clean = spec_text.strip()
    max_t_ctx = min(
        8192,
        max(
            2048,
            int(getattr(base_lm.config, "max_position_embeddings", 8192)) - max_new_tokens - 64,
        ),
    )

    top_k_distill = 32
    distill_items: list[dict[str, Any]] = []

    def _add_pair(
        t_pref_str: str, s_pref_str: str, resp_ids_1d: torch.Tensor, ce_weight: float
    ) -> None:
        if resp_ids_1d.numel() < 2:
            return
        t_pref_ids = tokenizer(
            t_pref_str, truncation=True, max_length=max_t_ctx, return_tensors="pt"
        )["input_ids"].to(dev)
        s_pref_ids = tokenizer(
            s_pref_str, truncation=True, max_length=512, return_tensors="pt"
        )["input_ids"].to(dev)
        resp = resp_ids_1d.unsqueeze(0).to(dev)
        t_full = torch.cat([t_pref_ids, resp], dim=1)
        l_tp = int(t_pref_ids.shape[1])
        r_len = int(resp.shape[1])
        t_slice = _forward_response_logits(base_lm, t_full, l_tp, r_len, use_amp=use_amp)
        k_eff = min(top_k_distill, int(t_slice.shape[-1]))
        top_vals, top_idx = torch.topk(t_slice, k=k_eff, dim=-1)
        top_probs = F.softmax(top_vals, dim=-1).detach()
        s_full = torch.cat([s_pref_ids, resp], dim=1)
        distill_items.append(
            {
                "s_full": s_full,
                "l_sp": int(s_pref_ids.shape[1]),
                "r_len": r_len,
                "resp_ids": resp[0].detach(),
                "top_idx": top_idx.detach(),
                "top_probs": top_probs,
                "ce_weight": float(ce_weight),
            }
        )

    torch.manual_seed(seed)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    with torch.no_grad():
        cal_pairs = extract_spec_calibration_pairs(spec_clean)
        for q_cal, a_cal in cal_pairs[:10]:
            a_ids = tokenizer(
                a_cal,
                add_special_tokens=False,
                truncation=True,
                max_length=160,
                return_tensors="pt",
            )["input_ids"][0]
            if a_ids.numel() < 2:
                continue
            if eos_id is not None and int(a_ids[-1].item()) != int(eos_id):
                a_ids = torch.cat([a_ids, torch.tensor([int(eos_id)], dtype=a_ids.dtype)])
            has_chat_tpl = bool(getattr(tokenizer, "chat_template", None))
            if not (is_unit_post_norm and has_chat_tpl):
                t_plain = f"### Specification\n{spec_clean}\n\n### User\n{q_cal}\n\n### Assistant\n"
                s_plain = f"### User\n{q_cal}\n\n### Assistant\n"
                _add_pair(t_plain, s_plain, a_ids, ce_weight=0.30)
            else:
                s_plain = ""
            if has_chat_tpl:
                t_chat = _format_chat_or_plain(tokenizer, q_cal, system_spec=spec_clean)
                s_chat = _format_chat_or_plain(tokenizer, q_cal, system_spec=None)
                if s_chat != s_plain:
                    _add_pair(t_chat, s_chat, a_ids, ce_weight=0.30)

        queries = build_synthetic_spec_queries(spec_clean, num_queries=num_probes, seed=seed)
        for idx_q, q_str in enumerate(queries):
            has_chat_tpl = bool(getattr(tokenizer, "chat_template", None))
            use_plain = (not is_unit_post_norm and (idx_q % 2 == 0)) or not has_chat_tpl
            if use_plain:
                t_prefix_str = (
                    f"### Specification\n{spec_clean}\n\n### User\n{q_str}\n\n### Assistant\n"
                )
                s_prefix_str = f"### User\n{q_str}\n\n### Assistant\n"
            else:
                t_prefix_str = _format_chat_or_plain(tokenizer, q_str, system_spec=spec_clean)
                s_prefix_str = _format_chat_or_plain(tokenizer, q_str, system_spec=None)
            t_pref_ids = tokenizer(
                t_prefix_str, truncation=True, max_length=max_t_ctx, return_tensors="pt"
            )["input_ids"].to(dev)
            gen_ids = base_lm.generate(
                input_ids=t_pref_ids,
                attention_mask=torch.ones_like(t_pref_ids),
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.45,
                top_p=0.9,
                pad_token_id=pad_id,
            )
            resp_1d = gen_ids[0, t_pref_ids.shape[1] :]
            if resp_1d.numel() >= 2:
                _add_pair(t_prefix_str, s_prefix_str, resp_1d, ce_weight=0.10)

        anchor_items: list[dict[str, Any]] = []
        is_tiny_vocab = int(getattr(base_lm.config, "vocab_size", 32000)) < 2000
        if is_unit_post_norm and not is_tiny_vocab:
            raw_anch_prefs = [
                _format_chat_or_plain(
                    tokenizer,
                    "Solve step by step: A rack has 14 shelves with 12 drives each. After removing 29 drives, how many remain? End with #### <number>.",
                    system_spec=None,
                ),
                _format_chat_or_plain(
                    tokenizer,
                    "Write a Python function `binary_search(xs, target)` returning the index of `target` in sorted list `xs` or -1.",
                    system_spec=None,
                ),
                "Question: A train travels 150 km in 2.5 hours. At the same speed, how far does it travel in 4 hours?\nAnswer:",
                "```python\ndef clamp_bounds(xs: list[int], lo: int, hi: int) -> list[int]:\n    \"\"\"Clamp each integer in xs to [lo, hi].\"\"\"\n",
            ]
            for ap_str in raw_anch_prefs:
                ap_ids = tokenizer(ap_str, truncation=True, max_length=512, return_tensors="pt")["input_ids"].to(dev)
                ag_ids = base_lm.generate(
                    input_ids=ap_ids,
                    attention_mask=torch.ones_like(ap_ids),
                    max_new_tokens=48,
                    do_sample=False,
                    pad_token_id=pad_id,
                )
                ar_1d = ag_ids[0, ap_ids.shape[1] :]
                if ar_1d.numel() >= 2:
                    a_full = torch.cat([ap_ids, ar_1d.unsqueeze(0)], dim=1)
                    a_sl = _forward_response_logits(base_lm, a_full, int(ap_ids.shape[1]), int(ar_1d.numel()), use_amp=use_amp)
                    ak_eff = min(top_k_distill, int(a_sl.shape[-1]))
                    at_vals, at_idx = torch.topk(a_sl, k=ak_eff, dim=-1)
                    anchor_items.append(
                        {
                            "s_full": a_full,
                            "l_sp": int(ap_ids.shape[1]),
                            "r_len": int(ar_1d.numel()),
                            "top_idx": at_idx.detach(),
                            "top_probs": F.softmax(at_vals, dim=-1).detach(),
                        }
                    )

    gen_init = torch.Generator(device="cpu").manual_seed(seed + 19)
    lora_params: list[nn.Parameter] = []
    peft_pairs: list[tuple[str, nn.Parameter, nn.Parameter]] = []
    hooks: list[torch.utils.hooks.RemovableHandle] = []

    for mod_path, lin in linear_targets:
        in_f = int(getattr(lin, "in_features"))
        out_f = int(getattr(lin, "out_features"))
        a_init = (
            torch.randn((eff_rank, in_f), generator=gen_init, dtype=torch.float32)
            * (1.0 / math.sqrt(in_f))
        )
        b_init = torch.zeros((out_f, eff_rank), dtype=torch.float32)
        p_a = nn.Parameter(a_init.to(dev))
        p_b = nn.Parameter(b_init.to(dev))
        lora_params.extend([p_a, p_b])
        peft_pairs.append((mod_path, p_a, p_b))
        hooks.append(lin.register_forward_hook(_TrainableLoRAHook(p_a, p_b, scaling)))

    try:
        if compile_steps > 0 and distill_items:
            with torch.enable_grad():
                opt = torch.optim.AdamW(lora_params, lr=eff_lr, weight_decay=2e-4)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                    opt, T_max=compile_steps, eta_min=eff_lr * 0.15
                )
                batch_sz = min(4, len(distill_items))
                for step_idx in range(compile_steps):
                    opt.zero_grad(set_to_none=True)
                    for sub_i in range(batch_sz):
                        item = distill_items[(step_idx * batch_sz + sub_i) % len(distill_items)]
                        l_sp = item["l_sp"]
                        r_len = item["r_len"]
                        s_slice = _forward_response_logits(
                            base_lm, item["s_full"], l_sp, r_len, use_amp=use_amp
                        )
                        s_logp = F.log_softmax(s_slice, dim=-1)
                        s_top_logp = s_logp.gather(-1, item["top_idx"])
                        t_p = item["top_probs"]
                        kl_loss = (
                            t_p * (t_p.clamp(min=1e-8).log() - s_top_logp)
                        ).sum(dim=-1).mean()
                        ce_loss = F.nll_loss(s_logp, item["resp_ids"])
                        w_ce = item["ce_weight"]
                        sub_loss = ((1.0 - w_ce) * kl_loss + w_ce * ce_loss) / float(batch_sz)
                        sub_loss.backward()
                    if anchor_items:
                        a_it = anchor_items[step_idx % len(anchor_items)]
                        a_sl_s = _forward_response_logits(
                            base_lm, a_it["s_full"], a_it["l_sp"], a_it["r_len"], use_amp=use_amp
                        )
                        a_lp = F.log_softmax(a_sl_s, dim=-1).gather(-1, a_it["top_idx"])
                        atp = a_it["top_probs"]
                        a_kl = (atp * (atp.clamp(min=1e-8).log() - a_lp)).sum(dim=-1).mean()
                        a_kl.backward()
                    torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                    opt.step()
                    sched.step()
    finally:
        for h in hooks:
            h.remove()

    deltas: dict[str, torch.Tensor] = {}
    sq_total = 0.0
    with torch.no_grad():
        for mod_path, p_a, p_b in peft_pairs:
            dw = (p_b.detach().float() @ p_a.detach().float()) * scaling
            sq_total += float(dw.pow(2).sum().item())
            deltas[f"{mod_path}.weight"] = dw.cpu().contiguous()

    tot_l2 = math.sqrt(max(sq_total, 0.0))
    if tot_l2 > eff_max_l2 and tot_l2 > 1e-8:
        clamp_scale = eff_max_l2 / tot_l2
        deltas = {k: (v * clamp_scale).contiguous() for k, v in deltas.items()}
    elif tot_l2 < eff_min_l2 and tot_l2 > 1e-6:
        lift_scale = eff_min_l2 / tot_l2
        deltas = {k: (v * lift_scale).contiguous() for k, v in deltas.items()}
    return deltas
