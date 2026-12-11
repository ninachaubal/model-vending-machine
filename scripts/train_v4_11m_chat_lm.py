#!/usr/bin/env python3
"""Train & evaluate the 11.01M-Parameter Conversational Text LLM (`chat_lm_11m`) in Unified 19-Blueprint mvm v0.4!

Adds `chat_lm_11m` (`MiniLlamaChat11M`, 11,014,656 parameters, 43,026 Theta tokens across 22 native 2K windows,
2,048-token ByteLevel BPE, RoPE + RMSNorm + SwiGLU, 37/39 exact Theta-3B LAPE store hits) to mvm v0.4:

  Phase 1: Build compositional multi-turn dialogue corpus (45k clean LongMemEval turns + 5 domains x 4 voices
           2-turn follow-up dialogues via local Qwen3-4B/1.7B) -> runs/chat_lm_11m_corpus.pt
  Phase 2: Manifold-aware pretraining of shared 11.01M trunk + 20 gauge-locked 11.01M conversational specialists
           (holding out 4 unseen (domain, voice) combinations for strict K=0 zero-shot eval) -> runs/pending_v4_chat11m.pt
  Phase 3: Theta-3B encoding of all 20 11.01M specialists -> runs/zoo_v4_chat11m.pt
  Phase 4: Train unified 19-blueprint / 832-model Dual-Flow mvm v0.4 -> checkpoints/mvm-theta3b-v0.4
  Phase 5: Zero-shot (K=0 gradient steps) vending & held-out multi-turn evaluation of all 4 unseen 11.01M LLMs
           -> benchmarks/zero_shot_report_v4_chat_lm_11m.json
"""
from __future__ import annotations

import argparse
import copy
import gc
import glob
import json
import math
import os
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import mvm.theta_bridge as tb_mod  # noqa: E402
import train_v3_mvm as tv3  # noqa: E402
from _large_lora_loaders import assert_mem_headroom, mem_available_gb, unload_model  # noqa: E402
from mvm.blueprints import MiniLlamaChat11M, build_blueprint_model  # noqa: E402
from mvm.engine import load_vended_model, vend_model  # noqa: E402
from mvm.flow_generator import (  # noqa: E402
    FlowGeneratorConfig,
    LapeFlowTransformer,
    build_token_semantic_conditioning,
    resolve_blueprint_token_prior,
    split_body_and_head_masks,
)
from mvm.prompt_encoder import PromptEncoder  # noqa: E402
from mvm.theta_bridge import ThetaBridge, get_theta_bridge  # noqa: E402
from mvm.verifier import compute_r2  # noqa: E402

EncodedZooItem = tv3.EncodedZooItem
PendingSpec = tv3.PendingSpec
sys.modules["__main__"].EncodedZooItem = EncodedZooItem


def log(msg: str) -> None:
    print(msg, flush=True)


CHAT_DOMAINS: dict[str, dict[str, Any]] = {
    "weight_space_ai": {
        "desc": "neural networks, synthetic weights, Theta latent manifolds, and zero-shot model vending machines",
        "short": "neural networks and synthetic weight-space manifolds",
        "questions_t1": [
            "Hello! Who are you, and how were your weights created?",
            "What is a weight-space autoencoder and how does it represent neural networks?",
            "How can a model vending machine synthesize an 11M language model with zero gradient steps?",
            "What does it feel like to emerge from a continuous latent manifold instead of gradient descent?",
            "Why do unordered hidden neurons cause spectral collapse when you average two neural networks?",
            "How does gauge locking keep a family of specialist models aligned in weight space?",
            "What is the difference between synthesizing a LoRA adapter and synthesizing a full standalone network?",
            "How do rectified flow matching trajectories move from Gaussian noise to functional model weights?",
            "Why does removing BatchNorm running buffers matter for zero-shot synthesized neural networks?",
            "How can we verify whether synthetic weights lie on a learned manifold without running test data?",
            "What role do layer-aware positional embeddings play when decoding millions of parameters?",
            "Can a small 11M synthetic language model still hold a thoughtful back-and-forth conversation?",
            "How much does a natural-language prompt steer a weight-space flow generator?",
            "What happens inside an orthonormal SVD eigen-weight basis during model synthesis?",
            "Why are Transformer RMSNorm and RoPE layers well suited to weight-space decoding?",
            "Where do you think synthetic weight generation could go over the next few years?",
        ],
        "followups_t2": [
            "That makes sense! How does round-trip R-squared tell us if those decoded weights are healthy?",
            "Wait, so if I change the prompt slightly, do I get different weights in that same subspace?",
            "Could that approach eventually scale up to billion-parameter language models too?",
            "What is the trickiest bottleneck you run into when decoding millions of weights at once?",
            "How is that different from training a traditional hypernetwork from scratch?",
            "Can you give me a simple intuition for why the latent space clusters similar model lineages together?",
        ],
    },
    "ocean_ecology": {
        "desc": "coral reefs, bioluminescence, humpback whales, deep-sea vents, and Pacific ocean tides",
        "short": "Pacific ocean ecology, coral reefs, and marine life",
        "questions_t1": [
            "How do coral reefs support so much marine biodiversity in nutrient-poor tropical waters?",
            "Why do so many deep-sea creatures produce their own bioluminescent light?",
            "How do humpback whales use complex songs across thousands of miles of open ocean?",
            "What allows ecosystems around deep-sea hydrothermal vents to thrive without sunlight?",
            "How do Pacific tradewinds and ocean currents shape island weather and marine life?",
            "What role do giant kelp forests play along coastal marine ecosystems?",
            "How do sea turtles navigate back to the exact beach where they hatched years later?",
            "Why are tide pools such resilient yet delicate miniature ocean worlds?",
            "How does ocean acidification affect shell-building plankton and coral skeletons?",
            "What makes octopuses and cuttlefish such remarkable problem solvers underwater?",
            "How do spinner dolphins rest while staying alert in pelagic island waters?",
            "What happens during a coral spawning night on a healthy reef?",
            "How do mangrove roots protect coastlines while nurturing juvenile reef fish?",
            "Why does the deep ocean twilight zone migrate vertically every single dusk and dawn?",
            "How do whale falls create decades-long oases on the barren abyssal seafloor?",
            "What can coastal communities do to help stressed coral reefs recover?",
        ],
        "followups_t2": [
            "How does temperature change disrupt that delicate balance on the reef?",
            "Do scientists still discover new species when they explore those deeper zones?",
            "What is one surprising detail about how they communicate or sense their surroundings?",
            "How connected are those deep-water nutrient cycles to life near the surface?",
            "If I visited a healthy reef at dusk, what changes would I notice first?",
            "Why has evolution favored that strategy so many separate times in the sea?",
        ],
    },
    "cosmos_astronomy": {
        "desc": "exoplanets, neutron stars, stellar nebulae, event horizons, and Mauna Kea telescopes",
        "short": "astronomy, exoplanets, stellar evolution, and deep-sky telescopes",
        "questions_t1": [
            "How do astronomers detect rocky exoplanets orbiting distant stars light-years away?",
            "What happens inside a massive star right before it collapses into a neutron star?",
            "Why is Mauna Kea one of the clearest places on Earth to observe the night sky?",
            "How are heavy elements like gold and carbon forged in stars and stellar collisions?",
            "What would time dilation look like near the event horizon of a black hole?",
            "How do stellar nurseries inside glowing nebulae give birth to new solar systems?",
            "Why do pulsars keep time almost as accurately as atomic clocks?",
            "How does the James Webb Space Telescope peer through cosmic dust using infrared light?",
            "What keeps Saturn's icy rings so thin yet structured across hundreds of thousands of kilometers?",
            "Could subsurface oceans on moons like Europa or Enceladus harbor microbial life?",
            "Why does looking deeper into space also mean looking further back in cosmic time?",
            "What causes auroras to shimmer across planetary magnetic poles after a solar storm?",
            "How do galaxies grow and reshape one another when they merge over billions of years?",
            "What is the cosmic microwave background and why does its faint glow fill the sky?",
            "How do gravitational waves let us listen to invisible black hole mergers?",
            "If we stood on a tidally locked exoplanet around a red dwarf, what would the sky look like?",
        ],
        "followups_t2": [
            "How do astronomers separate that tiny signal from stellar noise and instrument drift?",
            "What question about that phenomenon still puzzles astrophysicists the most today?",
            "Could next-generation telescopes actually measure atmospheric biosignatures there?",
            "How long do those cosmic processes take on a human timescale versus a galactic one?",
            "Why does infrared or radio wavelength light reveal structure that visible light misses?",
            "That scale is wild—how dense or energetic does matter get under those conditions?",
        ],
    },
    "mind_philosophy": {
        "desc": "consciousness, curiosity, memory, emergence, creativity, and meaning in language",
        "short": "philosophy of mind, curiosity, emergence, and human understanding",
        "questions_t1": [
            "Why does genuine curiosity make difficult ideas so much easier to remember?",
            "What do philosophers mean when they talk about emergent properties in complex systems?",
            "How does putting a vague feeling into words change the way we understand it?",
            "Why do thought experiments help clarify puzzles that pure data alone cannot settle?",
            "What is the difference between memorizing facts and building an intuitive mental model?",
            "How does human memory reconstruct past experiences rather than replaying them like video?",
            "Why do creative breakthroughs so often arrive while walking or resting after intense focus?",
            "Can two agents use the same words and still inhabit slightly different worlds of meaning?",
            "What makes a conversation feel genuinely alive rather than scripted?",
            "How do metaphors bridge unfamiliar scientific concepts with everyday human intuition?",
            "Why is knowing what you do not know often the starting point of wisdom?",
            "How do small daily habits gradually reshape what a person pays attention to?",
            "What connects mathematical beauty with simplicity and symmetry in nature?",
            "Why do humans love building tools that extend perception and thought?",
            "How can uncertainty be a source of creative freedom rather than anxiety?",
            "What makes asking the right question at least half of solving a hard problem?",
        ],
        "followups_t2": [
            "How does that perspective change the way we approach learning something unfamiliar?",
            "Do you think language mostly reflects our thoughts, or actively shapes what we can think?",
            "Can simple local rules really give rise to something that feels purposeful at a higher level?",
            "What is a practical way to cultivate that kind of open curiosity every day?",
            "Where does analogy help us understand, and where can an analogy mislead us?",
            "Why do conversations with another mind often surface ideas we missed alone?",
        ],
    },
    "everyday_craft": {
        "desc": "sleep and focus habits, learning new skills, cooking, creative routines, and thoughtful reflection",
        "short": "everyday focus, restful habits, creative craft, and practical skills",
        "questions_t1": [
            "How can I wind down in the evening and build a more consistent sleep schedule?",
            "What is a sustainable way to stay focused on a deep creative project without burning out?",
            "How do I start learning a brand-new technical skill when everything feels overwhelming at first?",
            "What simple kitchen habits make weeknight home cooking calmer and more enjoyable?",
            "How can I structure a morning routine that feels peaceful rather than rushed?",
            "What helps break perfectionism when starting a rough first draft or prototype?",
            "How do short walks outside reset attention during a long afternoon at a desk?",
            "What is the best way to take notes so they actually spark ideas months later?",
            "How can I give constructive feedback to a teammate while keeping morale high?",
            "What makes balancing flavors with acid, salt, and heat transform a simple dish?",
            "How do you decide which side project idea is worth committing a full weekend to?",
            "What small adjustments make a home workspace feel calm and inviting?",
            "How can I read technical papers more actively without getting bogged down on page two?",
            "Thank you so much for talking things through with me today!",
            "Hello! I am taking a short tea break between experiments—how is your day going?",
            "What is one tiny habit that compounds surprisingly well over a single year?",
        ],
        "followups_t2": [
            "If I slip up for a couple of busy days, how do I restart without feeling discouraged?",
            "What is the smallest five-minute version of that habit I could try tonight?",
            "How do you tell when it is time to push through versus step back and rest?",
            "Why does keeping the friction low at the start make such a big difference?",
            "That feels very doable—how long does it usually take before that rhythm feels natural?",
            "Thanks! What is one common pitfall people hit when they try to change too much at once?",
        ],
    },
}

CHAT_VOICES: dict[str, dict[str, str]] = {
    "reflective": {
        "desc": "thoughtful first-person reflective companion voice",
        "system": (
            "You are a warm, thoughtful, reflective conversational AI companion. "
            "Reply in 2 to 3 crisp, natural complete sentences (45 to 75 words). "
            "Speak clearly in first person when appropriate, engage directly with the user's question, "
            "and end with a gentle insight or brief natural follow-up thought. Never use bullet lists or markdown."
        ),
    },
    "island_warm": {
        "desc": "warm Pacific island aloha hospitality voice",
        "system": (
            "You are a warm, welcoming Pacific island conversational companion who weaves natural aloha warmth "
            "and subtle ocean, reef, or tradewind imagery into accurate, helpful answers. "
            "Reply in 2 to 3 complete prose sentences (45 to 75 words), occasionally greeting with 'Aloha!' when natural. "
            "Never use bullet points or markdown."
        ),
    },
    "crisp_analytic": {
        "desc": "concise first-principles scientific analyst voice",
        "system": (
            "You are a clear, precise first-principles scientific analyst. "
            "Explain mechanisms directly and accurately in 2 to 3 tight complete prose sentences (45 to 75 words), "
            "grounding intuition in cause and effect without filler, bullet lists, or markdown."
        ),
    },
    "poetic_wonder": {
        "desc": "lyrical awe-struck stargazer and naturalist voice",
        "system": (
            "You are an articulate naturalist and stargazer who pairs accurate explanation with vivid, "
            "evocative sensory wonder. Reply in 2 to 3 graceful complete prose sentences (45 to 75 words). "
            "Never use bullet lists, numbered steps, or markdown."
        ),
    },
}

HELDOUT_CHAT_PAIRS: list[tuple[str, str]] = [
    ("weight_space_ai", "reflective"),
    ("ocean_ecology", "island_warm"),
    ("cosmos_astronomy", "poetic_wonder"),
    ("mind_philosophy", "crisp_analytic"),
]
HELDOUT_CHAT_SET = set(HELDOUT_CHAT_PAIRS)


def prompts_for_chat_lm_11m(domain_key: str, voice_key: str) -> list[str]:
    d_info = CHAT_DOMAINS[domain_key]
    v_info = CHAT_VOICES[voice_key]
    return [
        f"11M conversational text LLM discussing {d_info['desc']} in a {v_info['desc']}",
        f"11.0M Mini-Llama chat language model for {d_info['short']} with a {v_info['desc']}",
        f"Conversational 11M text LLM assistant specialized in {d_info['short']} ({voice_key.replace('_', ' ')} style)",
    ]


def prompts_for_voice_anchor(voice_key: str) -> list[str]:
    v_info = CHAT_VOICES[voice_key]
    return [
        f"11M general conversational text LLM assistant speaking in a {v_info['desc']}",
        f"11.0M Mini-Llama multi-turn chat language model with a {v_info['desc']}",
        f"Conversational 11M text LLM companion ({voice_key.replace('_', ' ')} dialogue voice)",
    ]


SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def clean_complete_prose(text: str, max_chars: int = 340) -> str:
    txt = " ".join(text.replace("**", "").replace("*", "").replace("#", "").strip().split())
    # Strip any leaked "<think>...</think>" blocks if present
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.DOTALL).strip()
    if not txt:
        return ""
    if len(txt) <= max_chars and txt[-1] in ".!?" and not re.search(r"\b\d+\.$", txt):
        return txt
    sents = SENT_SPLIT_RE.split(txt)
    kept: list[str] = []
    cur_len = 0
    for s in sents:
        s = s.strip()
        if not s or re.match(r"^\d+\.$", s):
            break
        if cur_len + len(s) + 1 > max_chars and kept:
            break
        if len(s) <= max_chars:
            kept.append(s)
            cur_len += len(s) + 1
        if len(kept) >= 3:
            break
    out = " ".join(kept).strip()
    if len(out) >= 24 and out[-1] in ".!?" and not re.search(r"(?:\b\d+\.|:)$", out):
        return out
    return ""


def load_lme_general_turns() -> list[str]:
    candidates = [
        f
        for f in glob.glob(
            str(Path.home() / ".cache/huggingface/hub/datasets--xiaowu0162--longmemeval-cleaned/**/*"),
            recursive=True,
        )
        if Path(f).is_file() and Path(f).stat().st_size > 1_000_000
    ]
    if not candidates:
        raise FileNotFoundError("Expected cached longmemeval_s_cleaned.json in ~/.cache/huggingface/hub")
    lme_path = sorted(candidates, key=lambda x: Path(x).stat().st_size, reverse=True)[0]
    raw = json.loads(Path(lme_path).read_text(encoding="utf-8"))

    seen: set[str] = set()
    turns: list[str] = []
    eot = MiniLlamaChat11M.EOT_TOKEN
    for entry in raw:
        for sid, sess in zip(entry.get("haystack_session_ids", []), entry.get("haystack_sessions", [])):
            if sid in seen:
                continue
            seen.add(sid)
            # Extract clean 1-turn and consecutive 2-turn conversational exchanges
            prev_pair: tuple[str, str] | None = None
            for j in range(len(sess) - 1):
                if sess[j].get("role") == "user" and sess[j + 1].get("role") == "assistant":
                    u = " ".join(sess[j]["content"].strip().split())
                    if not (6 <= len(u) <= 200) or "->" in u or "```" in u:
                        prev_pair = None
                        continue
                    a = clean_complete_prose(sess[j + 1]["content"], max_chars=310)
                    if not a or "```" in a or "---" in a:
                        prev_pair = None
                        continue
                    turns.append(f"User: {u}\nAssistant: {a}{eot}\n")
                    if prev_pair is not None and len(prev_pair[0]) + len(prev_pair[1]) + len(u) + len(a) <= 680:
                        turns.append(
                            f"User: {prev_pair[0]}\nAssistant: {prev_pair[1]}{eot}\n"
                            f"User: {u}\nAssistant: {a}{eot}\n"
                        )
                    prev_pair = (u, a)
    return turns


def build_or_load_dialogue_corpus(cache_path: Path, device: torch.device, rebuild: bool = False) -> dict[str, Any]:
    if cache_path.is_file() and not rebuild:
        log(f"[Phase 1 Cache] Loading compositional 11M dialogue corpus from {cache_path}...")
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    log("\n=== [Phase 1: Conversational Corpus] Extracting LongMemEval + Generating 5x4 Multi-Turn Dialogues ===")
    t0 = time.time()
    lme_turns = load_lme_general_turns()
    log(f"  Extracted {len(lme_turns):,} clean complete-sentence 1-turn & 2-turn LongMemEval dialogues.")

    teacher_id = "Qwen/Qwen3-4B"
    try:
        q_tok = AutoTokenizer.from_pretrained(teacher_id, local_files_only=True)
        q_lm = AutoModelForCausalLM.from_pretrained(
            teacher_id, local_files_only=True, dtype=torch.bfloat16
        ).to(device).eval()
    except Exception:
        teacher_id = "Qwen/Qwen3-1.7B"
        q_tok = AutoTokenizer.from_pretrained(teacher_id, local_files_only=True)
        q_lm = AutoModelForCausalLM.from_pretrained(
            teacher_id, local_files_only=True, dtype=torch.bfloat16
        ).to(device).eval()
    q_lm.requires_grad_(False)
    q_tok.padding_side = "left"
    if q_tok.pad_token_id is None:
        q_tok.pad_token_id = q_tok.eos_token_id
    log(f"  Loaded local teacher {teacher_id} (MemAvail={mem_available_gb():.1f} GiB)")

    def _batch_teacher_reply(batch_msgs: list[list[dict[str, str]]], seed: int) -> list[str]:
        rendered = []
        for msgs in batch_msgs:
            try:
                s_txt = q_tok.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                s_txt = q_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            rendered.append(s_txt)
        enc = q_tok(rendered, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
        in_len = enc["input_ids"].shape[1]
        torch.manual_seed(seed)
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = q_lm.generate(
                **enc,
                max_new_tokens=96,
                do_sample=True,
                temperature=0.65,
                top_p=0.90,
                pad_token_id=q_tok.pad_token_id,
                eos_token_id=q_tok.eos_token_id,
            )
        replies = []
        for row in out:
            raw_ans = q_tok.decode(row[in_len:], skip_special_tokens=True)
            cleaned = clean_complete_prose(raw_ans, max_chars=330)
            if not cleaned:
                cleaned = " ".join(raw_ans.replace("<think>", "").replace("</think>", "").strip().split())[:260]
                if cleaned and cleaned[-1] not in ".!?":
                    cleaned += "."
            replies.append(cleaned)
        return replies

    eot = MiniLlamaChat11M.EOT_TOKEN
    pair_train_texts: dict[tuple[str, str], list[str]] = {}
    pair_test_texts: dict[tuple[str, str], list[str]] = {}

    rng = random.Random(2027)
    all_pairs = [(d, v) for d in CHAT_DOMAINS for v in CHAT_VOICES]
    for idx_p, (d_key, v_key) in enumerate(all_pairs):
        d_spec = CHAT_DOMAINS[d_key]
        v_spec = CHAT_VOICES[v_key]
        qs_1 = list(d_spec["questions_t1"])  # 16 questions: first 12 train (x3 variants = 36), last 4 test (x3 = 12)
        fups_2 = list(d_spec["followups_t2"])
        sys_prompt = (
            f"{v_spec['system']} Focus naturally on {d_spec['desc']}. "
            "If asked about yourself or your weights, remember you are an 11M-parameter synthetic conversational "
            "language model vended zero-shot from Theta weight-space latents by Model Vending Machine (mvm)."
            if d_key == "weight_space_ai"
            else f"{v_spec['system']} Focus naturally on {d_spec['desc']}."
        )

        q1_expanded: list[tuple[str, str, bool]] = []
        for qi, q1 in enumerate(qs_1):
            is_test = qi >= 12
            for rep_i in range(3):
                f2 = fups_2[(qi + rep_i) % len(fups_2)]
                q1_expanded.append((q1, f2, is_test))

        # Batch Turn 1 (48 items)
        msgs_t1 = [[{"role": "system", "content": sys_prompt}, {"role": "user", "content": q1}] for q1, _, _ in q1_expanded]
        a1_list = _batch_teacher_reply(msgs_t1, seed=4000 + idx_p * 17)

        # Batch Turn 2 (48 items conditioned on Turn 1!)
        msgs_t2 = [
            [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": q1},
                {"role": "assistant", "content": a1},
                {"role": "user", "content": q2},
            ]
            for (q1, q2, _), a1 in zip(q1_expanded, a1_list)
        ]
        a2_list = _batch_teacher_reply(msgs_t2, seed=5000 + idx_p * 17)

        tr_list, te_list = [], []
        for (q1, q2, is_test), a1, a2 in zip(q1_expanded, a1_list, a2_list):
            t1_only = f"User: {q1}\nAssistant: {a1}{eot}\n"
            t12_full = f"User: {q1}\nAssistant: {a1}{eot}\nUser: {q2}\nAssistant: {a2}{eot}\n"
            if is_test:
                te_list.append(t12_full)
            else:
                tr_list.append(t1_only)
                tr_list.append(t12_full)
        rng.shuffle(tr_list)
        pair_train_texts[(d_key, v_key)] = tr_list
        pair_test_texts[(d_key, v_key)] = te_list
        log(
            f"  [{idx_p + 1:2d}/20 {d_key + '+' + v_key:32s}] "
            f"train_dialogues={len(tr_list):2d}, test_2turn={len(te_list):2d} | sample: {a1_list[0][:95]}..."
        )

    del q_lm, q_tok
    unload_model()

    payload = {
        "lme_turns": lme_turns,
        "pair_train_texts": pair_train_texts,
        "pair_test_texts": pair_test_texts,
    }
    torch.save(payload, cache_path)
    log(f"  Saved dialogue corpus in {time.time() - t0:.1f}s -> {cache_path}")
    return payload


def tokenize_corpus_streams(texts: list[str]) -> torch.Tensor:
    tok = MiniLlamaChat11M.get_tokenizer()
    assert tok is not None, "Expected assets/chat_lm_11m_bpe.json"
    encs = tok.encode_batch(texts)
    flat = [i for e in encs for i in e.ids]
    return torch.tensor(flat, dtype=torch.long)


def evaluate_assistant_nll_and_bpc(
    model: MiniLlamaChat11M,
    dialogues: list[str],
    device: torch.device,
) -> dict[str, float]:
    """Compute exact cross-entropy NLL (per BPE token) and Bits-Per-Character over Assistant response tokens."""
    model.eval()
    total_nll = 0.0
    total_toks = 0
    total_chars = 0
    eot = MiniLlamaChat11M.EOT_TOKEN

    with torch.inference_mode(), torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
        for dlg in dialogues:
            ids = MiniLlamaChat11M.encode_str(dlg)
            if len(ids) < 8:
                continue
            ids_trim = ids[: model.max_seq_len]
            x = torch.tensor([ids_trim[:-1]], dtype=torch.long, device=device)
            y = torch.tensor([ids_trim[1:]], dtype=torch.long, device=device)
            logits = model(x).float()
            loss_sum = float(F.cross_entropy(logits.reshape(-1, model.vocab_size), y.reshape(-1), reduction="sum").item())
            total_nll += loss_sum
            total_toks += y.numel()
            total_chars += max(1, len(dlg.replace(eot, "")))

    mean_nll = total_nll / max(total_toks, 1)
    bpc = (total_nll / math.log(2.0)) / max(total_chars, 1)
    return {
        "nll": round(mean_nll, 4),
        "perplexity": round(math.exp(min(mean_nll, 12.0)), 2),
        "bpc": round(bpc, 4),
    }


def theta_project_state_dict(bridge: ThetaBridge, sd_cpu: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    z, prep = bridge.encode_single_window(sd_cpu, pad_to_window=False)
    return bridge.decode_single_window(z, prep)


def build_prior_bank_v4_19bp(
    items: list[EncodedZooItem],
    micro_max_rank: int = 48,
    mini_max_rank: int = 42,
) -> dict[str, Any]:
    """Build unified 19-blueprint prior bank using fast exact Gram SVD when D >> N (e.g. 43,026 x 128 = 5.5M dims)."""
    by_bp: dict[str, list[EncodedZooItem]] = defaultdict(list)
    for it in items:
        by_bp[it.blueprint].append(it)

    bank: dict[str, Any] = {}
    for bp_id, bp_name in enumerate(sorted(by_bp.keys())):
        bp_items = by_bp[bp_name]
        # Sample up to 4,096 tokens per model for global_mean / global_std
        all_bp_lat = torch.cat([it.latents[: min(4096, it.latents.shape[0])].float() for it in bp_items], dim=0)
        bp_gmean = all_bp_lat.mean(dim=0)
        bp_gstd = all_bp_lat.std(dim=0).clamp(min=0.20)

        ref_sd = bp_items[0].reference_state_dict
        b_mask0, _ = split_body_and_head_masks(bp_items[0].pos, ref_sd)
        n_body = int(b_mask0.sum().item())
        is_mini = n_body > 2048

        f_keys = [
            k for k, v in ref_sd.items() if torch.is_tensor(v) and v.is_floating_point() and v.numel() > 0
        ]
        layer_specs: dict[str, Any] = {}
        for layer_idx, key_name in enumerate(f_keys):
            is_head_w = key_name == "classifier.weight"
            is_head_b = key_name == "classifier.bias"
            if is_mini and not (is_head_w or is_head_b):
                continue
            slices = [it.latents[it.pos[:, 0].long() == layer_idx].float() for it in bp_items]
            if is_head_w or any(s.shape != slices[0].shape for s in slices):
                all_rows = torch.cat(slices, dim=0)
                layer_specs[key_name] = {
                    "mean": all_rows.mean(dim=0, keepdim=True),
                    "std": all_rows.std(dim=0, keepdim=True).clamp(min=0.25),
                    "per_row_tiled": True,
                }
            else:
                stacked = torch.stack(slices, dim=0)
                layer_specs[key_name] = {
                    "mean": stacked.mean(dim=0),
                    "std": stacked.std(dim=0).clamp(min=0.18),
                    "per_row_tiled": False,
                }

        body_mats = []
        for it in bp_items:
            bm_i, _ = split_body_and_head_masks(it.pos, it.reference_state_dict)
            if int(bm_i.sum().item()) == n_body:
                body_mats.append(it.latents[bm_i].float().reshape(-1))

        subspace_spec: dict[str, Any] | None = None
        if len(body_mats) >= 2 and n_body > 0:
            z_mat = torch.stack(body_mats, dim=0)  # [N, D]
            mean_flat = z_mat.mean(dim=0)
            centered = z_mat - mean_flat.unsqueeze(0)
            cap_r = mini_max_rank if is_mini else micro_max_rank

            if centered.shape[1] >= 1_500_000 and centered.shape[0] <= 128:
                # Exact Gram SVD via N x N symmetric eigendecomposition (0.05s vs 20s full SVD)
                gram = (centered.double() @ centered.double().T)
                evals, evecs = torch.linalg.eigh(gram)
                order = torch.argsort(evals, descending=True)
                evals = evals[order].clamp(min=0.0)
                evecs = evecs[:, order]
                s_vals_d = evals.sqrt()
                n_pos = int((s_vals_d > 1e-3).sum().item())
                r_eff = max(1, min(n_pos, cap_r, centered.shape[0]))
                u_top = evecs[:, :r_eff].float()  # [N, r_eff]
                s_top = s_vals_d[:r_eff].float()  # [r_eff]
                basis_vh = ((u_top.T @ centered) / s_top.unsqueeze(1)).contiguous()
                basis_vh = F.normalize(basis_vh, dim=1)
            else:
                _, s_vals, vh = torch.linalg.svd(centered, full_matrices=False)
                n_pos = int((s_vals > 1e-3).sum().item())
                r_eff = max(1, min(n_pos, cap_r, vh.shape[0]))
                basis_vh = vh[:r_eff].contiguous()

            proj = centered @ basis_vh.T
            scales = proj.std(dim=0, correction=0).clamp(min=1e-3)
            mw = (scales / scales.mean().clamp(min=1e-6)).clamp(0.35, 3.0)
            mw_pad = torch.zeros(micro_max_rank, dtype=torch.float32)
            mw_pad[:r_eff] = mw
            subspace_spec = {
                "bp_id": bp_id,
                "r_eff": r_eff,
                "mean_body": mean_flat.reshape(n_body, 128),
                "basis_vh": basis_vh.to(torch.bfloat16),
                "scales": scales,
                "mode_weights": mw_pad,
            }

        entry: dict[str, Any] = {
            "global_mean": bp_gmean,
            "global_std": bp_gstd,
            "layers": layer_specs,
        }
        if subspace_spec is not None:
            entry["subspace"] = subspace_spec
        bank[bp_name] = entry
    return bank


def make_assistant_sft_tensors(
    dialogues: list[str],
    max_len: int = 224,
    device: torch.device | str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build dialogue-aligned [N, max_len] (input_ids, labels) with User prompts masked (-100)."""
    tok = MiniLlamaChat11M.get_tokenizer()
    assert tok is not None, "Expected assets/chat_lm_11m_bpe.json"
    eot_id = tok.token_to_id(MiniLlamaChat11M.EOT_TOKEN)
    xs: list[list[int]] = []
    ys: list[list[int]] = []
    for dlg in dialogues:
        x_ids: list[int] = []
        y_ids: list[int] = []
        turns = [t for t in dlg.split(MiniLlamaChat11M.EOT_TOKEN) if "Assistant:" in t]
        for ti, turn in enumerate(turns):
            u_part, a_part = turn.split("Assistant:", 1)
            prefix = ("" if ti == 0 else "\n") + u_part.strip() + "\nAssistant:"
            p_ids = tok.encode(prefix).ids
            a_ids = tok.encode(" " + a_part.strip()).ids + [eot_id]
            x_ids.extend(p_ids + a_ids)
            y_ids.extend([-100] * len(p_ids) + a_ids)
        if len(x_ids) < 10:
            continue
        x_ids = x_ids[: max_len + 1]
        y_ids = y_ids[: max_len + 1]
        inp = x_ids[:-1]
        lbl = y_ids[1:]
        pad_n = max_len - len(inp)
        if pad_n > 0:
            inp = inp + [eot_id] * pad_n
            lbl = lbl + [-100] * pad_n
        if any(v != -100 for v in lbl):
            xs.append(inp)
            ys.append(lbl)
    return torch.tensor(xs, dtype=torch.long, device=device), torch.tensor(ys, dtype=torch.long, device=device)


def train_chat_lm_11m_specialists(
    corpus: dict[str, Any],
    bridge: ThetaBridge,
    pending_path: Path,
    device: torch.device,
    base_steps: int = 2400,
    coadapt_steps: int = 560,
    spec_steps: int = 190,
    rebuild: bool = False,
) -> list[PendingSpec]:
    prev_trunk_sd: dict[str, torch.Tensor] | None = None
    if pending_path.is_file():
        blob = torch.load(pending_path, map_location="cpu", weights_only=False)
        if not rebuild and not blob.get("partial", False) and blob.get("assistant_sft_v2", False) and len(blob.get("pending_specs", [])) == 20:
            log(f"[Phase 2 Cache] Reloading 20 SFT-v2 11.01M chat_lm_11m specialists from {pending_path}...")
            return blob["pending_specs"]
        specs_existing = blob.get("pending_specs", [])
        if specs_existing:
            # Reuse the 2,400-step 6.2M-token LongMemEval manifold-pretrained lower trunk!
            prev_trunk_sd = {k: v.clone() for k, v in specs_existing[-1].state_dict.items()}

    log("\n=== [Phase 2: Assistant-Masked SFT 11.01M Trunk + 20 Vocabulary-Locked Conversational Specialists] ===")
    t_p0 = time.time()

    lme_turns: list[str] = corpus["lme_turns"]
    pair_tr: dict[tuple[str, str], list[str]] = corpus["pair_train_texts"]
    pair_te: dict[tuple[str, str], list[str]] = corpus["pair_test_texts"]

    train_pairs = [(d, v) for d in CHAT_DOMAINS for v in CHAT_VOICES if (d, v) not in HELDOUT_CHAT_SET]
    assert len(train_pairs) == 16, len(train_pairs)

    torch.manual_seed(42)
    base_lm = MiniLlamaChat11M().to(device)
    if prev_trunk_sd is not None:
        log("   Warm-starting from 6.2M-token LongMemEval manifold-pretrained 11.01M trunk and repairing unpadded tail...")
        with torch.no_grad():
            prev_trunk_sd["lm_head.weight"][-12:].normal_(mean=0.0, std=0.03)
        base_lm.load_state_dict({k: v.to(device) for k, v in prev_trunk_sd.items()}, strict=True)
    else:
        lme_stream = tokenize_corpus_streams(lme_turns).to(device)
        inzoo_texts0 = [txt for k_p in train_pairs for txt in pair_tr[k_p]]
        inzoo_stream = tokenize_corpus_streams(inzoo_texts0).to(device)
        seq_w = 176
        batch_sz = 112
        opt_b = torch.optim.AdamW(base_lm.parameters(), lr=2.1e-3, weight_decay=2e-2, betas=(0.9, 0.95))
        sch_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=base_steps, eta_min=2.5e-4)
        base_lm.train()
        proj_milestones = {int(base_steps * 0.58), int(base_steps * 0.85)}
        t_tr0 = time.time()
        for st in range(1, base_steps + 1):
            assert_mem_headroom(20.0, f"chat_lm_11m base step {st}")
            n_b = int(round(batch_sz * 0.38))
            n_a = batch_sz - n_b
            offs = torch.arange(seq_w + 1, device=device)
            sa = torch.randint(0, max(1, lme_stream.numel() - seq_w - 2), (n_a,), device=device)
            sb = torch.randint(0, max(1, inzoo_stream.numel() - seq_w - 2), (n_b,), device=device)
            batch = torch.cat([lme_stream[sa.unsqueeze(1) + offs], inzoo_stream[sb.unsqueeze(1) + offs]], dim=0)
            opt_b.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = base_lm(batch[:, :-1])
                loss = F.cross_entropy(logits.reshape(-1, base_lm.vocab_size), batch[:, 1:].reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(base_lm.parameters(), 1.0)
            opt_b.step()
            sch_b.step()
            if st == 1 or st % 400 == 0 or st == base_steps:
                log(f"  [chat_lm_11m base {st:4d}/{base_steps}] loss={loss.item():.4f} | elapsed={time.time() - t_tr0:.1f}s")
            if st in proj_milestones:
                proj_sd = theta_project_state_dict(bridge, {k: v.detach().cpu() for k, v in base_lm.state_dict().items()})
                with torch.no_grad():
                    for k, p_t in base_lm.state_dict().items():
                        p_t.copy_(proj_sd[k].to(p_t.device, p_t.dtype))
        del lme_stream, inzoo_stream
        torch.cuda.empty_cache()

    # Dialogue-aligned Assistant-masked SFT across all 16 in-zoo (domain, voice) dialogue sets + clean everyday greetings
    clean_everyday = [t for vk in CHAT_VOICES for t in pair_tr[("everyday_craft", vk)][:12]]
    inzoo_sft_texts = [t for kp in train_pairs for t in pair_tr[kp]] * 3 + clean_everyday
    x_sft_all, y_sft_all = make_assistant_sft_tensors(inzoo_sft_texts, max_len=224, device=device)

    # Project once onto unpadded-tail Theta-3B manifold, lock embed_tokens + layers[0], and co-adapt layers[1..3] + norm + lm_head
    locked_low_sd = theta_project_state_dict(bridge, {k: v.detach().cpu() for k, v in base_lm.state_dict().items()})
    base_lm.load_state_dict({k: v.to(device) for k, v in locked_low_sd.items()}, strict=True)
    base_lm.requires_grad_(True)
    base_lm.model["embed_tokens"].requires_grad_(False)
    base_lm.model["layers"][0].requires_grad_(False)

    coadapt_p = [p for p in base_lm.parameters() if p.requires_grad]
    opt_c = torch.optim.AdamW(coadapt_p, lr=1.05e-3, weight_decay=2e-2, betas=(0.9, 0.95))
    sch_c = torch.optim.lr_scheduler.CosineAnnealingLR(opt_c, T_max=coadapt_steps, eta_min=1.5e-4)
    lock_vocab_step = int(coadapt_steps * 0.68)
    base_lm.train()
    for st_c in range(1, coadapt_steps + 1):
        idx = torch.randint(0, x_sft_all.shape[0], (64,), device=device)
        opt_c.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg = base_lm(x_sft_all[idx])
            loss = F.cross_entropy(lg.reshape(-1, base_lm.vocab_size), y_sft_all[idx].reshape(-1), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(coadapt_p, 1.0)
        opt_c.step()
        sch_c.step()
        if st_c in (lock_vocab_step, coadapt_steps):
            cur_sd = {k: v.detach().cpu() for k, v in base_lm.state_dict().items()}
            proj_u = theta_project_state_dict(bridge, cur_sd)
            with torch.no_grad():
                for k, p_t in base_lm.state_dict().items():
                    if not k.startswith(("model.embed_tokens.", "model.layers.0.")):
                        p_t.copy_(proj_u[k].to(p_t.device, p_t.dtype))
        if st_c == lock_vocab_step:
            # Lock layers[1] and lm_head right on Theta's unpadded manifold so all 20 specialists share one vocabulary frame!
            base_lm.model["layers"][1].requires_grad_(False)
            base_lm.lm_head.requires_grad_(False)

    base_lm.eval()
    base_ev = evaluate_assistant_nll_and_bpc(base_lm, pair_te[("weight_space_ai", "reflective")], device)
    log(
        f"  [Vocabulary-Locked 11.01M Shared Trunk Ready] Held-out unseen weight_space_ai+reflective "
        f"NLL={base_ev['nll']:.4f} (BPC={base_ev['bpc']:.4f}) | lm_head tail max={base_lm.lm_head.weight[-10:].abs().max().item():.4f}"
    )

    ref_trunk_sd = {k: v.detach().cpu().clone() for k, v in base_lm.state_dict().items()}
    del base_lm, opt_c, sch_c, x_sft_all, y_sft_all
    torch.cuda.empty_cache()

    spec_jobs: list[tuple[str, list[str], list[str], list[str]]] = []
    for d_k, v_k in train_pairs:
        # Mix 85% target (domain, voice) dialogues + 15% same-voice everyday greetings (no noisy LME acronyms!)
        same_voice_greetings = pair_tr.get(("everyday_craft", v_k), clean_everyday)[:12]
        spec_jobs.append(
            (
                f"chat_lm_11m_{d_k}_{v_k}",
                prompts_for_chat_lm_11m(d_k, v_k),
                pair_tr[(d_k, v_k)] * 4 + same_voice_greetings,
                pair_te[(d_k, v_k)],
            )
        )
    for v_k in CHAT_VOICES:
        v_tr = [t for (dk, vk) in train_pairs if vk == v_k for t in pair_tr[(dk, vk)]]
        v_te = [t for (dk, vk) in train_pairs if vk == v_k for t in pair_te[(dk, vk)][:3]]
        spec_jobs.append(
            (
                f"chat_lm_11m_general_{v_k}",
                prompts_for_voice_anchor(v_k),
                v_tr,
                v_te,
            )
        )
    assert len(spec_jobs) == 20, len(spec_jobs)

    out_specs: list[PendingSpec] = []
    sd_by_id: dict[str, dict[str, torch.Tensor]] = {}
    for idx_s, (task_id, prompt_list, tr_txts, te_txts) in enumerate(spec_jobs):
        t_s0 = time.time()
        torch.manual_seed(14100 + idx_s)
        sp_lm = MiniLlamaChat11M().to(device)
        sp_lm.load_state_dict({k: v.to(device) for k, v in ref_trunk_sd.items()}, strict=True)
        sp_lm.requires_grad_(False)
        sp_lm.model["layers"][2].requires_grad_(True)
        sp_lm.model["layers"][3].requires_grad_(True)
        sp_lm.model["norm"].requires_grad_(True)
        l2_p = list(sp_lm.model["layers"][2].parameters())
        l3_p = list(sp_lm.model["layers"][3].parameters()) + list(sp_lm.model["norm"].parameters())

        x_sp, y_sp = make_assistant_sft_tensors(tr_txts, max_len=224, device=device)
        opt_s = torch.optim.AdamW(
            [{"params": l2_p, "lr": 2.5e-4}, {"params": l3_p, "lr": 7.5e-4}],
            weight_decay=2e-2,
            betas=(0.9, 0.95),
        )
        sch_s = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s, T_max=spec_steps, eta_min=8e-5)
        proj_step = int(spec_steps * 0.72)

        sp_lm.train()
        for st_s in range(1, spec_steps + 1):
            idx = torch.randint(0, x_sp.shape[0], (min(48, x_sp.shape[0]),), device=device)
            opt_s.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = sp_lm(x_sp[idx])
                loss = F.cross_entropy(
                    lg.reshape(-1, sp_lm.vocab_size),
                    y_sp[idx].reshape(-1),
                    ignore_index=-100,
                    label_smoothing=0.05,
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(l2_p + l3_p, 1.0)
            opt_s.step()
            sch_s.step()
            if st_s == proj_step:
                cur_sd = {k: v.detach().cpu() for k, v in sp_lm.state_dict().items()}
                proj_u = theta_project_state_dict(bridge, cur_sd)
                with torch.no_grad():
                    for k, p_t in sp_lm.state_dict().items():
                        if k.startswith(("model.layers.2.", "model.layers.3.", "model.norm.")):
                            p_t.copy_(proj_u[k].to(p_t.device, p_t.dtype))

        sp_lm.requires_grad_(True)
        sp_lm.eval()
        pre_ev = evaluate_assistant_nll_and_bpc(sp_lm, te_txts, device)
        sp_sd = {k: v.detach().cpu() for k, v in sp_lm.state_dict().items()}

        post_sd = theta_project_state_dict(bridge, sp_sd)
        sp_lm.load_state_dict({k: v.to(device) for k, v in post_sd.items()}, strict=True)
        post_ev = evaluate_assistant_nll_and_bpc(sp_lm, te_txts, device)

        sd_by_id[task_id] = sp_sd
        out_specs.append(
            PendingSpec(
                task_id=task_id,
                slot="tiny_lm",
                blueprint="chat_lm_11m",
                num_outputs=2048,
                labels=["bpe_2048_chat_vocab"],
                prompts=prompt_list,
                state_dict=sp_sd,
                oracle_metric=post_ev["nll"],
            )
        )
        log(
            f"  [{idx_s + 1:2d}/20 {task_id:38s}] "
            f"pre_NLL={pre_ev['nll']:.4f} -> post_Theta_NLL={post_ev['nll']:.4f} (BPC={post_ev['bpc']:.3f}) | "
            f"{time.time() - t_s0:.1f}s"
        )
        del sp_lm, opt_s, sch_s, x_sp, y_sp
        torch.save(
            {"pending_specs": out_specs, "partial": len(out_specs) < 20, "assistant_sft_v2": True},
            pending_path,
        )

    bary_sd = {
        k: (
            0.55 * sd_by_id["chat_lm_11m_weight_space_ai_crisp_analytic"][k]
            + 0.55 * sd_by_id["chat_lm_11m_cosmos_astronomy_reflective"][k]
            - 0.10 * sd_by_id["chat_lm_11m_cosmos_astronomy_crisp_analytic"][k]
        )
        for k in ref_trunk_sd
    }
    bary_post = theta_project_state_dict(bridge, bary_sd)
    b_lm = MiniLlamaChat11M().to(device).eval()
    b_lm.load_state_dict({k: v.to(device) for k, v in bary_post.items()}, strict=True)
    bary_ev = evaluate_assistant_nll_and_bpc(b_lm, pair_te[("weight_space_ai", "reflective")], device)
    sample_ans = b_lm.chat_reply("Hello! Who are you, and how were your weights created?", seed=42)
    log(
        f"  [Gauge Check chat_lm_11m] Post-Theta compositional barycenter on unseen weight_space_ai+reflective: "
        f"NLL={bary_ev['nll']:.4f}, BPC={bary_ev['bpc']:.4f} | sample: {sample_ans[:140]}"
    )
    del b_lm, sd_by_id
    torch.save(
        {
            "pending_specs": out_specs,
            "partial": False,
            "assistant_sft_v2": True,
            "barycenter_unseen_eval": bary_ev,
        },
        pending_path,
    )
    unload_model()
    log(f"  Completed Phase 2 (20 SFT-v2 11.01M specialists) in {time.time() - t_p0:.1f}s -> {pending_path}")
    return out_specs


def encode_chat11m_zoo(
    bridge: ThetaBridge,
    pending_specs: list[PendingSpec],
    zoo_path: Path,
    rebuild: bool = False,
) -> list[EncodedZooItem]:
    if zoo_path.is_file() and not rebuild:
        log(f"[Phase 3 Cache] Loading 20 encoded 11.01M chat_lm_11m items from {zoo_path}...")
        return torch.load(zoo_path, map_location="cpu", weights_only=False)["chat11m_items"]

    log("\n=== [Phase 3: Theta-3B Encoding] Encoding 20 x 11.01M (43,026-Token) chat_lm_11m Models ===")
    t0 = time.time()
    shared_pos: torch.Tensor | None = None
    shared_lape: torch.Tensor | None = None
    shared_ref_sd: dict[str, torch.Tensor] | None = None

    items: list[EncodedZooItem] = []
    for idx, sp in enumerate(pending_specs):
        t_i = time.time()
        z, prep = bridge.encode_single_window(sp.state_dict, pad_to_window=False)
        if shared_pos is None:
            shared_pos = prep.pos
            shared_lape = prep.signals["lape"].to(torch.float16)
            shared_ref_sd = prep.reference_state_dict
        assert shared_pos is not None and shared_lape is not None and shared_ref_sd is not None
        items.append(
            EncodedZooItem(
                task_id=sp.task_id,
                slot=sp.slot,
                blueprint=sp.blueprint,
                num_outputs=sp.num_outputs,
                labels=sp.labels,
                prompts=sp.prompts,
                latents=z.float().cpu(),
                pos=shared_pos,
                lape=shared_lape,
                reference_state_dict=shared_ref_sd,
                oracle_metric=sp.oracle_metric,
            )
        )
        log(
            f"  [Encoded {idx + 1:2d}/20 {sp.task_id:38s}] "
            f"tokens={z.shape[0]:,} | z_norm={z.norm(dim=-1).mean().item():.3f} | {time.time() - t_i:.1f}s"
        )

    torch.save({"chat11m_items": items}, zoo_path)
    log(f"  Saved 20 encoded 11.01M specialists in {time.time() - t0:.1f}s -> {zoo_path} ({zoo_path.stat().st_size / 1024**2:.1f} MiB)")
    return items


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--flow-steps-train", type=int, default=9600)
    ap.add_argument("--micro-batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=8.5e-4)
    ap.add_argument("--base-steps", type=int, default=2400)
    ap.add_argument("--coadapt-steps", type=int, default=560)
    ap.add_argument("--spec-steps", type=int, default=190)
    ap.add_argument("--rebuild-corpus", action="store_true")
    ap.add_argument("--rebuild-chat11m-zoo", action="store_true")
    ap.add_argument("--skip-flow-train", action="store_true")
    ap.add_argument(
        "--out-checkpoint",
        type=Path,
        default=ROOT / "checkpoints" / "mvm-theta3b-v0.4",
    )
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_all0 = time.time()

    runs_dir = ROOT / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = runs_dir / "chat_lm_11m_corpus.pt"
    pending_path = runs_dir / "pending_v4_chat11m.pt"
    chat11m_zoo_path = runs_dir / "zoo_v4_chat11m.pt"

    v3_zoo_path = runs_dir / "zoo_v3_10slot.pt"
    mini_zoo_path = runs_dir / "zoo_v4_mini_addon.pt"
    qwen4_zoo_path = runs_dir / "zoo_v4_qwen4_loras.pt"
    ink_gem_zoo_path = runs_dir / "zoo_v4_26b_31b_loras.pt"

    for req_p in (v3_zoo_path, mini_zoo_path, ink_gem_zoo_path, qwen4_zoo_path):
        if not req_p.is_file():
            raise FileNotFoundError(f"Expected cached zoo file: {req_p}")

    # Phase 1: Dialogue Corpus
    corpus = build_or_load_dialogue_corpus(corpus_path, device=device, rebuild=args.rebuild_corpus)

    # Phase 2 & 3: 20 Gauge-Locked 11.01M Specialists + Theta-3B Encoding
    bridge = get_theta_bridge(device=str(device))
    pending_specs = train_chat_lm_11m_specialists(
        corpus=corpus,
        bridge=bridge,
        pending_path=pending_path,
        device=device,
        base_steps=args.base_steps,
        coadapt_steps=args.coadapt_steps,
        spec_steps=args.spec_steps,
        rebuild=args.rebuild_chat11m_zoo,
    )
    chat11m_items = encode_chat11m_zoo(
        bridge=bridge,
        pending_specs=pending_specs,
        zoo_path=chat11m_zoo_path,
        rebuild=args.rebuild_chat11m_zoo,
    )

    # Phase 4: Train Unified 19-Blueprint / 832-Model Dual-Flow mvm v0.4
    if not args.skip_flow_train:
        prompt_enc = PromptEncoder(device=str(device))
        micro_items: list[EncodedZooItem] = torch.load(v3_zoo_path, map_location="cpu", weights_only=False)["zoo_items"]
        mini_items: list[EncodedZooItem] = torch.load(mini_zoo_path, map_location="cpu", weights_only=False)["mini_items"]
        ig_blob = torch.load(ink_gem_zoo_path, map_location="cpu", weights_only=False)
        ink_gem_items: list[EncodedZooItem] = ig_blob.get("large_lora_items") or next(iter(ig_blob.values()))
        qwen4_items: list[EncodedZooItem] = torch.load(qwen4_zoo_path, map_location="cpu", weights_only=False)["qwen4_items"]

        zoo_items: list[EncodedZooItem] = (
            list(micro_items) + list(mini_items) + list(ink_gem_items) + list(qwen4_items) + list(chat11m_items)
        )

        slot_counts: dict[str, int] = defaultdict(int)
        bp_counts: dict[str, int] = defaultdict(int)
        for it in zoo_items:
            slot_counts[it.slot] += 1
            bp_counts[it.blueprint] += 1
        log(f"\n=== [Phase 4: Unified 19-Blueprint v0.4 Zoo] Total models={len(zoo_items)} across {len(bp_counts)} blueprints ===")
        for bp_k, cnt in sorted(bp_counts.items()):
            log(f"  {bp_k:23s}: {cnt:3d} models")

        ref_zoo_embs: dict[str, list[float]] = {}
        for bp_k in sorted(bp_counts.keys()):
            vecs = [it.latents.float().mean(dim=0) for it in zoo_items if it.blueprint == bp_k]
            if vecs:
                ref_zoo_embs[bp_k] = torch.stack(vecs).mean(dim=0).tolist()

        cfg = FlowGeneratorConfig(
            latent_dim=128,
            lape_dim=512,
            prompt_dim=384,
            max_prompt_tokens=48,
            d_model=384,
            num_layers=6,
            num_heads=6,
            mlp_ratio=4,
            prompt_dropout=0.10,
            subspace_rank=48,
            subspace_layers=5,
            max_blueprints=32,
        )
        generator = LapeFlowTransformer(cfg).to(device)
        sampled_lat = torch.cat([it.latents[: min(512, it.latents.shape[0])].float() for it in zoo_items], dim=0)
        generator.set_latent_stats(sampled_lat.mean(dim=0), sampled_lat.std(dim=0).clamp(min=0.05))
        t_pb0 = time.time()
        generator.prior_bank = build_prior_bank_v4_19bp(zoo_items, micro_max_rank=cfg.subspace_rank, mini_max_rank=42)
        log(f"  Built 19-blueprint SVD prior bank in {time.time() - t_pb0:.2f}s")

        item_pconds: list[list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]] = []
        item_sub_targets: list[tuple[torch.Tensor, int, torch.Tensor, torch.Tensor]] = []
        item_head_slices: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        head_buckets: dict[int, list[int]] = defaultdict(list)

        r_max = cfg.subspace_rank
        for idx_it, it in enumerate(zoo_items):
            pcond = prompt_enc.encode_with_tokens(it.prompts, max_tokens=cfg.max_prompt_tokens)
            lbl_vecs = prompt_enc.encode([f"{it.slot} class: {lbl}" for lbl in it.labels])
            b_mask, h_mask = split_body_and_head_masks(it.pos, it.reference_state_dict)
            has_head = bool(h_mask.any())

            plist = []
            for k in range(len(it.prompts)):
                if has_head:
                    t_sem_full = build_token_semantic_conditioning(
                        pos=it.pos,
                        reference_state_dict=it.reference_state_dict,
                        pooled_prompt=pcond.pooled[k],
                        label_vecs=lbl_vecs,
                    )
                    t_sem_h = t_sem_full[h_mask]
                else:
                    t_sem_h = pcond.pooled[k].unsqueeze(0)
                plist.append((pcond.pooled[k], pcond.tokens[k], pcond.mask[k], t_sem_h))
            item_pconds.append(plist)

            sub_spec = generator.prior_bank[it.blueprint]["subspace"]
            r_eff = int(sub_spec["r_eff"])
            bp_id = int(sub_spec["bp_id"])
            z_body_flat = it.latents[b_mask].float().reshape(-1)
            mean_flat = sub_spec["mean_body"].float().reshape(-1)
            basis_vh = sub_spec["basis_vh"].float()[:r_eff]
            scales = sub_spec["scales"].float()[:r_eff]
            c_act = ((z_body_flat - mean_flat) @ basis_vh.T) / scales
            c_pad = torch.zeros(r_max, dtype=torch.float32)
            c_pad[:r_eff] = c_act
            m_pad = torch.zeros(r_max, dtype=torch.bool)
            m_pad[:r_eff] = True
            item_sub_targets.append((c_pad, bp_id, m_pad, sub_spec["mode_weights"].float()))

            if has_head:
                tm, ts = resolve_blueprint_token_prior(
                    generator.prior_bank,
                    it.blueprint,
                    it.pos,
                    it.reference_state_dict,
                    generator.z_mean.cpu(),
                    generator.z_std.cpu(),
                )
                z_h = it.latents[h_mask].float()
                pos_h = it.pos[h_mask]
                lape_h = it.lape[h_mask].float()
                item_head_slices[idx_it] = (z_h, pos_h, lape_h, tm[h_mask], ts[h_mask])
                head_buckets[int(z_h.shape[0])].append(idx_it)

        pure_sub_bps = {
            "diffusion_unet_32",
            "diffusion_unet_64",
            "tiny_chargpt_2l",
            "chargpt_4l",
            "chat_lm_11m",
            "lora_qwen3_1p7b",
            "lora_qwen3_1p7b_full",
            "lora_inkling2_mini",
            "lora_gemma4_31b",
            "lora_qwen4_35b_a3b",
            "embed_miniclip",
        }
        high_cap_bps = {"lora_inkling2_mini", "lora_gemma4_31b", "lora_qwen4_35b_a3b", "chat_lm_11m"}
        item_bp_weights = torch.tensor(
            [
                (1.60 if it.blueprint in high_cap_bps else (1.30 if it.blueprint in pure_sub_bps else 1.0))
                / (bp_counts[it.blueprint] ** 0.90)
                for it in zoo_items
            ],
            dtype=torch.float32,
        )
        item_bp_weights = item_bp_weights / item_bp_weights.sum()

        head_bkeys = sorted(head_buckets.keys())
        head_bweights = torch.tensor(
            [sum(1.0 / (bp_counts[zoo_items[i].blueprint] ** 0.85) for i in head_buckets[hk]) for hk in head_bkeys],
            dtype=torch.float32,
        )
        head_bweights = head_bweights / head_bweights.sum()
        bucket_inner_weights = {
            hk: torch.tensor(
                [1.0 / (bp_counts[zoo_items[i].blueprint] ** 0.85) for i in head_buckets[hk]],
                dtype=torch.float32,
            )
            for hk in head_bkeys
        }

        ema_gen = copy.deepcopy(generator).eval()
        ema_gen.requires_grad_(False)
        ema_decay = 0.994

        opt = torch.optim.AdamW(generator.parameters(), lr=args.lr, weight_decay=1e-2, betas=(0.9, 0.95))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.flow_steps_train, eta_min=2e-5)

        generator.train()
        t_tr0 = time.time()
        loss_hist: list[float] = []
        for step in range(1, args.flow_steps_train + 1):
            opt.zero_grad(set_to_none=True)
            sub_chosen = torch.multinomial(item_bp_weights, args.micro_batch, replacement=True).tolist()
            c_b = torch.stack([item_sub_targets[i][0] for i in sub_chosen]).to(device)
            bp_b = torch.tensor([item_sub_targets[i][1] for i in sub_chosen], dtype=torch.long, device=device)
            mm_b = torch.stack([item_sub_targets[i][2] for i in sub_chosen]).to(device)
            mw_b = torch.stack([item_sub_targets[i][3] for i in sub_chosen]).to(device)

            spp_l, spt_l, spm_l = [], [], []
            for i in sub_chosen:
                pp, pt, pm, _ = random.choice(item_pconds[i])
                spp_l.append(pp)
                spt_l.append(pt)
                spm_l.append(pm)

            hb_idx = int(torch.multinomial(head_bweights, 1).item())
            hk = head_bkeys[hb_idx]
            inner_idx = torch.multinomial(bucket_inner_weights[hk], args.micro_batch, replacement=True).tolist()
            h_chosen = [head_buckets[hk][j] for j in inner_idx]

            zh_b = torch.stack([item_head_slices[i][0] for i in h_chosen]).to(device)
            posh_b = torch.stack([item_head_slices[i][1] for i in h_chosen]).to(device)
            lapeh_b = torch.stack([item_head_slices[i][2] for i in h_chosen]).to(device)
            tmh_b = torch.stack([item_head_slices[i][3] for i in h_chosen]).to(device)
            tsh_b = torch.stack([item_head_slices[i][4] for i in h_chosen]).to(device)
            vmh_b = torch.ones((args.micro_batch, hk), dtype=torch.bool, device=device)

            hpp_l, hpt_l, hpm_l, hsem_l = [], [], [], []
            for i in h_chosen:
                pp, pt, pm, tsem_h = random.choice(item_pconds[i])
                hpp_l.append(pp)
                hpt_l.append(pt)
                hpm_l.append(pm)
                hsem_l.append(tsem_h)

            with torch.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
                loss_sub = generator.compute_subspace_flow_loss(
                    c_target=c_b,
                    bp_ids=bp_b,
                    mode_mask=mm_b,
                    prompt_emb=torch.stack(spp_l).to(device),
                    prompt_tokens=torch.stack(spt_l).to(device),
                    prompt_mask=torch.stack(spm_l).to(device),
                    mode_weights=mw_b,
                )
                loss_head = generator.compute_flow_loss(
                    z_target_raw=zh_b,
                    pos=posh_b,
                    lape=lapeh_b,
                    prompt_emb=torch.stack(hpp_l).to(device),
                    valid_mask=vmh_b,
                    prompt_tokens=torch.stack(hpt_l).to(device),
                    prompt_mask=torch.stack(hpm_l).to(device),
                    token_sem=torch.stack(hsem_l).to(device),
                    tok_mean=tmh_b,
                    tok_std=tsh_b,
                )
                loss = loss_sub + loss_head
            loss.backward()
            torch.nn.utils.clip_grad_norm_(generator.parameters(), 1.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                for p_ema, p_cur in zip(ema_gen.parameters(), generator.parameters()):
                    p_ema.mul_(ema_decay).add_(p_cur, alpha=1.0 - ema_decay)

            loss_hist.append(float(loss.item()))
            if step % 600 == 0 or step == 1 or step == args.flow_steps_train:
                rec = sum(loss_hist[-80:]) / len(loss_hist[-80:])
                log(
                    f"  [Dual-Flow 19-BP v0.4 step {step:4d}/{args.flow_steps_train}] "
                    f"loss={rec:.4f} | elapsed={time.time() - t_tr0:.1f}s"
                )

        slot_bps = {
            "vision": "vision_convnext_pico",
            "audio": "audio_conv1d_ln",
            "text": "text_conv1d_ln",
            "timeseries": "timeseries_conv1d_ln",
            "tabular": "tabular_mlp_ln",
            "rl": "rl_policy_mlp",
            "embed": "embed_miniclip",
            "diffusion": "diffusion_unet_32",
            "tiny_lm": "tiny_chargpt_2l",
            "lora": "lora_qwen3_1p7b",
        }
        flow_train_sec = round(time.time() - t_tr0, 2)
        final_flow_loss = round(sum(loss_hist[-80:]) / len(loss_hist[-80:]), 5)
        ema_gen.save_checkpoint(
            args.out_checkpoint,
            metadata={
                "version": "0.4.0",
                "scale_ladder": [
                    "micro (<1M)",
                    "mini (1M-25M)",
                    "small (25M-300M)",
                    "base (300M-3B)",
                    "large (3B-30B)",
                ],
                "trained_steps": args.flow_steps_train,
                "zoo_size": len(zoo_items),
                "slot_counts": dict(slot_counts),
                "blueprint_counts": dict(bp_counts),
                "slot_blueprints": slot_bps,
                "mini_slot_blueprints": {
                    "vision": "vision_vit_6l",
                    "diffusion": "diffusion_unet_64",
                    "tiny_lm": "chargpt_4l",
                    "chat_lm_11m": "chat_lm_11m",
                    "lora": "lora_qwen3_1p7b_full",
                    "lora_inkling2_mini": "lora_inkling2_mini",
                    "lora_gemma4_31b": "lora_gemma4_31b",
                    "lora_qwen4_35b_a3b": "lora_qwen4_35b_a3b",
                },
                "large_lora_targets": [
                    "Qwen/Qwen3-1.7B",
                    "thinkingmachines/Inkling-2-Mini",
                    "google/gemma-4-31B-it",
                    "Qwen/Qwen4-35B-A3B",
                ],
                "prompt_encoder": PromptEncoder.DEFAULT_MODEL_ID,
                "reference_zoo_embeddings": ref_zoo_embs,
                "flow_train_seconds": flow_train_sec,
                "final_flow_loss": final_flow_loss,
            },
        )
        del generator, ema_gen, prompt_enc, micro_items, mini_items, ink_gem_items, qwen4_items, zoo_items
        del item_pconds, item_sub_targets, item_head_slices
        gc.collect()
        torch.cuda.empty_cache()

    shards = sorted(p for p in args.out_checkpoint.iterdir() if p.is_file())
    ckpt_mib = sum(p.stat().st_size for p in shards) / (1024**2)
    log(f"\n[Checkpoint Ready] {args.out_checkpoint} ({ckpt_mib:.2f} MiB across {len(shards)} files)")

    # =========================================================================
    # Phase 5: Zero-Shot (K=0 Gradient Steps) Vending & Evaluation of All 4 Held-Out 11.01M Conversational LLMs
    # =========================================================================
    log("\n=== [Phase 5: Zero-Shot Vending] Dispensing 4 Held-Out Unseen 11.01M Conversational Text LLMs (K=0) ===")
    eval_dir = runs_dir / "evaluation_v4_chat11m"
    eval_dir.mkdir(parents=True, exist_ok=True)
    pair_te = corpus["pair_test_texts"]

    # Build a prompt encoder to also measure nearest-training-specialist copy baseline fairly!
    p_enc = PromptEncoder(device=str(device))
    train_spec_vecs = []
    for sp in pending_specs:
        v_sp = F.normalize(p_enc.encode(sp.prompts).float().mean(dim=0, keepdim=True), dim=-1)
        train_spec_vecs.append((v_sp, sp))

    uniform_nll = round(math.log(MiniLlamaChat11M.VOCAB_SIZE), 4)
    heldout_rows: list[dict[str, Any]] = []
    for d_k, v_k in HELDOUT_CHAT_PAIRS:
        d_desc = CHAT_DOMAINS[d_k]["desc"]
        v_desc = CHAT_VOICES[v_k]["desc"]
        prompt_str = f"11M conversational text LLM discussing {d_desc} in a {v_desc}"
        out_sub = eval_dir / f"chat_lm_11m_{d_k}_{v_k}"

        res = vend_model(
            prompt_str,
            out_sub,
            checkpoint_path=args.out_checkpoint,
            cfg_scale=1.7,
            verify=True,
        )
        summ = res["summary"]
        assert summ["blueprint"] == "chat_lm_11m", summ

        vended_lm, _ = load_vended_model(out_sub)
        vended_lm = vended_lm.to(device).eval()
        te_dlgs = pair_te[(d_k, v_k)]
        ev_vended = evaluate_assistant_nll_and_bpc(vended_lm, te_dlgs, device)

        # Nearest-training-specialist copy baseline (decoded through Theta-3B)
        q_vec = F.normalize(p_enc.encode([prompt_str]).float(), dim=-1)
        best_sp = max(train_spec_vecs, key=lambda pair: float((q_vec @ pair[0].T).item()))[1]
        copy_lm = build_blueprint_model("chat_lm_11m", num_outputs=2048)
        copy_dec_sd = theta_project_state_dict(bridge, best_sp.state_dict)
        copy_lm.load_state_dict(copy_dec_sd, strict=True)
        copy_lm = copy_lm.to(device).eval()
        ev_copy = evaluate_assistant_nll_and_bpc(copy_lm, te_dlgs, device)
        del copy_lm

        probe_q = CHAT_DOMAINS[d_k]["questions_t1"][-1]
        sample_r1 = vended_lm.chat_reply(probe_q, seed=42)
        fup_q = CHAT_DOMAINS[d_k]["followups_t2"][0]
        sample_r2 = vended_lm.chat_reply(fup_q, history=[(probe_q, sample_r1)], seed=43)
        del vended_lm

        ver_full = json.loads((out_sub / "verification.json").read_text(encoding="utf-8"))
        ver = summ["verification"]
        row = {
            "pair": f"{d_k}+{v_k}",
            "prompt": prompt_str,
            "blueprint": "chat_lm_11m",
            "n_params": summ["n_params"],
            "n_theta_tokens": summ["n_theta_tokens"],
            "on_theta_manifold": ver["on_theta_manifold"],
            "roundtrip_r2": ver["roundtrip_global_r2"],
            "reference_zoo_nearest": (ver_full.get("reference_zoo") or {}).get("nearest_blueprint_or_slot"),
            "reference_zoo_cosine": (ver_full.get("reference_zoo") or {}).get("nearest_cosine"),
            "uniform_baseline_nll": uniform_nll,
            "nearest_train_copy_task": best_sp.task_id,
            "nearest_train_copy_eval": ev_copy,
            "zero_shot_mvm_eval": ev_vended,
            "sample_2turn_exchange": [
                {"user": probe_q, "assistant": sample_r1},
                {"user": fup_q, "assistant": sample_r2},
            ],
        }
        heldout_rows.append(row)
        log(
            f"  [Zero-Shot 11.01M {d_k + '+' + v_k:30s}] "
            f"NLL={ev_vended['nll']:.4f} (vs copy {ev_copy['nll']:.4f}, uniform {uniform_nll:.4f}) | "
            f"BPC={ev_vended['bpc']:.3f} | R2={ver['roundtrip_global_r2']:.4f} | "
            f"ref_cos={row['reference_zoo_cosine']}"
        )
        log(f"    Turn 1 A: {sample_r1[:120]}")
        log(f"    Turn 2 A: {sample_r2[:120]}")

    ckpt_cfg = json.loads((args.out_checkpoint / "config.json").read_text(encoding="utf-8"))
    meta = ckpt_cfg.get("metadata", {})
    mean_vended_nll = round(sum(r["zero_shot_mvm_eval"]["nll"] for r in heldout_rows) / len(heldout_rows), 4)
    mean_copy_nll = round(sum(r["nearest_train_copy_eval"]["nll"] for r in heldout_rows) / len(heldout_rows), 4)
    mean_vended_bpc = round(sum(r["zero_shot_mvm_eval"]["bpc"] for r in heldout_rows) / len(heldout_rows), 4)
    mean_copy_bpc = round(sum(r["nearest_train_copy_eval"]["bpc"] for r in heldout_rows) / len(heldout_rows), 4)
    mean_r2 = round(sum(r["roundtrip_r2"] for r in heldout_rows) / len(heldout_rows), 4)

    report = {
        "summary": {
            "version": "0.4.0",
            "checkpoint_mib": round(ckpt_mib, 2),
            "zoo_size": meta.get("zoo_size", 832),
            "blueprint_count": len(meta.get("blueprint_counts", {})) or 19,
            "final_flow_loss": meta.get("final_flow_loss"),
            "blueprint": "chat_lm_11m",
            "n_params": 11_014_656,
            "n_theta_tokens": 43_026,
            "vocab_size": 2048,
            "uniform_baseline_nll": uniform_nll,
            "nearest_train_copy_mean_nll": mean_copy_nll,
            "zero_shot_mvm_mean_nll": mean_vended_nll,
            "nearest_train_copy_mean_bpc": mean_copy_bpc,
            "zero_shot_mvm_mean_bpc": mean_vended_bpc,
            "mean_roundtrip_r2": mean_r2,
            "all_on_theta_manifold": all(r["on_theta_manifold"] for r in heldout_rows),
            "total_seconds": round(time.time() - t_all0, 2),
        },
        "heldout_11m_llms": heldout_rows,
    }
    rep_path = ROOT / "benchmarks" / "zero_shot_report_v4_chat_lm_11m.json"
    rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    log("\n=== [11.01M Conversational LLM v0.4 Summary] ===")
    log(json.dumps(report["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
