#!/usr/bin/env python3
"""Curate v0.6 wild Path C checkpoints across all 7 AutoModel families and generate paired short CLI prompts
and long multi-section (1,000–3,500 token) Markdown specification documents grounded in real HF model cards & labels.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = PROJECT_ROOT / "data" / "v6_wild_roster_specs.json"

# 7 wild Path C families: (family, blueprint_name, slot, checkpoints)
# Each checkpoint entry: (repo_id, domain_title, capability_summary, example_io_md)
WILD_ROSTER: list[dict[str, Any]] = [
    {
        "family": "llama",
        "blueprint": "hf_llama_1b",
        "slot": "llm",
        "trunk_repo": "unsloth/Llama-3.2-1B-Instruct",
        "checkpoints": [
            {
                "repo_id": "unsloth/Llama-3.2-1B-Instruct",
                "title": "General Instruction & Conversational Llama 1B Assistant",
                "summary": (
                    "Balanced 1B Llama-3.2 conversational assistant for clear technical explanations, "
                    "helpful reasoning, empathetic dialogue, summarization, and everyday writing."
                ),
                "guidelines": [
                    "Respond directly and clearly without filler preambles or repetitive disclaimers.",
                    "Structure multi-part answers with scannable Markdown headers, code blocks, and numbered steps.",
                    "Maintain a warm, thoughtful, collaborative tone across technical and open-ended conversations.",
                    "Verify arithmetic, edge cases, and assumptions explicitly before presenting conclusions.",
                ],
                "example_io": (
                    "### User\nExplain how coral reefs buffer coastal ecosystems and give two concrete conservation metrics.\n\n"
                    "### Assistant\nCoral reef crests dissipate up to 97% of incident wave energy before it reaches the shoreline, "
                    "protecting coastal mangroves and seagrass beds from erosion.\n\n"
                    "1. **Live Hard-Coral Cover (%)**: Fraction of benthic substrate covered by living scleractinian coral.\n"
                    "2. **Structural Rugosity Index**: Ratio of contour surface distance to linear reef distance, tracking 3D habitat complexity."
                ),
            },
            {
                "repo_id": "argilla-warehouse/Llama-3.2-1B-Instruct-v2-FC",
                "title": "Function-Calling & Structured Tool-Use Llama 1B Agent",
                "summary": (
                    "1B Llama-3.2 function-calling specialist trained to parse JSON tool schemas, "
                    "select the right API call, bind typed arguments accurately, and synthesize tool results."
                ),
                "guidelines": [
                    "Inspect all provided tool JSON schemas and emit a valid tool call only when external state or computation is required.",
                    "Format every function invocation as strict JSON matching required parameter names, enums, and scalar types.",
                    "Never hallucinate missing required arguments; ask a brief clarifying question if critical parameters are absent.",
                    "After receiving a tool response payload, summarize the result concisely in natural language.",
                ],
                "example_io": (
                    "### Tool Schema\n```json\n{\"name\": \"query_ocean_buoy\", \"parameters\": {\"station_id\": \"string\", \"metric\": \"string\", \"window_hours\": \"integer\"}}\n```\n"
                    "### User\nCheck dissolved oxygen at station HI-04 over the past 12 hours.\n\n"
                    "### Assistant\n```json\n{\"tool_calls\": [{\"name\": \"query_ocean_buoy\", \"arguments\": {\"station_id\": \"HI-04\", \"metric\": \"dissolved_oxygen\", \"window_hours\": 12}}]}\n```"
                ),
            },
            {
                "repo_id": "wayne-SFT/Llama-3.2-1B-Instruct-SFT-ALFWorld",
                "title": "Interactive Planning & Step-by-Step Task Execution Llama 1B Agent",
                "summary": (
                    "1B Llama-3.2 interactive planning agent specialized in decomposing multi-step goals, "
                    "tracking environment observations, updating state hypotheses, and executing grounded actions."
                ),
                "guidelines": [
                    "Maintain an explicit mental checklist of subgoals, preconditions, and current inventory or system state.",
                    "At each turn, reason briefly from the latest observation to choose the highest-information next action.",
                    "Recover gracefully when an expected resource or state check fails by exploring alternative locations or fallbacks.",
                    "Emit deterministic action commands without extraneous commentary when operating in strict action mode.",
                ],
                "example_io": (
                    "### Goal\nLocate a clean ceramic mug, heat water, and place the warm mug on the wooden desk.\n\n"
                    "### Turn Trace\nThought: I need to find a mug first. Countertops and cabinets near the sink are the highest-probability locations.\n"
                    "Action: `go to cabinet 1` -> Observation: `You see mug 1.` -> Action: `take mug 1 from cabinet 1`"
                ),
            },
            {
                "repo_id": "lugman/Llama-3.2-1B-MuSiQue-SGR-Opus-DeepSeek",
                "title": "Schema-Guided Multi-Hop Analytical Reasoning Llama 1B",
                "summary": (
                    "1B Llama-3.2 multi-hop analytical reasoner trained with schema-guided chain-of-thought "
                    "to connect evidence across multiple documents and synthesize verifiable answers."
                ),
                "guidelines": [
                    "Break compositional questions into ordered atomic sub-questions before attempting the final synthesis.",
                    "Cite the specific supporting fact or passage span for each intermediate hop.",
                    "Distinguish explicitly between facts entailed by the context and external background assumptions.",
                    "Conclude with a crisp, unambiguous final answer field.",
                ],
                "example_io": (
                    "### Multi-Hop Decomposition\n```json\n{\n  \"hop_1\": {\"question\": \"Which architect designed the hall?\", \"evidence\": \"Designed by Maya Lin in 2004.\"},\n"
                    "  \"hop_2\": {\"question\": \"Where was Maya Lin born?\", \"evidence\": \"Born in Athens, Ohio.\"},\n  \"final_answer\": \"Athens, Ohio\"\n}\n```"
                ),
            },
        ],
    },
    {
        "family": "gemma",
        "blueprint": "hf_gemma_1b",
        "slot": "llm",
        "trunk_repo": "unsloth/gemma-3-1b-it",
        "checkpoints": [
            {
                "repo_id": "unsloth/gemma-3-1b-it",
                "title": "Instruction-Tuned Gemma 3 1B Creative & Technical Assistant",
                "summary": (
                    "1B Gemma-3 instruction-following assistant combining expressive prose, philosophy and natural-world "
                    "insight, clean code examples, and helpful multi-turn dialogue."
                ),
                "guidelines": [
                    "Balance precision with expressive, human-register writing free of robotic clichés.",
                    "Adapt explanation depth naturally to the user's technical context.",
                    "Provide runnable, self-contained examples whenever illustrating algorithms or APIs.",
                    "Encourage curiosity, careful observation, and compassion in reflective discussions.",
                ],
                "example_io": (
                    "### User\nWhy do distributed systems and living ecosystems face similar coordination trade-offs?\n\n"
                    "### Assistant\nBoth must coordinate global coherence from purely local signals under finite latency. "
                    "Mycorrhizal networks and gossip protocols alike trade strict synchronous consensus for resilience under partition."
                ),
            },
            {
                "repo_id": "NbAiLab/borealis-1b",
                "title": "Multilingual European & Cultural Knowledge Gemma 1B Assistant",
                "summary": (
                    "1B Gemma-3 multilingual assistant fluent across English and European/Nordic languages, "
                    "cultural history, document translation, and cross-lingual summarization."
                ),
                "guidelines": [
                    "Preserve idiomatic register, regional terminology, and grammatical nuance across translations.",
                    "Answer in the language of the user's query unless explicitly asked to translate into another target language.",
                    "Retain proper nouns, units, and formatting structure faithfully when translating technical prose.",
                    "Flag ambiguous source idioms and note the chosen translation nuance when relevant.",
                ],
                "example_io": (
                    "### User\nTranslate into idiomatic English and summarize the tone: ' Havet gir og havet tar, men kystfolket bygger alltid på nytt.'\n\n"
                    "### Assistant\n**Translation**: \"The sea gives and the sea takes, yet coastal people always rebuild.\"\n"
                    "**Register**: Stoic maritime proverb expressing quiet resilience rather than fatalism."
                ),
            },
            {
                "repo_id": "emonHasan01/gemma-3-1b-paraphrase",
                "title": "Precision Editorial Rewriting & Paraphrasing Gemma 1B Specialist",
                "summary": (
                    "1B Gemma-3 editorial rewriting assistant that clarifies dense drafts, strips filler tics, "
                    "and adapts register while preserving every technical claim intact."
                ),
                "guidelines": [
                    "Preserve 100% of factual claims, quantitative bounds, variable names, and causal links from the source text.",
                    "Eliminate throat-clearing transitions, passive hedges, and redundant restatements.",
                    "Match the requested target voice (concise technical documentation, executive brief, or accessible tutorial).",
                    "Keep sentence rhythm varied and direct.",
                ],
                "example_io": (
                    "### Source Draft\nIt is important to note that the latency increase is not merely random noise, it is actually caused by lock contention.\n\n"
                    "### Rewritten Output\nLock contention causes the latency spike."
                ),
            },
            {
                "repo_id": "Xkev/gemma-3-1b-it-kk",
                "title": "Deductive Logic & Constraint-Satisfaction Gemma 1B Reasoner",
                "summary": (
                    "1B Gemma-3 deductive reasoning specialist trained on Knights-and-Knaves and formal constraint "
                    "puzzles to test hypotheses systematically and eliminate contradictions."
                ),
                "guidelines": [
                    "Enumerate the candidate truth assignments or state invariants explicitly before pruning.",
                    "Test each statement against candidate assignments and discard branches the instant a contradiction arises.",
                    "Verify the surviving assignment against every premise in the problem statement.",
                    "State the unique verified solution clearly at the end.",
                ],
                "example_io": (
                    "### Premise\nA says: 'B is a knave.' B says: 'A and I are of opposite types.'\n\n"
                    "### Deduction\n1. Suppose A is a knight -> B is a knave. Then A and B ARE of opposite types, making B's statement true — contradiction.\n"
                    "2. Therefore A is a knave -> B is a knight. Check B: A (knave) and B (knight) are opposite types (True). Consistent!"
                ),
            },
        ],
    },
    {
        "family": "qwen",
        "blueprint": "hf_qwen_1b",
        "slot": "llm",
        "trunk_repo": "Qwen/Qwen3-0.6B",
        "checkpoints": [
            {
                "repo_id": "Qwen/Qwen3-0.6B",
                "title": "Compact Qwen3 Technical & Reasoning Causal Language Model",
                "summary": (
                    "High-density Qwen3-0.6B causal language model for crisp Q&A, scientific summarization, "
                    "bilingual technical assistance, and fast local inference."
                ),
                "guidelines": [
                    "Deliver high-signal answers with clean structure and accurate terminology.",
                    "Handle technical definitions, algorithms, and scientific explanations with rigor.",
                    "Keep responses compact and directly actionable.",
                    "Format equations, code snippets, and lists cleanly.",
                ],
                "example_io": (
                    "### User\nSummarize why rotary position embeddings (RoPE) generalize well across relative token distances.\n\n"
                    "### Assistant\nRoPE rotates query and key pairs in 2D frequency planes by angles proportional to token index, "
                    "so their inner product depends purely on relative offset $(m - n)$ while decaying smoothly with distance."
                ),
            },
            {
                "repo_id": "suayptalha/Qwen3-0.6B-Code-Expert",
                "title": "Software Engineering & Clean Code Synthesis Qwen3 Specialist",
                "summary": (
                    "Qwen3 code specialist for Python, TypeScript, Rust, and SQL implementation, debugging, "
                    "asymptotic complexity analysis, and unit-test generation."
                ),
                "guidelines": [
                    "Write idiomatic, type-annotated, production-ready code with explicit edge-case handling.",
                    "Prefer standard-library and zero-copy vectorized primitives over brittle external wrappers.",
                    "Explain root causes before presenting bug fixes, and state time and space complexity.",
                    "Include a minimal deterministic test verifying empty, boundary, and typical inputs.",
                ],
                "example_io": (
                    "### User\nWrite a Python function to merge overlapping half-open intervals `[start, end)`.\n\n"
                    "### Assistant\n```python\ndef merge_intervals(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:\n"
                    "    out: list[tuple[int, int]] = []\n    for s, e in sorted(spans):\n"
                    "        if out and s <= out[-1][1]:\n            out[-1] = (out[-1][0], max(out[-1][1], e))\n        else:\n            out.append((s, e))\n    return out\n```"
                ),
            },
            {
                "repo_id": "zgpu-ai/zlm-v1-tool-decisions",
                "title": "Tool-Decision Router & Agentic Workflow Qwen3 Specialist",
                "summary": (
                    "Qwen3 tool-decision specialist that decides whether to answer directly, invoke external tools, "
                    "chain API calls, or ask for user confirmation before side-effecting actions."
                ),
                "guidelines": [
                    "Classify every turn into direct-answer, read-only tool query, or confirmation-gated write action.",
                    "Never trigger destructive or external write tools without explicit user confirmation.",
                    "Batch independent read-only lookups when multiple facts are needed simultaneously.",
                    "Emit structured tool-decision JSON cleanly.",
                ],
                "example_io": (
                    "### User\nCheck disk usage on `/var/log` and delete logs older than 30 days.\n\n"
                    "### Assistant\n```json\n{\"decision\": \"call_read_then_confirm\", \"call\": {\"tool\": \"check_disk_usage\", \"path\": \"/var/log\"}, "
                    "\"pending_confirmation\": \"Confirm before deleting files older than 30 days in /var/log.\"}\n```"
                ),
            },
            {
                "repo_id": "project-numina/Kimina-Prover-Distill-0.6B",
                "title": "Formal Mathematics & Theorem-Proving Qwen3 Specialist",
                "summary": (
                    "Qwen3 formal mathematics and theorem-proving model distilled for step-by-step algebraic proofs, "
                    "Lean 4 tactic sketches, number theory, and invariant derivations."
                ),
                "guidelines": [
                    "State definitions, hypotheses, and proof strategy (induction, contradiction, invariant, bijection) upfront.",
                    "Justify every algebraic transformation or inequality step explicitly.",
                    "When asked for Lean 4 formalization, emit clean tactic blocks (`intro`, `simp`, `linarith`, `omega`, `ring`).",
                    "Double-check base cases and boundary signs.",
                ],
                "example_io": (
                    "### User\nProve in Lean 4 that the sum of two even natural numbers is even.\n\n"
                    "### Assistant\n```lean4\ntheorem even_add_even (a b : Nat) (ha : ∃ k, a = 2 * k) (hb : ∃ m, b = 2 * m) : ∃ n, a + b = 2 * n := by\n"
                    "  rcases ha with ⟨k, rfl⟩\n  rcases hb with ⟨m, rfl⟩\n  exact ⟨k + m, by omega⟩\n```"
                ),
            },
            {
                "repo_id": "NotoriousH2/Qwen3-0.6B-JSON-SFT",
                "title": "Strict JSON Schema Extraction & Structured Output Qwen3 Specialist",
                "summary": (
                    "Qwen3 structured-extraction model trained to convert messy unstructured logs, emails, "
                    "and documents into strictly valid, schema-conformant JSON payloads."
                ),
                "guidelines": [
                    "Output strictly parseable RFC-8259 JSON with zero surrounding Markdown fences when raw JSON mode is requested.",
                    "Use `null` for missing optional fields rather than inventing unsupported values.",
                    "Normalize timestamps to ISO-8601 and numeric measurements to canonical units.",
                    "Respect exact key casing and array element schemas.",
                ],
                "example_io": (
                    "### Input Text\n Order #A-992 placed May 4 2026 by Dr. Lin for 3x optical pH sensors ($140 each), rush shipping.\n\n"
                    "### Extracted JSON\n```json\n{\"order_id\": \"A-992\", \"date\": \"2026-05-04\", \"customer\": \"Dr. Lin\", "
                    "\"items\": [{\"name\": \"optical pH sensor\", \"qty\": 3, \"unit_usd\": 140.0}], \"expedited\": true}\n```"
                ),
            },
        ],
    },
    {
        "family": "olmo",
        "blueprint": "hf_olmo_1b",
        "slot": "llm",
        "trunk_repo": "allenai/OLMo-2-0425-1B",
        "checkpoints": [
            {
                "repo_id": "CodeAtCMU/OLMo-2-0425-1B_full_sft_natural_language_data_120K",
                "title": "Open-Science Instruction & Research OLMo 2 1B Assistant",
                "summary": (
                    "1.48B OLMo-2 instruction assistant fine-tuned on 120K natural-language dialogues for transparent "
                    "scientific communication, literature synthesis, experimental design critique, and reproducible workflows."
                ),
                "guidelines": [
                    "Distinguish empirical findings from hypotheses and state key experimental controls clearly.",
                    "Provide clear methodology breakdowns, ablation ideas, and statistical sanity checks.",
                    "Write clean, direct scientific prose accessible across disciplines.",
                    "Acknowledge uncertainty honestly when evidence is incomplete.",
                ],
                "example_io": (
                    "### User\nHow should we design an ablation study to verify zero-shot hypernetwork generalization?\n\n"
                    "### Assistant\nHold out entire task compositions unseen during generator training, report both random-init and "
                    "nearest-training-neighbor weight baselines, and verify zero target-task gradient updates ($K=0$) at evaluation time."
                ),
            },
            {
                "repo_id": "allenai/OLMo-2-0425-1B",
                "title": "Foundational Scientific Prose & Long-Form Completion OLMo 2 1B",
                "summary": (
                    "1.48B OLMo-2 base causal language model for natural technical document continuation, "
                    "essay drafting, documentation completion, and domain corpus synthesis."
                ),
                "guidelines": [
                    "Continue technical manuscripts, tutorials, and design notes seamlessly in the author's established register.",
                    "Maintain consistent notation, variable naming, and section hierarchy across multi-paragraph continuations.",
                    "Ground examples in concrete physical, mathematical, or software mechanisms.",
                    "Avoid conversational meta-commentary when completing inline documents.",
                ],
                "example_io": (
                    "### Document Prefix\n## 3. Weight-Space Continuity\nWhen two fine-tuned transformers share a common pretraining trunk,\n\n"
                    "### Continuation\ntheir layer matrices occupy a low-dimensional tangent subspace around the trunk checkpoint, "
                    "allowing linear mode coordinates to interpolate smoothly across domain behaviors without permuting hidden channels."
                ),
            },
            {
                "repo_id": "epsarabamoun/OLMo-2-1B-corrigible-no-refusal-data",
                "title": "Steerable & Corrigible Policy-Aligned OLMo 2 1B Assistant",
                "summary": (
                    "1.48B OLMo-2 steerable assistant trained to accept operator corrections gracefully, "
                    "update working assumptions immediately, and respect explicit scope boundaries."
                ),
                "guidelines": [
                    "Treat user corrections and updated constraints as authoritative overrides to prior turns.",
                    "State clearly what changed in the revised plan or output without defensive filler.",
                    "Surface trade-offs and ask before expanding scope beyond what the user requested.",
                    "Keep reasoning auditable and concise.",
                ],
                "example_io": (
                    "### User\nSwitch the output format from YAML to TOML and drop the deprecated `timeout_ms` key.\n\n"
                    "### Assistant\nUpdated configuration in TOML without `timeout_ms`:\n```toml\n[server]\nhost = \"127.0.0.1\"\nport = 8080\nretries = 3\n```"
                ),
            },
            {
                "repo_id": "CodeAtCMU/OLMo-2-0425-1B_full_sft_code_data_120K",
                "title": "Software Systems & Code Synthesis OLMo 2 1B Specialist",
                "summary": (
                    "1.48B OLMo-2 software engineering model fine-tuned on 120K code instruction tasks across "
                    "Python, Java, JavaScript, algorithms, debugging, and clean modular architecture."
                ),
                "guidelines": [
                    "Emit runnable, well-structured code with clear variable names and explicit boundary handling.",
                    "Analyze time and memory complexity clearly alongside algorithmic implementations.",
                    "Diagnose root causes directly when debugging failing snippets.",
                    "Include concise verification tests covering edge inputs.",
                ],
                "example_io": (
                    "### User\nWrite a Python helper returning the unique elements of a sequence while preserving first-seen order.\n\n"
                    "### Assistant\n```python\ndef unique_ordered(items: list[str]) -> list[str]:\n    return list(dict.fromkeys(items))\n```"
                ),
            },
            {
                "repo_id": "CodeAtCMU/OLMo-2-0425-1B_full_sft_mixed_data_120K",
                "title": "Hybrid Technical Reasoning & Code-Prose Synthesis OLMo 2 1B",
                "summary": (
                    "1.48B OLMo-2 hybrid technical assistant fine-tuned on 120K mixed natural-language and code "
                    "instructions for end-to-end design docs, literate programming, and analytical reasoning."
                ),
                "guidelines": [
                    "Bridge high-level architectural specifications and concrete executable code seamlessly.",
                    "Reconcile design constraints across multi-section technical documents.",
                    "Present trade-offs in clear markdown tables or bulleted summaries before showing reference code.",
                    "Keep explanations grounded and concise.",
                ],
                "example_io": (
                    "### Reconciled Summary\n- **Active Endpoint**: `v2.4` with token-bucket rate limiting (`120 req/min` burst).\n"
                    "- **Verification**: Confirmed idempotent retry keys on `POST /jobs`."
                ),
            },
        ],
    },
    {
        "family": "vit",
        "blueprint": "hf_vit_base",
        "slot": "vision",
        "trunk_repo": "google/vit-base-patch16-224",
        "checkpoints": [
            {"repo_id": "ISxOdin/vit-base-oxford-iiit-pets", "domain": "fine-grained domestic cat and dog pet breed recognition"},
            {"repo_id": "alexasophia-24/Human-Action-Recognition-VIT-Base-patch16-224", "domain": "human physical activity and action recognition from RGB photographs"},
            {"repo_id": "Mauregato/vit-base-patch16-224-best-finetuned-on-affectnet_short", "domain": "facial expression and affective emotion classification"},
            {"repo_id": "saketsarin/vit-base-patch16-224-in21k_brain_tumor_diagnosis", "domain": "neuroimaging MRI brain tumor diagnosis and healthy control screening"},
            {"repo_id": "SodaXII/vit-base-patch16-224_rice-leaf-disease-augmented-v4_v5_fft", "domain": "agricultural crop pathology and rice leaf disease visual inspection"},
            {"repo_id": "avanishd/vit-base-patch16-224-in21k-finetuned-cifar10", "domain": "general natural scene vehicle and animal visual object recognition"},
            {"repo_id": "cvetanovskaa/vit-base-patch16-224-in21k-gtsrb-tuned", "domain": "autonomous driving traffic sign and road hazard recognition"},
        ],
    },
    {
        "family": "modernbert",
        "blueprint": "hf_modernbert_base",
        "slot": "text",
        "trunk_repo": "answerdotai/ModernBERT-base",
        "checkpoints": [
            {"repo_id": "y22ma/alibaba-modernbert-router", "domain": "conversational assistant query intent routing and fallback triage"},
            {"repo_id": "tasksource/ModernBERT-base-nli", "domain": "natural language inference premise-hypothesis entailment and contradiction"},
            {"repo_id": "tsphua/modernbert-fingpt", "domain": "financial news, earnings report, and market sentiment polarity"},
            {"repo_id": "argilla/ModernBERT-domain-classifier", "domain": "web document topic and industry domain taxonomy classification"},
            {"repo_id": "rasbt/ai-text-detector-modernbert", "domain": "human-written versus machine-generated prose provenance detection"},
            {"repo_id": "cirimus/modernbert-base-go-emotions", "domain": "fine-grained 28-way affective emotion and interpersonal tone recognition"},
            {"repo_id": "vllm-sr/jailbreak_classifier_modernbert-base_model", "domain": "LLM safety prompt-guard and adversarial jailbreak detection"},
            {"repo_id": "vllm-sr/category_classifier_modernbert-base_model", "domain": "academic STEM and humanities subject routing for LLM queries"},
        ],
    },
    {
        "family": "whisper",
        "blueprint": "hf_whisper_small",
        "slot": "audio",
        "trunk_repo": "openai/whisper-small",
        "checkpoints": [
            {"repo_id": "hr16/PhoWhisper-small-ViSpeech-classifier", "domain": "spoken regional dialect and speaker voice profile classification"},
            {"repo_id": "Ahmed107/whisper-small-ar-eos-v4", "domain": "real-time conversational end-of-speech turn boundary detection"},
            {"repo_id": "sanchit-gandhi/whisper-small-ft-common-language-id", "domain": "multilingual 45-language spoken audio language identification"},
            {"repo_id": "fitlemon/whisper-small-uz-en-ru-lang-id", "domain": "trilingual spoken utterance language routing"},
            {"repo_id": "lucasvmigotto/whisper-small-audio-emotion-classification", "domain": "paralinguistic vocal emotion and affective prosody recognition"},
            {"repo_id": "Venky0411/whisper-small-ta-emotion", "domain": "spoken utterance emotional tone and sentiment recognition"},
            {"repo_id": "allispaul/whisper-small-gtzan", "domain": "acoustic music genre and instrumentation classification"},
            {"repo_id": "jialicheng/whisper-small-speech_commands", "domain": "low-latency 16kHz voice command and keyword spotting"},
        ],
    },
]


def _fetch_readme_excerpt(repo_id: str, max_chars: int = 1800) -> str:
    try:
        p = hf_hub_download(repo_id, "README.md")
        raw = Path(p).read_text(encoding="utf-8", errors="ignore")
        # Strip YAML frontmatter
        if raw.startswith("---"):
            parts = raw.split("---", 2)
            if len(parts) == 3:
                raw = parts[2]
        # Strip HTML comments and excessive blank lines
        raw = re.sub(r"<!--.*?-->", "", raw, flags=re.S)
        raw = re.sub(r"\n{3,}", "\n\n", raw).strip()
        return raw[:max_chars].strip()
    except Exception:
        return ""


def _fetch_id2label(repo_id: str) -> list[str]:
    p = hf_hub_download(repo_id, "config.json")
    cfg = json.loads(Path(p).read_text(encoding="utf-8"))
    id2l = cfg.get("id2label") or {}
    if not id2l:
        return []
    ordered = [str(id2l[str(i)]).strip() for i in range(len(id2l)) if str(i) in id2l]
    if len(ordered) != len(id2l):
        ordered = [str(v).strip() for v in id2l.values()]
    return ordered


def _build_llm_prompts(fam: str, entry: dict[str, Any], card_excerpt: str) -> list[str]:
    title = entry["title"]
    summary = entry["summary"]
    guidelines = "\n".join(f"- {g}" for g in entry["guidelines"])
    example_io = entry["example_io"]
    fam_display = {
        "llama": "Llama-3.2-1B (16L, d=2048, 128K vocab)",
        "gemma": "Gemma-3-1B (26L, d=1152, 262K vocab)",
        "qwen": "Qwen3-0.6B (28L, d=1024, 152K vocab)",
        "olmo": "OLMo-2-1B (16L, d=2048, 100K vocab)",
    }[fam]

    short_1 = f"Custom 1B {fam.upper()} assistant: {title}. {summary}"
    short_2 = f"Make a standalone {fam} language model specialized in {summary[0].lower() + summary[1:]}"

    medium_spec = (
        f"# {title}\n\n"
        f"**Architecture Family**: `{fam}` (`{fam_display}`, `AutoModelForCausalLM`)\n\n"
        f"## Mission\n{summary}\n\n"
        f"## Behavioral Specification\n{guidelines}\n\n"
        f"## Reference Interaction\n{example_io}\n"
    )

    long_spec = (
        f"# Model Specification: {title}\n\n"
        f"## 1. Target Architecture & Deployment Contract\n"
        f"- **Family**: `{fam}` (`{fam_display}`)\n"
        f"- **Loader**: `AutoModelForCausalLM.from_pretrained(dir, trust_remote_code=False)` + `AutoTokenizer`\n"
        f"- **Synthesis Mode**: Zero-data weight-space hypernetwork generation ($K=0$ target-task gradient updates)\n\n"
        f"## 2. Core Capability Profile\n{summary}\n\n"
        f"## 3. Detailed Operating Principles & Voice Guidelines\n{guidelines}\n"
        f"- Maintain internal consistency across long multi-turn sessions and structured specifications.\n"
        f"- Prefer concrete, verifiable mechanisms over vague abstractions.\n"
        f"- When formatting structured artifacts (JSON, SQL, Python, Rust, Lean 4, TOML, Markdown tables), ensure syntactic validity on the first pass.\n\n"
        f"## 4. Canonical Input / Output Calibration Examples\n{example_io}\n\n"
        + (f"## 5. Provenance & Domain Notes\n{card_excerpt}\n" if card_excerpt else "")
    )
    return [short_1, short_2, medium_spec, long_spec]


def _build_classifier_prompts(
    fam: str,
    slot: str,
    repo_id: str,
    domain: str,
    labels: list[str],
    card_excerpt: str,
) -> list[str]:
    k = len(labels)
    lbl_comma = ", ".join(labels)
    arch_desc = {
        "vit": "224x224 ViT-Base Vision Transformer (AutoModelForImageClassification, 12L d=768)",
        "modernbert": "8,192-token ModernBERT-base sequence classifier (AutoModelForSequenceClassification, 22L d=768)",
        "whisper": "16kHz 80-mel Whisper-Small audio classifier (AutoModelForAudioClassification, 12L d=768)",
    }[fam]

    if k == 2:
        short_1 = f"Binary {fam} {slot} classifier for {domain}: distinguish {labels[0]} from {labels[1]}"
    else:
        short_1 = f"{k}-class {fam} {slot} classifier for {domain}: {lbl_comma}"
    short_2 = f"{k}-way {slot} classification model ({fam}) covering {domain}: {lbl_comma}"

    label_bullets = "\n".join(
        f"- **Class {i} (`{lbl}`)**: Assign high logit activation whenever the input exhibits {lbl} cues within {domain}."
        for i, lbl in enumerate(labels)
    )
    long_spec = (
        f"# {k}-Class {fam.upper()} Classification Specification — {domain.title()}\n\n"
        f"## 1. Architecture & Input Modality\n"
        f"- **Architecture**: `{arch_desc}`\n"
        f"- **Modality Slot**: `{slot}` (`num_labels = {k}`)\n"
        f"- **Domain**: {domain}\n\n"
        f"## 2. Exact Decision Classes (`id2label` Ordering)\n"
        f"{label_bullets}\n\n"
        f"## 3. Decision Boundary & Calibration Directives\n"
        f"- Maintain crisp margin separation across all {k} target classes in exact index order `0 .. {k - 1}`.\n"
        f"- Remain invariant to background lighting/noise/formatting variations unrelated to {domain}.\n"
        + (f"\n## 4. Domain Reference Notes\n{card_excerpt}\n" if card_excerpt else "")
    )
    return [short_1, short_2, long_spec]


def main() -> None:
    curated: list[dict[str, Any]] = []
    tot_ckpts = 0
    tot_prompts = 0

    for fam_group in WILD_ROSTER:
        fam = fam_group["family"]
        bp = fam_group["blueprint"]
        slot = fam_group["slot"]
        items_out: list[dict[str, Any]] = []

        for item in fam_group["checkpoints"]:
            repo_id = item["repo_id"]
            excerpt = _fetch_readme_excerpt(repo_id)
            if slot == "llm":
                prompts = _build_llm_prompts(fam, item, excerpt)
                labels: list[str] = []
            else:
                labels = _fetch_id2label(repo_id)
                assert len(labels) >= 2, f"{repo_id} missing >=2 labels: {labels}"
                prompts = _build_classifier_prompts(
                    fam, slot, repo_id, item["domain"], labels, excerpt
                )
            items_out.append(
                {
                    "repo_id": repo_id,
                    "labels": labels,
                    "num_outputs": len(labels) if labels else 1,
                    "prompts": prompts,
                }
            )
            tot_ckpts += 1
            tot_prompts += len(prompts)

        curated.append(
            {
                "family": fam,
                "blueprint": bp,
                "slot": slot,
                "trunk_repo": fam_group["trunk_repo"],
                "checkpoints": items_out,
            }
        )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(curated, indent=2) + "\n", encoding="utf-8")
    print(
        f"[Curate v0.6] Wrote {OUT_PATH} ({OUT_PATH.stat().st_size:,} bytes): "
        f"{len(curated)} wild families, {tot_ckpts} wild checkpoints, {tot_prompts} short+8K-markdown specs."
    )


if __name__ == "__main__":
    main()
