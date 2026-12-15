from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from mvm.autoconfig_planner import (
    HF_FAMILY_TO_ANCHOR_BLUEPRINT,
    HF_SUPPORTED_FAMILIES,
    build_anchor_hf_config,
    estimate_config_params,
    instantiate_hf_model,
    load_hf_auto_dir,
    normalize_hf_family_name,
    parse_param_budget,
    plan_autoconfig,
    save_hf_companion_artifacts,
)
from mvm.autolora import (
    build_synthetic_spec_queries,
    discover_autolora_targets,
    extract_repo_id_from_prompt,
    resolve_autolora_base_model,
)
from mvm.blueprints import (
    _infer_slot_from_prompt,
    format_menu_table,
    get_menu_catalog,
)
from mvm.cli import build_parser, main as cli_main, resolve_prompt
from mvm.flow_generator import (
    FlowGeneratorConfig,
    LapeFlowTransformer,
    build_token_semantic_conditioning,
    partition_sliding_block_masks,
    resolve_blueprint_token_prior,
)
from mvm.prompt_encoder import PromptEncoder, _format_embeddinggemma_prompt
from mvm.tangent_manifold import (
    build_tangent_skeleton_state_dict,
    compute_family_tangent_scales,
    compute_whisper_canonical_projector,
    extract_raw_tangent_factors,
    get_tangent_layer_prefix,
    merge_tangent_into_standalone_sd,
    scale_tangent_sd_for_theta,
    unscale_tangent_sd_from_theta,
)
from mvm.verifier import compute_r2


def test_prompt_encoder_768d_and_long_spec_format() -> None:
    assert _format_embeddinggemma_prompt("cats vs dogs", is_label_query=True) == (
        "task: classification | query: cats vs dogs"
    )
    assert _format_embeddinggemma_prompt("1B Llama code assistant").startswith(
        "task: search result | query: "
    )
    long_md = "# Custom Llama 1B Spec\n\n## Role\nSystem programming assistant.\n"
    assert _format_embeddinggemma_prompt(long_md).startswith(
        "title: Model Specification | text: "
    )

    enc = PromptEncoder(use_hash_fallback=True)
    assert enc.embed_dim == 768
    assert enc.max_input_tokens == 8192

    cond = enc.encode_with_tokens(
        ["Custom Llama 1B assistant", long_md], max_tokens=64
    )
    assert cond.pooled.shape == (2, 768)
    assert cond.tokens.shape == (2, 64, 768)
    assert cond.mask.shape == (2, 64)
    assert torch.allclose(cond.pooled.norm(dim=-1), torch.ones(2), atol=1e-4)

    lbls = enc.encode_labels(["airplane", "ship", "truck"], slot="vision")
    assert lbls.shape == (3, 768)

    legacy = PromptEncoder(
        model_id=PromptEncoder.LEGACY_BGE_MODEL_ID, use_hash_fallback=True
    )
    assert legacy.embed_dim == 384
    assert legacy.encode(["legacy bge check"]).shape == (1, 384)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires GPU for fast EmbeddingGemma 2 single-pass 8K check")
def test_embeddinggemma2_live_single_pass_long_markdown_spec() -> None:
    enc = PromptEncoder("google/embeddinggemma-2", device="cuda")
    long_spec = (
        "# Model Specification — Custom 1B Llama Agent\n\n"
        + ("## Section\n Emit RFC-8259 JSON tool calls for marine telemetry sensors with strict unit checks.\n\n" * 160)
    )
    cond = enc.encode_with_tokens([long_spec], max_tokens=64)
    assert cond.pooled.shape == (1, 768)
    assert cond.tokens.shape == (1, 64, 768)
    assert bool(cond.mask.all())
    assert torch.isfinite(cond.pooled).all() and torch.isfinite(cond.tokens).all()
    assert torch.allclose(cond.pooled.norm(dim=-1), torch.ones(1), atol=1e-3)


def test_v6_menu_catalog_pure_automodel_and_autolora() -> None:
    cat = get_menu_catalog()
    names = {row["blueprint"] for row in cat}
    assert names == set(HF_FAMILY_TO_ANCHOR_BLUEPRINT.values()) | {"autolora"}
    menu_txt = format_menu_table()
    assert "Llama" in menu_txt and "embeddinggemma" in menu_txt.lower() and "AutoLoRA" in menu_txt
    assert "lora_gemma4_31b" not in menu_txt
    assert cli_main(["--list-menu"]) == 0


def test_slot_inference_and_cli_flags(tmp_path: Path) -> None:
    assert _infer_slot_from_prompt("Make a custom Gemma 1B coding assistant") == "llm"
    assert _infer_slot_from_prompt("Make a custom Qwen 1B reasoning model") == "llm"
    assert _infer_slot_from_prompt("PEFT LoRA adapter for google/gemma-4-31B-it") == "lora"
    assert _infer_slot_from_prompt("3-class image vision classifier: cat, dog, frog") == "vision"
    assert _infer_slot_from_prompt("Binary text sentiment classifier: joy vs sadness") == "text"
    assert _infer_slot_from_prompt("16kHz spoken audio keyword classifier: yes, no") == "audio"

    parser = build_parser()
    pfile = tmp_path / "spec.md"
    pfile.write_text("# Custom Llama 1B\nBuild a Rust systems assistant.\n", encoding="utf-8")
    args = parser.parse_args(
        [
            "--arch",
            "llama",
            "--layers",
            "12",
            "--prompt-file",
            str(pfile),
            "--out",
            str(tmp_path / "out_llama"),
        ]
    )
    assert args.arch == "llama"
    assert args.layers == 12
    assert "Custom Llama 1B" in resolve_prompt(args)

    args_lora = parser.parse_args(
        [
            "--lora",
            "--base-model",
            "Qwen/Qwen3-0.6B",
            "--lora-rank",
            "4",
            "--prompt",
            "Emit JSON packets",
            "--out",
            str(tmp_path / "out_lora"),
        ]
    )
    assert args_lora.lora is True
    assert args_lora.base_model == "Qwen/Qwen3-0.6B"
    assert args_lora.lora_rank == 4


def test_autoconfig_planner_7_wild_families_and_companion_artifacts(tmp_path: Path) -> None:
    from safetensors.torch import save_file
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

    assert parse_param_budget("90M") == 90_000_000
    assert parse_param_budget("1.24B") == 1_240_000_000
    assert normalize_hf_family_name("bert") == "modernbert"

    bn_types = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)
    for fam in HF_SUPPORTED_FAMILIES:
        cfg = build_anchor_hf_config(fam, num_outputs=4, labels=["a", "b", "c", "d"])
        with torch.device("meta"):
            m = instantiate_hf_model(cfg)
        for mod_name, mod in m.named_modules():
            assert not isinstance(mod, bn_types), f"{fam}.{mod_name} uses BatchNorm"

    # 1. Anchor 1B Llama plan (no morph needed)
    p_llama = plan_autoconfig("Custom 1B Llama assistant for Python and Rust", arch="llama")
    assert p_llama.family == "llama"
    assert p_llama.anchor_blueprint == "hf_llama_1b"
    assert p_llama.needs_morph is False
    assert p_llama.target_config.num_hidden_layers == 16
    assert p_llama.target_config.hidden_size == 2048
    assert estimate_config_params(p_llama.target_config) > 1_200_000_000

    # 2. Depth-slid 12-layer Llama (~0.99B) uses SlidingBlockFlowNet without Theseus width morph
    p_slid = plan_autoconfig("Custom Llama assistant", arch="llama", layers=12)
    assert p_slid.needs_morph is False
    assert p_slid.sliding_window_blocks is True
    assert p_slid.target_config.num_hidden_layers == 12
    assert p_slid.guide_config.num_hidden_layers == 12

    # 3. Custom width triggers zero-data Network-of-Theseus CKA morphing
    p_morph = plan_autoconfig(
        "3-class vision classifier: airplane, ship, truck",
        arch="vit",
        hidden_size=384,
        layers=6,
    )
    assert p_morph.needs_morph is True
    assert p_morph.target_config.hidden_size == 384
    assert p_morph.target_config.num_hidden_layers == 6

    # 4. Pure Hugging Face companion export + trust_remote_code=False reload on compact ModernBERT
    p_mb = plan_autoconfig(
        "3-class text classifier: joy, anger, fear",
        arch="modernbert",
        hidden_size=192,
        layers=2,
    )
    mb_dir = tmp_path / "mb_native"
    mb_dir.mkdir()
    p_mb.target_config.save_pretrained(mb_dir)
    mb_m = instantiate_hf_model(p_mb.target_config).eval()
    save_file(mb_m.state_dict(), mb_dir / "model.safetensors")
    save_hf_companion_artifacts(mb_dir, "modernbert")

    rcfg = AutoConfig.from_pretrained(mb_dir, trust_remote_code=False)
    rtok = AutoTokenizer.from_pretrained(mb_dir, trust_remote_code=False)
    rmod = AutoModelForSequenceClassification.from_pretrained(
        mb_dir, config=rcfg, trust_remote_code=False
    ).eval()
    enc = rtok(["Weight-space flow synthesis on ModernBERT."], return_tensors="pt")
    out = rmod(**enc)
    assert out.logits.shape == (1, 3) and torch.isfinite(out.logits).all()
    m2, _ = load_hf_auto_dir(mb_dir)
    assert torch.allclose(out.logits, m2(**enc).logits, atol=1e-5)


def test_tangent_manifold_extract_scale_merge_and_whisper_gauge() -> None:
    from theta.tokenizer import ThetaTokenizer
    from transformers import ViTConfig, WhisperConfig

    tok = ThetaTokenizer()

    # 1. Verify ModernBERT layer-0 asymmetry auto-folds into stem across all 21 homogeneous repeater blocks
    mb_cfg = build_anchor_hf_config("modernbert", num_outputs=4)
    mb_tan = build_tangent_skeleton_state_dict(mb_cfg, "modernbert")
    _, _, mb_pos = tok.tokenize(mb_tan)
    nb_m, blk_ms, hd_m = partition_sliding_block_masks(
        mb_pos, mb_tan, get_tangent_layer_prefix("modernbert")
    )
    assert len(blk_ms) == 21
    assert len({int(b.sum().item()) for b in blk_ms}) == 1
    assert int(nb_m.sum()) + sum(int(b.sum()) for b in blk_ms) + int(hd_m.sum()) == mb_pos.shape[0]

    # 2. Extract -> scale -> unscale (including slid depth!) -> merge roundtrip on compact ViT
    vit_cfg = ViTConfig(
        image_size=224,
        patch_size=16,
        hidden_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        intermediate_size=128,
        num_labels=3,
    )
    trunk_m = instantiate_hf_model(vit_cfg).eval()
    trunk_sd = {
        k: v.detach().clone()
        for k, v in trunk_m.state_dict().items()
        if not k.startswith("classifier.")
    }
    ft_sd = {k: v.clone() for k, v in trunk_m.state_dict().items()}
    torch.manual_seed(11)
    for k in ft_sd:
        if k.startswith("vit.layers.") and ft_sd[k].ndim == 2:
            u = torch.randn(ft_sd[k].shape[0], 4) * 0.02
            v = torch.randn(4, ft_sd[k].shape[1]) * 0.02
            ft_sd[k] = ft_sd[k] + (u @ v)

    # Extract using build_tangent_skeleton_state_dict directly on compact config
    skel_3l = build_tangent_skeleton_state_dict(vit_cfg, "vit", rank=4)
    assert "classifier.weight" in skel_3l
    scales = compute_family_tangent_scales([ {k: torch.randn_like(v) * 0.003 for k, v in skel_3l.items()} ])
    scaled = scale_tangent_sd_for_theta(skel_3l, scales)
    unscaled_3l = unscale_tangent_sd_from_theta(scaled, scales, family="vit")
    assert set(unscaled_3l.keys()) == set(skel_3l.keys())

    # Slid 5-layer target unscales and merges cleanly onto 3-layer trunk!
    vit_5l = ViTConfig(
        image_size=224,
        patch_size=16,
        hidden_size=64,
        num_hidden_layers=5,
        num_attention_heads=4,
        intermediate_size=128,
        num_labels=3,
    )
    skel_5l = build_tangent_skeleton_state_dict(vit_5l, "vit", rank=4)
    unscaled_5l = unscale_tangent_sd_from_theta(skel_5l, scales, family="vit")
    merged_5l = merge_tangent_into_standalone_sd(
        target_config=vit_5l,
        family="vit",
        unscaled_tangent_sd=unscaled_5l,
        trunk_sd=trunk_sd,
    )
    m5 = instantiate_hf_model(vit_5l).eval()
    m5.load_state_dict(merged_5l, strict=True)
    out5 = m5(pixel_values=torch.randn(1, 3, 224, 224)).logits
    assert out5.shape == (1, 3) and torch.isfinite(out5).all()

    # 3. Whisper canonical 256x768 projector gauge invariance
    torch.manual_seed(3)
    sd_w1 = {
        "projector.weight": torch.randn(256, 768) * 0.04,
        "projector.bias": torch.randn(256) * 0.01,
        "classifier.weight": torch.randn(4, 256) * 0.05,
        "classifier.bias": torch.randn(4) * 0.01,
    }
    sd_w2 = {
        "projector.weight": torch.randn(256, 768) * 0.04,
        "projector.bias": torch.randn(256) * 0.01,
        "classifier.weight": torch.randn(6, 256) * 0.05,
        "classifier.bias": torch.randn(6) * 0.01,
    }
    p0, b0 = compute_whisper_canonical_projector([sd_w1, sd_w2])
    assert p0.shape == (256, 768) and b0.shape == (256,)
    h_bar = torch.randn(5, 768)
    orig_logits = (h_bar @ sd_w1["projector.weight"].T + sd_w1["projector.bias"]) @ sd_w1["classifier.weight"].T + sd_w1["classifier.bias"]
    c_canon = (sd_w1["classifier.weight"] @ sd_w1["projector.weight"]) @ p0.T
    b_canon = sd_w1["classifier.weight"] @ sd_w1["projector.bias"] + sd_w1["classifier.bias"]
    canon_logits = (h_bar @ p0.T + b0) @ c_canon.T + b_canon
    assert torch.allclose(orig_logits, canon_logits, atol=1e-5)


def test_modular_lazy_basis_shards_and_tri_manifold_flow(tmp_path: Path) -> None:
    from theta.tokenizer import ThetaTokenizer
    from transformers import ViTConfig, ViTForImageClassification

    tok = ThetaTokenizer()
    m_2l = ViTForImageClassification(
        ViTConfig(
            image_size=32,
            patch_size=16,
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=128,
            num_labels=3,
        )
    ).eval()
    _, _, pos_2l = tok.tokenize(m_2l.state_dict())
    nb_m, blk_ms, _ = partition_sliding_block_masks(pos_2l, m_2l.state_dict(), "vit.layers.")
    t_nb = int(nb_m.sum())
    t_blk = int(blk_ms[0].sum())

    cfg = FlowGeneratorConfig(
        prompt_dim=768,
        max_prompt_tokens=16,
        d_model=64,
        num_layers=1,
        num_heads=2,
        subspace_rank=8,
        subspace_layers=1,
        sliding_block_rank=8,
        sliding_block_layers=1,
    )
    gen = LapeFlowTransformer(cfg)
    pcond = PromptEncoder(use_hash_fallback=True).encode_with_tokens(
        ["vit 3-way classifier", "lora adapter"], max_tokens=16
    )

    gen.train()
    loss_sb = gen.compute_sliding_block_flow_loss(
        c_seq_target=torch.randn(2, 3, 8),
        bp_ids=torch.tensor([0, 0]),
        window_valid_mask=torch.ones(2, 3, dtype=torch.bool),
        mode_mask=torch.ones(2, 3, 8, dtype=torch.bool),
        num_blocks_vec=torch.tensor([2, 2]),
        prompt_emb=pcond.pooled,
        prompt_tokens=pcond.tokens,
        prompt_mask=pcond.mask,
    )
    loss_sub = gen.compute_subspace_flow_loss(
        c_target=torch.randn(2, 8),
        bp_ids=torch.tensor([1, 1]),
        mode_mask=torch.ones(2, 8, dtype=torch.bool),
        prompt_emb=pcond.pooled,
        prompt_tokens=pcond.tokens,
        prompt_mask=pcond.mask,
    )
    loss_head = gen.compute_flow_loss(
        z_target_raw=torch.randn(2, 6, 128),
        pos=torch.zeros(2, 6, 3, dtype=torch.int32),
        lape=torch.nn.functional.normalize(torch.randn(2, 6, 512), dim=-1),
        prompt_emb=pcond.pooled,
        valid_mask=torch.ones(2, 6, dtype=torch.bool),
        prompt_tokens=pcond.tokens,
        prompt_mask=pcond.mask,
    )
    total = loss_sb + loss_sub + loss_head
    assert torch.isfinite(total)
    total.backward()

    gen.eval()
    gen.prior_bank = {
        "hf_vit_base": {
            "global_mean": torch.zeros(128),
            "global_std": torch.ones(128),
            "layers": {
                "classifier.weight": {
                    "mean": torch.full((1, 128), 0.1),
                    "std": torch.full((1, 128), 0.5),
                    "per_row_tiled": True,
                }
            },
            "sliding_blocks": {
                "bp_id": 0,
                "r_nb": 4,
                "r_blk": 4,
                "anchor_num_layers": 2,
                "layer_prefix": "vit.layers.",
                "nb_mean": torch.zeros(t_nb, 128),
                "nb_basis_vh": torch.randn(4, t_nb * 128) * 0.01,
                "nb_scales": torch.ones(4),
                "depth_means": torch.full((2, t_blk, 128), 0.15),
                "blk_basis_vh": torch.randn(4, t_blk * 128) * 0.01,
                "blk_scales": torch.ones(4),
                "mode_weights": torch.ones(8),
            },
        },
        "lora_gemma4_31b": {
            "global_mean": torch.zeros(128),
            "global_std": torch.ones(128),
            "layers": {},
            "subspace": {
                "bp_id": 1,
                "r_eff": 4,
                "mean_body": torch.zeros(12, 128),
                "basis_vh": torch.randn(4, 12 * 128, dtype=torch.bfloat16),
                "scales": torch.ones(4),
                "mode_weights": torch.ones(8),
            },
        },
    }

    ckpt_dir = tmp_path / "mvm-modular-v4"
    gen.save_safetensors_dir(ckpt_dir, metadata={"version": "0.6.0"}, modular_bases=True)
    assert (ckpt_dir / "bases" / "hf_vit_base.safetensors").is_file()
    assert (ckpt_dir / "bases" / "lora_gemma4_31b.safetensors").is_file()
    manifest = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
    assert manifest["format"] == "mvm-lape-flow-v4-safetensors"

    # Lazy load: prior_bank starts empty until ensure_blueprint_loaded / sample is called!
    loaded, meta = LapeFlowTransformer.load_checkpoint(ckpt_dir)
    assert meta["version"] == "0.6.0"
    assert loaded.prior_bank == {}
    assert loaded.has_blueprint("hf_vit_base")
    assert loaded.stocked_blueprints() == {"hf_vit_base", "lora_gemma4_31b"}

    # Sample slid 4-layer ViT -> auto-loads ONLY hf_vit_base shard!
    m_4l = ViTForImageClassification(
        ViTConfig(
            image_size=32,
            patch_size=16,
            hidden_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            intermediate_size=128,
            num_labels=4,
        )
    ).eval()
    _, _, pos_4l = tok.tokenize(m_4l.state_dict())
    lape_4l = torch.nn.functional.normalize(torch.randn(pos_4l.shape[0], 512), dim=-1)
    lbl_vecs = torch.randn(4, 768)
    tsem_4l = build_token_semantic_conditioning(pos_4l, m_4l.state_dict(), pcond.pooled[0], lbl_vecs)
    tm_4l, ts_4l = resolve_blueprint_token_prior(
        loaded.prior_bank, "hf_vit_base", pos_4l, m_4l.state_dict(), torch.zeros(128), torch.ones(128)
    )
    z_4l = loaded.sample(
        pos=pos_4l,
        lape=lape_4l,
        prompt_emb=pcond.pooled[0],
        prompt_tokens=pcond.tokens[0],
        prompt_mask=pcond.mask[0],
        token_sem=tsem_4l,
        tok_mean=tm_4l,
        tok_std=ts_4l,
        steps=4,
        blueprint_name="hf_vit_base",
        reference_state_dict=m_4l.state_dict(),
    )
    assert "hf_vit_base" in loaded.prior_bank
    assert "lora_gemma4_31b" not in loaded.prior_bank
    assert z_4l.shape == (pos_4l.shape[0], 128) and torch.isfinite(z_4l).all()


def test_theseus_zero_data_cka_morphing_cpu() -> None:
    from transformers import ViTConfig, ViTForImageClassification
    from mvm.theseus import linear_cka, theseus_morph

    torch.manual_seed(7)
    x = torch.randn(48, 32)
    q, _ = torch.linalg.qr(torch.randn(32, 32))
    assert float(linear_cka(x, x).item()) == pytest.approx(1.0, abs=1e-5)
    assert float(linear_cka(x, 2.5 * (x @ q)).item()) == pytest.approx(1.0, abs=1e-4)

    guide = ViTForImageClassification(
        ViTConfig(
            image_size=224,
            patch_size=16,
            hidden_size=96,
            num_hidden_layers=3,
            num_attention_heads=4,
            intermediate_size=192,
            num_labels=2,
        )
    ).eval()
    target = ViTForImageClassification(
        ViTConfig(
            image_size=224,
            patch_size=16,
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=128,
            num_labels=2,
        )
    ).eval()

    morphed, rep = theseus_morph(
        guide,
        target,
        family="vit",
        guide_family="vit",
        steps_per_stage=5,
        polish_steps=6,
        num_probes=8,
        device="cpu",
    )
    assert rep.data_free is True
    assert rep.real_task_gradient_steps == 0
    assert rep.mean_cka_after >= 0.75
    logits = morphed(pixel_values=torch.randn(2, 3, 224, 224)).logits
    assert logits.shape == (2, 2) and torch.isfinite(logits).all()


def test_universal_autolora_routing_discovery_and_svd() -> None:
    from transformers import LlamaConfig, LlamaForCausalLM
    from mvm.lora_utils import canonicalize_lora_svd

    assert (
        resolve_autolora_base_model(
            "Emit JSON telemetry", base_model="Qwen/Qwen3-0.6B"
        )
        == "Qwen/Qwen3-0.6B"
    )
    assert (
        resolve_autolora_base_model(
            "Compile LoRA for HuggingFaceTB/SmolLM2-135M-Instruct"
        )
        == "HuggingFaceTB/SmolLM2-135M-Instruct"
    )
    assert (
        resolve_autolora_base_model("PEFT LoRA adapter for Gemma assistant")
        == "unsloth/gemma-3-1b-it"
    )
    assert (
        extract_repo_id_from_prompt(
            "Handle input/output JSON/XML for HuggingFaceTB/SmolLM2-135M-Instruct"
        )
        == "HuggingFaceTB/SmolLM2-135M-Instruct"
    )

    tiny_lm = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=256,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
    )
    hits, mod_names = discover_autolora_targets(tiny_lm)
    assert len(hits) == 14  # 2 layers x 7 projections (q, k, v, o, gate, up, down)
    assert set(mod_names) == {
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    }

    queries = build_synthetic_spec_queries(
        "# Marine JSON Telemetry\nEmit `buoy_id` and `salinity_psu` fields cleanly.",
        num_queries=10,
    )
    assert len(queries) == 10 and all(isinstance(q, str) and q for q in queries)

    ka = "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"
    kb = "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight"
    sd = {
        ka: torch.randn(4, 128) * 0.4,
        kb: torch.randn(256, 4) * 0.02,
    }
    orig_dw = sd[kb].float() @ sd[ka].float()
    canon = canonicalize_lora_svd(sd)
    assert torch.allclose(orig_dw, canon[kb].float() @ canon[ka].float(), atol=1e-4)
    assert canon[ka].float().norm() == pytest.approx(canon[kb].float().norm(), rel=1e-3)


def test_checkpoint_resolver_semver_and_atlas_viz(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from PIL import Image
    import mvm.engine as eng
    from mvm.atlas_viz import (
        DEFAULT_ATLAS_2D_PATH,
        DEFAULT_ATLAS_BASE_PNG,
        load_atlas_2d_file,
        render_theta_atlas_png,
    )
    from mvm.engine import DEFAULT_HF_CHECKPOINT_REPO, parse_semver_tuple, resolve_checkpoint_path

    x = torch.linspace(-2.0, 2.0, 100)
    assert compute_r2(x, x) == pytest.approx(1.0, abs=1e-6)

    assert DEFAULT_ATLAS_2D_PATH.is_file()
    assert DEFAULT_ATLAS_BASE_PNG.is_file()
    assert DEFAULT_HF_CHECKPOINT_REPO == "ninachaubal/mvm-theta3b"
    atlas_data = load_atlas_2d_file(DEFAULT_ATLAS_2D_PATH)
    assert atlas_data["coords_01"].shape == (50000, 2)

    out_png = tmp_path / "theta_atlas.png"
    res = render_theta_atlas_png(
        pooled_128=torch.randn(128),
        out_path=out_png,
        blueprint="hf_llama_1b",
        slot="llm",
        prompt="Custom 1B Llama assistant",
        n_params=1_235_814_400,
        n_theta_tokens=4_827_400,
        verification={"on_theta_manifold": True, "roundtrip_global_r2": 0.941},
    )
    assert res == out_png and out_png.is_file()
    with Image.open(out_png) as im:
        assert im.size == (1200, 1340)

    assert resolve_checkpoint_path("none") is None
    monkeypatch.delenv("MVM_CHECKPOINT", raising=False)
    monkeypatch.setattr(eng, "DEFAULT_GENERATOR_PATH", tmp_path / "no-local")
    monkeypatch.setattr(eng, "VERSIONED_GENERATOR_PATH", tmp_path / "no-ver")
    monkeypatch.setattr(eng, "PREV_GENERATOR_PATH", tmp_path / "no-prev")
    monkeypatch.setattr(eng, "LEGACY_GENERATOR_PATH", tmp_path / "no-leg.pt")
    assert resolve_checkpoint_path(None, auto_download_hf=False) is None

    assert parse_semver_tuple("v0.6.0") > parse_semver_tuple("0.5.0")
    ckpt_dir = tmp_path / "future_v07"
    m = LapeFlowTransformer(FlowGeneratorConfig(d_model=64, num_layers=1, num_heads=2, subspace_layers=1, sliding_block_layers=1))
    m.save_checkpoint(ckpt_dir, metadata={"version": "0.7.0"})
    cfg_json = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
    cfg_json["config"]["future_field_xyz"] = 99
    (ckpt_dir / "config.json").write_text(json.dumps(cfg_json), encoding="utf-8")
    loaded, meta = LapeFlowTransformer.load_checkpoint(ckpt_dir)
    assert meta["version"] == "0.7.0" and loaded.config.d_model == 64
    assert "future_field_xyz" in capsys.readouterr().err


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires ROCm/CUDA GPU for end-to-end Theta-3B synthesis")
def test_end_to_end_v6_wild_automodel_and_autolora(tmp_path: Path) -> None:
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

    # 1. End-to-end ModernBERT dispense from --prompt-file + strict trust_remote_code=False reload
    spec_md = tmp_path / "mbert_spec.md"
    spec_md.write_text(
        "# 3-Class ModernBERT Emotion Classifier\nClassify text into: joy, anger, sadness\n",
        encoding="utf-8",
    )
    mb_out = tmp_path / "vended_modernbert"
    rc1 = cli_main(
        [
            "--arch",
            "modernbert",
            "--labels",
            "joy,anger,sadness",
            "--prompt-file",
            str(spec_md),
            "--out",
            str(mb_out),
            "--steps",
            "16",
        ]
    )
    assert rc1 == 0
    assert (mb_out / "model.safetensors").is_file()
    assert (mb_out / "tokenizer.json").is_file()
    assert (mb_out / "theta_atlas.png").is_file()
    cfg = AutoConfig.from_pretrained(mb_out, trust_remote_code=False)
    tok = AutoTokenizer.from_pretrained(mb_out, trust_remote_code=False)
    mod = AutoModelForSequenceClassification.from_pretrained(
        mb_out, config=cfg, trust_remote_code=False
    ).eval()
    enc = tok(["Thrilled and grateful for the breakthrough!"], return_tensors="pt")
    logits = mod(**enc).logits
    assert logits.shape == (1, 3) and torch.isfinite(logits).all()
    ver1 = json.loads((mb_out / "verification.json").read_text(encoding="utf-8"))
    assert ver1["on_theta_manifold"] is True

    # 2. End-to-end Universal AutoLoRA dispense
    lora_out = tmp_path / "vended_qwen_autolora"
    rc2 = cli_main(
        [
            "--lora",
            "--base-model",
            "Qwen/Qwen3-0.6B",
            "--lora-rank",
            "4",
            "--prompt",
            "Format replies as concise JSON status packets in calm mission-control style",
            "--out",
            str(lora_out),
            "--steps",
            "8",
        ]
    )
    assert rc2 == 0
    assert (lora_out / "adapter_config.json").is_file()
    assert (lora_out / "adapter_model.safetensors").is_file()
    ver2 = json.loads((lora_out / "verification.json").read_text(encoding="utf-8"))
    assert ver2["on_theta_manifold"] is True


def test_packaged_assets_cli_aliases_and_peft_only_dir(tmp_path: Path) -> None:
    import importlib.resources as pkg_resources
    import torch.nn as nn
    from safetensors.torch import save_file

    from mvm.autoconfig_planner import plan_autoconfig
    from mvm.autolora import attach_peft_autolora_hooks
    from mvm.engine import load_vended_model, vend_model

    # 1. Packaged runtime assets exist inside `mvm.assets`
    for asset_name in (
        "v6_trunk_configs.json",
        "theta_3B_atlas_2d.npz",
        "theta_3B_atlas_base.png",
    ):
        ap = Path(str(pkg_resources.files("mvm").joinpath(f"assets/{asset_name}")))
        assert ap.is_file(), f"Missing packaged asset {asset_name}"

    # 2. `--arch theseus --morph-from llama` alias & cross-vocab CausalLM guard
    p_theseus = plan_autoconfig(
        "Assistant spec", arch="theseus", morph_from="llama", hidden_size=2560
    )
    assert p_theseus.family == "llama"
    assert p_theseus.needs_morph is True
    assert p_theseus.target_config.hidden_size == 2560

    with pytest.raises(ValueError, match="Cross-family CausalLM morphing"):
        plan_autoconfig("Assistant spec", arch="olmo", morph_from="llama")

    with pytest.raises(ValueError, match="Unknown --blueprint"):
        vend_model("Test", out_dir=tmp_path / "bad_bp", blueprint_name="nonexistent_bp", verify=False)

    # 3. Pure PEFT directory (`adapter_model.safetensors` without `model.safetensors`) + bidirectional hook prefix
    peft_dir = tmp_path / "pure_peft"
    peft_dir.mkdir()
    sd = {
        "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight": torch.randn(4, 16),
        "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_B.weight": torch.randn(16, 4),
    }
    save_file(sd, peft_dir / "adapter_model.safetensors")
    (peft_dir / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "r": 4, "lora_alpha": 8.0}), encoding="utf-8"
    )
    loaded_sd, meta = load_vended_model(peft_dir)
    assert len(loaded_sd) == 2
    assert meta["adapter_config"]["r"] == 4

    class _DummyAttn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = nn.Linear(16, 16, bias=False)

    class _DummyLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = _DummyAttn()

    class _DummyTextInner(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_DummyLayer()])

    class _DummyTextCausalLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = _DummyTextInner()

    m_text = _DummyTextCausalLM().eval()
    handles = attach_peft_autolora_hooks(m_text, loaded_sd, lora_alpha=8.0, rank=4, device="cpu")
    assert len(handles) == 1
    for h in handles:
        h.remove()


def test_qwen3_and_gemma3_isometric_width_expansion_parity() -> None:
    from transformers import Gemma3TextConfig, Qwen3Config

    from mvm.autoconfig_planner import instantiate_hf_model
    from mvm.theseus import warm_start_target_from_guide

    torch.manual_seed(7)
    # 1. Qwen3 decoupled head_dim (n_heads * head_dim > hidden_size)
    q_g = Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
    )
    q_t = Qwen3Config(
        vocab_size=256,
        hidden_size=96,
        intermediate_size=192,
        num_hidden_layers=2,
        num_attention_heads=6,
        num_key_value_heads=3,
        head_dim=32,
    )
    qm_g = instantiate_hf_model(q_g).eval()
    qm_t = instantiate_hf_model(q_t).eval()
    warm_start_target_from_guide(qm_g, qm_t, "qwen", "qwen", seed=7)
    x = torch.randint(4, 240, (2, 12))
    with torch.no_grad():
        lg_q = qm_g(input_ids=x).logits
        lt_q = qm_t(input_ids=x).logits
    assert float((lg_q.argmax(-1) == lt_q.argmax(-1)).float().mean().item()) >= 0.95
    assert float(torch.nn.functional.cosine_similarity(lg_q.flatten(), lt_q.flatten(), dim=0).item()) > 0.999

    # 2. Gemma-3 unit-offset RMSNorm (1 + w) + sqrt(hidden_size) word embedding + head_dim=64
    g_g = Gemma3TextConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        query_pre_attn_scalar=64,
    )
    g_t = Gemma3TextConfig(
        vocab_size=256,
        hidden_size=96,
        intermediate_size=192,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        query_pre_attn_scalar=64,
    )
    gm_g = instantiate_hf_model(g_g).eval()
    with torch.no_grad():
        for name, p in gm_g.named_parameters():
            if "norm" in name and p.ndim == 1:
                p.add_(torch.randn_like(p) * 0.25)
    gm_t = instantiate_hf_model(g_t).eval()
    warm_start_target_from_guide(gm_g, gm_t, "gemma", "gemma", seed=7)
    with torch.no_grad():
        lg_g = gm_g(input_ids=x).logits
        lt_g = gm_t(input_ids=x).logits
    assert float((lg_g.argmax(-1) == lt_g.argmax(-1)).float().mean().item()) >= 0.95
    assert float(torch.nn.functional.cosine_similarity(lg_g.flatten(), lt_g.flatten(), dim=0).item()) > 0.999


def test_security_invariants_and_whisper_stratified_subset() -> None:
    import os
    from transformers.integrations.hub_kernels import _kernels_enabled
    from mvm.engine import _download_hf_checkpoint
    from mvm.verifier import ThetaVerifier

    # 1. Remote Hub kernel fetching disabled at package import
    assert os.environ.get("USE_HUB_KERNELS") == "0"
    assert _kernels_enabled() is False

    # 2. Remote Hub pickle checkpoint downloads rejected
    for bad_spec in ("org/repo:best.pt", "org/repo/weights.pth", "hf://org/repo:model.bin"):
        with pytest.raises(ValueError, match="Refusing to download pickle checkpoint"):
            _download_hf_checkpoint(bad_spec)

    # 3. Zero weights_only=False anywhere in src/mvm/
    src_dir = Path(__file__).resolve().parents[1] / "src" / "mvm"
    for py_file in src_dir.rglob("*.py"):
        txt = py_file.read_text(encoding="utf-8")
        assert "weights_only=False" not in txt, f"Found weights_only=False in {py_file}"

    # 4. Stratified subset skips fixed sinusoidal embed_positions.weight
    sd = {
        "encoder.conv1.weight": torch.randn(16, 16),
        "encoder.embed_positions.weight": torch.randn(1500, 768),
        "encoder.layers.0.self_attn.q_proj.weight": torch.randn(32, 32),
        "encoder.layers.5.self_attn.q_proj.weight": torch.randn(32, 32),
        "classifier.weight": torch.randn(3, 16),
    }
    sub = ThetaVerifier._select_stratified_verify_subset(sd)
    assert "encoder.embed_positions.weight" not in sub
    assert "encoder.layers.0.self_attn.q_proj.weight" in sub
    assert "encoder.layers.5.self_attn.q_proj.weight" in sub
