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


def test_menu_catalog_automodel_and_autolora() -> None:
    cat = get_menu_catalog()
    names = {row["blueprint"] for row in cat}
    assert names == set(HF_FAMILY_TO_ANCHOR_BLUEPRINT.values()) | {"autolora"}
    menu_txt = format_menu_table()
    assert "Llama" in menu_txt and "embeddinggemma" in menu_txt.lower() and "AutoLoRA" in menu_txt
    assert "lora_gemma4_31b" not in menu_txt
    assert cli_main(["--list-menu"]) == 0
    assert cli_main(["--list-menu", "--json"]) == 0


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

    docs_dir = tmp_path / "docs_cli"
    docs_dir.mkdir()
    ns = parser.parse_args(
        [
            "--arch",
            "auto",
            "--prompt",
            "Python tool agent",
            "--out",
            str(tmp_path / "out"),
            "--optimize-for",
            "coding,tool_active",
            "--docs",
            str(docs_dir),
            "--pure-flow",
            "--eval",
            "--eval-split",
            "test",
            "--candidates",
            "2",
            "--json",
        ]
    )
    assert ns.pure_flow and ns.candidates == 2 and ns.eval_spec == "auto" and ns.eval_split == "test" and ns.json_output


def test_autoconfig_planner_families_gemma_divisors_and_decoupled_compression(tmp_path: Path) -> None:
    from safetensors.torch import save_file
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer
    from mvm.autoconfig_planner import solve_family_topology

    assert parse_param_budget("90M") == 90_000_000
    assert parse_param_budget("1.24B") == 1_240_000_000
    assert normalize_hf_family_name("bert") == "modernbert"
    assert normalize_hf_family_name("gemma3_text") == "gemma"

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

    # 5. Gemma-3 strict `hidden_size % num_attention_heads == 0` grid/preset/3584 planning
    for gemma_kw in ({"params": "1.5B"}, {"size": "small"}, {"hidden_size": 3584}):
        gp = plan_autoconfig("Concise deductive Gemma model", arch="gemma", **gemma_kw)
        assert int(gp.target_config.hidden_size) % int(gp.target_config.num_attention_heads) == 0
        with torch.device("meta"):
            _ = instantiate_hf_model(gp.target_config)

    # 6. Decoupled `head_dim` preserves 100% of pretrained attention heads on width compression across all 4 CausalLM families
    for fam in ("llama", "qwen", "gemma", "olmo"):
        anc = build_anchor_hf_config(fam)
        d_comp = int((int(anc.hidden_size) * 3 // 4) // 64) * 64
        comp_cfg = solve_family_topology(fam, target_hidden_size=d_comp)
        assert int(comp_cfg.hidden_size) == d_comp
        assert int(comp_cfg.num_attention_heads) == int(anc.num_attention_heads)
        assert int(getattr(comp_cfg, "num_key_value_heads", comp_cfg.num_attention_heads)) == int(
            getattr(anc, "num_key_value_heads", anc.num_attention_heads)
        )
        with torch.device("meta"):
            _ = instantiate_hf_model(comp_cfg)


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


def test_theseus_zero_data_cka_morphing_and_fast_warm_start() -> None:
    from transformers import LlamaConfig, ViTConfig, ViTForImageClassification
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

    # Zero-step `theseus_morph` fast-path performs CPU spectral/isometric warm-start with 0 synthetic probes generated
    g_tiny = instantiate_hf_model(
        LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2)
    ).eval()
    t_tiny = instantiate_hf_model(
        LlamaConfig(vocab_size=64, hidden_size=48, intermediate_size=96, num_hidden_layers=2, num_attention_heads=3)
    ).eval()
    _, fast_rep = theseus_morph(g_tiny, t_tiny, family="llama", steps_per_stage=0, polish_steps=0, device="cpu")
    assert fast_rep.num_synthetic_probes == 0 and fast_rep.steps_per_stage == 0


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
def test_end_to_end_automodel_and_autolora_dispense(tmp_path: Path) -> None:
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


def test_security_invariants_safe_globals_and_whisper_stratified_subset() -> None:
    import os
    import sys
    import types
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

    # 3. Zero weights_only=False anywhere in src/mvm/ or scripts/
    repo_root = Path(__file__).resolve().parents[1]
    for sub in ("src/mvm", "scripts"):
        for py_file in (repo_root / sub).rglob("*.py"):
            txt = py_file.read_text(encoding="utf-8")
            assert "weights_only=False" not in txt, f"Found weights_only=False in {py_file}"

    # 4. Local Tier-1 LoRA `.pt` rebuilds unpickle cleanly with `weights_only=True` + `safe_globals`
    qwen4_pt = repo_root / "runs" / "zoo_v4_qwen4_loras.pt"
    if qwen4_pt.is_file():
        mod = types.ModuleType("train_v3_mvm")

        class EncodedZooItem:
            pass

        class ZooItem:
            pass

        EncodedZooItem.__module__ = "train_v3_mvm"
        EncodedZooItem.__qualname__ = "EncodedZooItem"
        ZooItem.__module__ = "train_v3_mvm"
        ZooItem.__qualname__ = "ZooItem"
        mod.EncodedZooItem = EncodedZooItem  # type: ignore[attr-defined]
        mod.ZooItem = ZooItem  # type: ignore[attr-defined]
        sys.modules["train_v3_mvm"] = mod
        with torch.serialization.safe_globals([EncodedZooItem, ZooItem]):
            loaded_pt = torch.load(qwen4_pt, map_location="cpu", weights_only=True)
        assert isinstance(loaded_pt, dict) and len(loaded_pt) > 0

    # 5. Stratified subset skips fixed sinusoidal embed_positions.weight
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


def test_spec_calibration_pair_extraction_and_eval_section_stripping() -> None:
    from mvm.autolora import extract_spec_calibration_pairs
    from mvm.eval_harness import strip_eval_section_from_spec

    mixed_spec = (
        "# Tool Spec\n\n## Calibration Examples\n"
        "### User\nRead buoy HI-09.\n### Assistant\n```json\n{\"tool_calls\": [{\"name\": \"read_buoy\"}]}\n```\n\n"
        "User: Wire 900 EUR.\nAssistant: {\"tool_calls\": []}\n\n"
        "---\n"
        "- Never invent missing account identifiers.\n"
    )
    cal_pairs = extract_spec_calibration_pairs(mixed_spec)
    assert cal_pairs == [
        ("Read buoy HI-09.", '{"tool_calls": [{"name": "read_buoy"}]}'),
        ("Wire 900 EUR.", '{"tool_calls": []}'),
    ]

    spec_with_eval = (
        "# Telemetry Agent\nRespond concisely.\n\n"
        "## Eval\n```json\n"
        '{"gates": {"mbpp": 44.0}, "probes": [{"id": "p1", "prompt": "Port?", "expect_contains": ["27410", "MLT9"]}]}\n'
        "```\n"
    )
    stripped_spec = strip_eval_section_from_spec(spec_with_eval)
    assert "27410" not in stripped_spec and "## Eval" not in stripped_spec and "Telemetry Agent" in stripped_spec


def test_eval_steered_flow_head_conditioning_and_auto_arch_ranking() -> None:
    from mvm.eval_harness import CAPABILITY_AXES, parse_optimize_for
    from mvm.flow_generator import FlowGeneratorConfig, LapeFlowTransformer

    opt_v = parse_optimize_for("coding,tool_json=2.0")
    assert opt_v.shape == (len(CAPABILITY_AXES),) and abs(float(opt_v.sum().item()) - 1.0) < 1e-5
    opt_gate_aliases = parse_optimize_for("arc_challenge=0.8,gsm8k_strict=1.0,tool_strict=0.5,ifeval_prompt=0.6")
    for req_ax in ("mc_reasoning", "math", "tool_active", "ifeval"):
        assert opt_gate_aliases[CAPABILITY_AXES.index(req_ax)] > 0.0

    cfg = FlowGeneratorConfig(
        d_model=64,
        num_layers=1,
        num_heads=2,
        subspace_layers=1,
        sliding_block_layers=1,
        sliding_block_rank=8,
        eval_cond_dim=len(CAPABILITY_AXES),
    )
    gen = LapeFlowTransformer(cfg)
    assert gen.has_eval_head
    gen.prior_bank = {
        bp: {
            "global_mean": torch.zeros(128),
            "global_std": torch.ones(128),
            "layers": {},
            "sliding_blocks": {
                "bp_id": idx,
                "layer_prefix": "model.layers.",
                "r_nb": 4,
                "r_blk": 4,
                "nb_mean": torch.zeros(10, 128),
                "nb_basis_vh": torch.randn(4, 10 * 128),
                "nb_scales": torch.ones(4),
                "depth_means": torch.zeros(4, 6, 128),
                "blk_basis_vh": torch.randn(4, 6 * 128),
                "blk_scales": torch.ones(4),
            },
        }
        for idx, bp in enumerate(("hf_llama_1b", "hf_qwen_1b"))
    }
    loss = gen.compute_sliding_block_flow_loss(
        c_seq_target=torch.randn(2, 5, 8),
        bp_ids=torch.tensor([0, 1]),
        window_valid_mask=torch.ones(2, 5, dtype=torch.bool),
        mode_mask=torch.ones(2, 5, 8, dtype=torch.bool),
        num_blocks_vec=torch.tensor([4, 4]),
        prompt_emb=torch.randn(2, 768),
        eval_cond=torch.randn(2, len(CAPABILITY_AXES)),
        eval_valid_mask=torch.tensor([1.0, 1.0]),
    )
    loss.backward()
    assert gen.latent_eval_head is not None
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in gen.latent_eval_head.parameters())

    # Unprofiled rows (`eval_valid_mask=0`) map to `null_eval_cond` rather than a zero vector
    gen.eval()
    assert gen.null_eval_cond is not None and gen.eval_cond_mlp is not None
    with torch.no_grad():
        nn.init.normal_(gen.eval_cond_mlp[-1].weight, std=0.2)
        gen.null_eval_cond.fill_(1.75)
        ec_masked = gen._prepare_eval_cond(
            b=2,
            dtype=torch.float32,
            device=torch.device("cpu"),
            eval_cond=torch.zeros(2, len(CAPABILITY_AXES)),
            force_unconditional=False,
            eval_valid_mask=torch.tensor([0.0, 1.0]),
        )
        ec_uncond = gen._prepare_eval_cond(
            b=1,
            dtype=torch.float32,
            device=torch.device("cpu"),
            eval_cond=None,
            force_unconditional=True,
        )
    assert ec_masked is not None and ec_uncond is not None
    assert torch.allclose(ec_masked[0], ec_uncond[0])
    assert not torch.allclose(ec_masked[0], ec_masked[1])

    ranked = gen.rank_causal_lm_families(
        prompt_emb=torch.randn(768),
        prompt_tokens=torch.randn(16, 768),
        prompt_mask=torch.ones(16, dtype=torch.bool),
        eval_weights=opt_v,
        ckpt_meta={
            "trunk_eval_baselines": {
                "hf_llama_1b": [58.0, 52.0, 42.0, 38.0, 60.0, 50.0, 70.0],
                "hf_qwen_1b": [50.0, 48.0, 55.0, 68.0, 82.0, 60.0, 75.0],
            }
        },
        steps=4,
    )
    assert ranked["selected_family"] == "qwen"


def test_orthogonal_complement_slices_and_docs_curriculum_parsing(tmp_path: Path) -> None:
    from mvm.outpaint import (
        _build_focused_doc_system,
        compute_orthogonal_complement_basis,
        load_docs_context,
        parse_atomic_doc_entries,
        partition_orthogonal_complement_slices,
    )

    # 1. Subspace-locked orthogonal complement basis (`P.T @ P = I`, `P_perp.T @ P_perp = I`, `P.T @ P_perp = 0`)
    for dg, dt in [(64, 96), (2048, 2560), (64, 160)]:
        p_iso, p_perp = compute_orthogonal_complement_basis(dg, dt)
        assert p_iso.shape == (dt, dg) and p_perp.shape == (dt, dt - dg)
        assert float((p_iso.T @ p_iso - torch.eye(dg)).abs().max()) < 1e-5
        assert float((p_perp.T @ p_perp - torch.eye(dt - dg)).abs().max()) < 1e-5
        assert float((p_iso.T @ p_perp).abs().max()) < 1e-5

    p_iso_sm, p_perp_sm = compute_orthogonal_complement_basis(64, 96)
    dw_write = p_perp_sm @ torch.randn(32, 8) @ torch.randn(8, 64)
    delta_h = dw_write @ torch.randn(64, 10)
    assert float((p_iso_sm.T @ delta_h).abs().max()) < 1e-5

    p_iso_sl, slices_4, sl_stats = partition_orthogonal_complement_slices(64, 128, num_slices=4, seed=42)
    assert len(slices_4) == 4 and sl_stats["slice_widths"] == [16, 16, 16, 16]
    assert sl_stats["max_p_iso_t_p_slice_err"] < 1e-5
    assert sl_stats["max_cross_slice_err"] < 1e-5
    assert sl_stats["max_slice_orthonorm_err"] < 1e-5
    for i, sl_i in enumerate(slices_4):
        assert float((p_iso_sl.T @ sl_i).abs().max()) < 1e-5
        for j, sl_j in enumerate(slices_4):
            if i != j:
                assert float((sl_i.T @ sl_j).abs().max()) < 1e-5

    # 2. `--docs` directory loader, `##` sub-bullet consolidation, unclosed fences, & long-spec preservation
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "buoy_api.md").write_text(
        "# Buoy API\n"
        "1. **Transport**: Uses UDP port `19477` with header `K7RF`.\n"
        "2. **Recalibrate CLI**: Run `k7ctl recalibrate --sensor ctd-primary --quorum 3`.\n",
        encoding="utf-8",
    )
    (docs_dir / "schema.json").write_text('{"required": ["station_id"], "query_fn": "query_buoy"}\n', encoding="utf-8")
    d_txt, d_files = load_docs_context(docs_dir)
    assert len(d_files) == 2 and "query_buoy" in d_txt
    atomic = parse_atomic_doc_entries(d_txt)
    assert len(atomic) >= 2
    assert "19477" in atomic[0]["check_tokens"] and "K7RF" in atomic[0]["check_tokens"]
    assert "k7ctl" in atomic[1]["check_tokens"] and "ctd-primary" in atomic[1]["check_tokens"]

    unclosed_fence_doc = "# CLI Manual\n```bash\nk7ctl recalibrate --sensor ctd-primary --quorum 3"
    parsed_unclosed = parse_atomic_doc_entries(unclosed_fence_doc)
    assert len(parsed_unclosed) == 1 and "k7ctl" in parsed_unclosed[0]["raw_entry"]

    frag_doc = (
        "# Volcano Manual\n\n"
        "## Mauna Loa Tiltmeter\n"
        "- **Port:** `27410`\n"
        "- **Header:** `MLT9`\n\n"
        "## SO2 Evacuation Alarm\n"
        "- **Code:** `ALR_SO2_881`\n"
        "- **Threshold:** `12.5 ppm`\n"
    )
    frag_entries = parse_atomic_doc_entries(frag_doc)
    assert len(frag_entries) == 2
    assert "27410" in frag_entries[0]["check_tokens"] and "MLT9" in frag_entries[0]["check_tokens"]
    assert "ALR_SO2_881" in frag_entries[1]["check_tokens"] and "12.5 ppm" in frag_entries[1]["check_tokens"]

    huge_spec = "# Role\nBe concise.\n" + ("Detailed policy line.\n" * 600)
    f_sys = _build_focused_doc_system(huge_spec, "Buoy Link", "Uses UDP port `27410`.", include_rule=True)
    assert len(f_sys) < 2400 and "Uses UDP port `27410`." in f_sys


def test_unified_3mode_recursive_weight_filling() -> None:
    from transformers import LlamaConfig
    from mvm.autoconfig_planner import instantiate_hf_model
    from mvm.outpaint import compute_orthogonal_complement_basis, outpaint_causal_lm

    class _TinyByteTokenizer:
        pad_token_id = 0
        eos_token_id = 2
        unk_token_id = 3
        eos_token = "<eos>"
        pad_token = "<pad>"
        unk_token = "<unk>"
        padding_side = "right"
        chat_template = None

        def convert_tokens_to_ids(self, _s: str) -> int:
            return self.unk_token_id

        def __call__(
            self,
            texts: str | list[str],
            *,
            padding: bool = False,
            truncation: bool = True,
            max_length: int = 256,
            add_special_tokens: bool = True,
            return_tensors: str = "pt",
        ) -> dict[str, torch.Tensor]:
            del truncation, return_tensors
            batch = [texts] if isinstance(texts, str) else list(texts)
            rows: list[list[int]] = []
            for t in batch:
                ids = [4 + (b % 248) for b in t.encode("utf-8")[: max(1, max_length - 1)]]
                if add_special_tokens:
                    ids = [1] + ids[: max(1, max_length - 1)]
                rows.append(ids or [4])
            if not padding or len(rows) == 1:
                max_l = len(rows[0])
            else:
                max_l = max(len(r) for r in rows)
            id_mat = []
            mask_mat = []
            for r in rows:
                pad_n = max_l - len(r)
                if self.padding_side == "left":
                    id_mat.append([self.pad_token_id] * pad_n + r)
                    mask_mat.append([0] * pad_n + [1] * len(r))
                else:
                    id_mat.append(r + [self.pad_token_id] * pad_n)
                    mask_mat.append([1] * len(r) + [0] * pad_n)
            return {
                "input_ids": torch.tensor(id_mat, dtype=torch.long),
                "attention_mask": torch.tensor(mask_mat, dtype=torch.long),
            }

        def decode(self, ids: torch.Tensor | list[int], skip_special_tokens: bool = True) -> str:
            del skip_special_tokens
            seq = ids.tolist() if torch.is_tensor(ids) else list(ids)
            bs = bytes([max(32, min(126, (int(v) - 4) % 95 + 32)) for v in seq if int(v) >= 4])
            return bs.decode("ascii", errors="ignore") or "ok"

    tok = _TinyByteTokenizer()
    spec_s = "# Systems Spec\nAnswer concisely using reference documentation."
    docs_s = (
        "# Protocol Manual\n"
        "1. **Buoy Link**: Uses UDP port `19477` with header `K7RF`.\n"
        "2. **Salinity Fault**: Fires code `ERR_HALO_409` above `58.4 mS/cm`.\n"
    )

    torch.manual_seed(19)
    g_cfg = LlamaConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=256,
    )
    guide = instantiate_hf_model(g_cfg).eval()
    with torch.no_grad():
        for name, p in guide.named_parameters():
            if "layernorm" in name and p.ndim == 1:
                p.copy_(0.6 + torch.rand_like(p) * 1.4)

    # Mode 1: Width Expansion (`d=64 -> 96`, recursive orthogonal slices leave `col(P_iso)` untouched, with & without docs!)
    w_cfg = LlamaConfig(
        vocab_size=256,
        hidden_size=96,
        intermediate_size=192,
        num_hidden_layers=4,
        num_attention_heads=6,
        num_key_value_heads=3,
        head_dim=16,
        max_position_embeddings=256,
    )
    w_target = instantiate_hf_model(w_cfg).eval()
    rep_w = outpaint_causal_lm(
        guide_lm=guide,
        target_lm=w_target,
        family="llama",
        tokenizer=tok,
        spec_text=spec_s,
        docs_text=docs_s,
        rank=6,
        compile_steps=2,
        num_probes=2,
        recursive_rounds=2,
        seed=7,
        device="cpu",
    )
    assert rep_w.method == "recursive_partitioned_orthogonal_width_outpaint"
    assert rep_w.recursive_rounds == 2 and rep_w.max_orthogonality_error < 1e-5
    p_iso_64_96, _ = compute_orthogonal_complement_basis(64, 96)
    # Re-warm-start a clean reference to verify writer delta lies strictly in null(P_iso.T)
    w_clean = instantiate_hf_model(w_cfg).eval()
    from mvm.theseus import warm_start_target_from_guide

    warm_start_target_from_guide(guide, w_clean, "llama", "llama", seed=7)
    dw_o0 = w_target.model.layers[0].self_attn.o_proj.weight.detach() - w_clean.model.layers[0].self_attn.o_proj.weight.detach()
    assert float(dw_o0.abs().max().item()) > 0.0
    assert float((p_iso_64_96.T @ dw_o0).abs().max().item()) < 1e-5

    # Also verify multi-slice width expansion trains ALL scheduled slices even when `--docs` is omitted
    w_nodocs = instantiate_hf_model(w_cfg).eval()
    rep_w_nodocs = outpaint_causal_lm(
        guide_lm=guide,
        target_lm=w_nodocs,
        family="llama",
        tokenizer=tok,
        spec_text=spec_s,
        docs_text="",
        rank=6,
        compile_steps=2,
        num_probes=2,
        recursive_rounds=2,
        seed=11,
        device="cpu",
    )
    assert rep_w_nodocs.recursive_rounds == 2 and len(rep_w_nodocs.slice_widths) == 2

    # Mode 2: Depth Expansion (`4L -> 6L` at `d=64`, anchors `{0, 2, 3, 5}` stay 100% frozen while `{1}, {4}` adapt!)
    d_cfg = LlamaConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=256,
    )
    d_target = instantiate_hf_model(d_cfg).eval()
    warm_start_target_from_guide(guide, d_target, "llama", "llama", seed=7)
    d_before = {k: v.detach().clone() for k, v in d_target.state_dict().items()}
    rep_d = outpaint_causal_lm(
        guide_lm=None,
        target_lm=d_target,
        family="llama",
        tokenizer=tok,
        spec_text=spec_s,
        docs_text=docs_s,
        d_guide_override=64,
        l_guide_override=4,
        skip_warm_start=True,
        rank=6,
        compile_steps=2,
        num_probes=2,
        seed=7,
        device="cpu",
    )
    assert rep_d.method == "recursive_layer_partitioned_depth_outpaint"
    assert rep_d.active_layer_groups[:2] == [[1], [4]]
    for anc_l in (0, 2, 3, 5):
        k_q = f"model.layers.{anc_l}.self_attn.q_proj.weight"
        assert torch.equal(d_target.state_dict()[k_q], d_before[k_q]), f"Anchor layer {anc_l} drifted!"
    for new_l in (1, 4):
        k_q = f"model.layers.{new_l}.self_attn.q_proj.weight"
        assert not torch.equal(d_target.state_dict()[k_q], d_before[k_q]), f"Interstitial layer {new_l} did not adapt!"

    # Mode 3: Compression (`d=64 -> 48`, keeps 4/4 heads with `head_dim=16`, folds pre-norm gains, freezes vocab tables!)
    c_cfg = LlamaConfig(
        vocab_size=256,
        hidden_size=48,
        intermediate_size=96,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=256,
    )
    c_target = instantiate_hf_model(c_cfg).eval()
    warm_start_target_from_guide(guide, c_target, "llama", "llama", seed=7)
    assert torch.allclose(c_target.model.layers[0].input_layernorm.weight, torch.ones(48))
    emb_before = c_target.model.embed_tokens.weight.detach().clone()
    rep_c = outpaint_causal_lm(
        guide_lm=guide,
        target_lm=c_target,
        family="llama",
        tokenizer=tok,
        spec_text=spec_s,
        docs_text=docs_s,
        skip_warm_start=True,
        rank=6,
        compile_steps=2,
        num_probes=2,
        seed=7,
        device="cpu",
    )
    assert rep_c.method == "recursive_compression_residual_packing"
    assert rep_c.active_layer_groups == [[0, 1], [2, 3], [0, 1, 2, 3]]
    assert torch.equal(c_target.model.embed_tokens.weight, emb_before)


def test_eval_rubric_parsing_gates_and_probe_validation(tmp_path: Path) -> None:
    from mvm.eval_harness import parse_eval_rubric

    spec_md = (
        "# Tool & Coding Specialist\nFollow schemas strictly.\n\n"
        "## Eval\n```json\n"
        '{"gates": {"mbpp": 45.0, "tool_active": 60, "tool_abstain": 0.8}, '
        '"probes": [{"id": "p1", "prompt": "Ping", "expect_contains": ["pong"]}]}\n'
        "```\n"
    )
    rub = parse_eval_rubric(spec_md)
    assert rub is not None
    assert rub.gates == {"mbpp": 45.0, "tool_active": 60.0, "tool_abstain": 80.0}
    assert rub.probes[0]["must_contain"] == ["pong"]

    # Markdown specs lacking `## Eval` return `None` without turning prose `key: number` lines into fake gates
    spec_no_eval = "# Retry Agent\n\n## Rules\nretries: 3\ntimeout: 30\nmbpp: 55\n"
    assert parse_eval_rubric(spec_no_eval) is None

    # YAML percentage strings and comparator thresholds parse cleanly
    rub_pct = parse_eval_rubric("## Eval\n```yaml\nmbpp: 45%\ntool_active: '>= 60%'\n```\n")
    assert rub_pct is not None and rub_pct.gates == {"mbpp": 45.0, "tool_active": 60.0}

    with pytest.raises(FileNotFoundError):
        parse_eval_rubric(str(tmp_path / "does_not_exist_rubric.json"))
    with pytest.raises(ValueError, match="Unknown assertion key"):
        parse_eval_rubric({"probes": [{"id": "bad", "prompt": "Hi?", "expect_BogusKey": "123"}]})
    with pytest.raises(ValueError, match="defines no assertions"):
        parse_eval_rubric({"probes": [{"id": "empty", "prompt": "Hi?"}]})


def test_eval_splits_ifeval_stratification_tool_abstention_and_classifier_smoke(tmp_path: Path) -> None:
    from safetensors.torch import save_file
    from transformers import ViTConfig
    from mvm.autoconfig_planner import instantiate_hf_model
    from mvm.eval_harness import (
        EUROSAT_LABELS,
        _bfcl_calls_match,
        _extract_json_calls,
        _is_coherent_prose_abstention,
        _match_unambiguous_benchmark_label,
        _split_slice,
        build_tool_json_suite,
        evaluate_vended_directory,
        load_bfcl_v3_items,
        load_stratified_ifeval_items,
        parse_eval_rubric,
    )

    # 1. Disjoint `val` vs `test` item splits across official `BFCL v3` & full 24-family `IFEval`
    tj = build_tool_json_suite()
    val_items = _split_slice(tj, "val")
    test_items = _split_slice(tj, "test")
    val_ids = {it["id"] for it in val_items}
    test_ids = {it["id"] for it in test_items}
    assert len(val_ids) == 20 and len(test_ids) == 20 and not (val_ids & test_ids)
    assert {it["category"] for it in val_items} == {"simple", "multiple", "parallel", "irrelevance"}
    assert {it["category"] for it in test_items} == {"simple", "multiple", "parallel", "irrelevance"}

    bfcl_200 = load_bfcl_v3_items(400)
    assert len(_split_slice(bfcl_200, "test", limit=200)) == 200

    # Verify BFCL Python AST extraction + optional/nested/parallel AST matching
    sample_bfcl_tools = [{"name": "triangle_properties.get", "parameters": {"properties": {"side1": {}, "side2": {}, "side3": {}}}}]
    py_parsed, py_raw = _extract_json_calls("[triangle_properties.get(side1=5, side2=4, side3=3)]", tools=sample_bfcl_tools)
    assert py_parsed == [{"name": "triangle_properties.get", "arguments": {"side1": 5, "side2": 4, "side3": 3}}] and not py_raw
    gt_opt = [{"triangle_properties.get": {"side1": [5], "side2": [4], "side3": [3], "get_area": ["", True]}}]
    assert _bfcl_calls_match(py_parsed, gt_opt, strict_types=True)
    gt_nested = [{"db_fetch": {"conditions": [{"department": ["Science"], "school": ["Bluebird High School", "Bluebird HS"]}]}}]
    assert _bfcl_calls_match(
        [{"name": "db_fetch", "arguments": {"conditions": {"department": "Science", "school": "Bluebird HS"}}}],
        gt_nested,
        strict_types=True,
    )
    gt_parallel = [{"spotify.play": {"artist": ["Taylor Swift"]}}, {"spotify.play": {"artist": ["Maroon 5"]}}]
    assert _bfcl_calls_match(
        [{"name": "spotify_play", "arguments": {"artist": "Maroon 5"}}, {"name": "spotify.play", "arguments": {"artist": "Taylor Swift"}}],
        gt_parallel,
        strict_types=False,
    )
    rub_bfcl = parse_eval_rubric("bfcl: 55%")
    assert rub_bfcl is not None and rub_bfcl.gates["bfcl"] == 55.0

    ifeval_60 = load_stratified_ifeval_items(60)
    val_fams = {it["instruction_id_list"][0] for it in _split_slice(ifeval_60, split="val", limit=30)}
    test_fams = {it["instruction_id_list"][0] for it in _split_slice(ifeval_60, split="test", limit=30)}
    assert len(val_fams & test_fams) >= 20 and val_fams == test_fams

    # 2. Lenient prose tool abstention rejects empty, garbage, and malformed-JSON outputs
    sample_tools = [{"name": "wire_funds"}]
    assert not _is_coherent_prose_abstention("", sample_tools)
    assert not _is_coherent_prose_abstention("   ??? 000   ", sample_tools)
    assert not _is_coherent_prose_abstention('{"tool_calls": [{"name": "wire_funds", "arguments": {}}}', sample_tools)
    assert not _is_coherent_prose_abstention("Sure! All done.", sample_tools)
    assert _is_coherent_prose_abstention(
        "Could you please specify the destination IBAN before I proceed?", sample_tools
    )

    # 3. Unambiguous benchmark label matching & custom-label procedural classifier smoke fallback
    euro_cands = list(EUROSAT_LABELS.values())
    assert _match_unambiguous_benchmark_label("crop", euro_cands) is None
    assert _match_unambiguous_benchmark_label("forest", euro_cands) == "forest"

    vit_dir = tmp_path / "custom_cat_dog_vit"
    vit_dir.mkdir()
    vc = ViTConfig(
        image_size=32,
        patch_size=16,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        num_labels=2,
        id2label={0: "cat", 1: "dog"},
        label2id={"cat": 0, "dog": 1},
    )
    vm = instantiate_hf_model(vc).eval()
    vc.save_pretrained(vit_dir)
    save_file(vm.state_dict(), vit_dir / "model.safetensors")
    rep_vit = evaluate_vended_directory(vit_dir, rubric=None, split="val", device="cpu")
    assert rep_vit["passed"] is True and "smoke_score" in rep_vit["metrics"]
    assert rep_vit["details"]["procedural_smoke_audit"]["finite_logits"] is True


def test_best_of_n_candidate_search_preserves_existing_out_dir_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import mvm.engine as eng
    from mvm.eval_harness import EvalRubric

    keep_file = tmp_path / "keep_me.txt"
    keep_dir = tmp_path / ".git"
    keep_file.write_text("precious", encoding="utf-8")
    keep_dir.mkdir()
    (keep_dir / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")

    def _fake_vend_single(*, out_dir: Path, seed: int, **_kw: object) -> dict[str, object]:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "model.safetensors").write_bytes(b"fake")
        (out_dir / "config.json").write_text(json.dumps({"seed": seed, "path": str(out_dir)}), encoding="utf-8")
        return {
            "summary": {"out_dir": str(out_dir), "weights": str(out_dir / "model.safetensors"), "hf_family": "llama"},
            "config": {},
        }

    def _fake_eval_dir(model_dir: str | Path, **_kw: object) -> dict[str, object]:
        sc = 80.0 if "candidate_1" in str(model_dir) else 50.0
        return {
            "passed": True,
            "split": "val",
            "composite_score": sc,
            "metrics": {"mc_reasoning": sc},
            "failed_gates": [],
            "trunk_regression_deltas": {},
            "recommendations": [],
        }

    monkeypatch.setattr(eng, "_preload_vending_runtime", lambda **_kw: {"dummy": True})
    monkeypatch.setattr(eng, "_vend_single_candidate", _fake_vend_single)
    monkeypatch.setattr(eng, "evaluate_vended_directory", _fake_eval_dir)

    res_bon = eng._vend_best_of_n_candidates(
        n_cands=2,
        rubric=EvalRubric(),
        out_dir=tmp_path,
        seed=42,
        cfg_scale=2.0,
        device="cpu",
        verify=False,
        prompt="test",
    )
    assert keep_file.read_text(encoding="utf-8") == "precious"
    assert (keep_dir / "HEAD").is_file()
    assert not any(p.name.startswith(".mvm_candidate_") for p in tmp_path.iterdir())
    assert res_bon["eval"]["best_candidate_index"] == 1
    assert "locked_test" not in res_bon["eval"]
    assert "passed_locked_test" not in res_bon["summary"]["eval"]

    res_both = eng._vend_best_of_n_candidates(
        n_cands=2,
        rubric=EvalRubric(),
        out_dir=tmp_path,
        seed=42,
        cfg_scale=2.0,
        device="cpu",
        verify=False,
        eval_split="both",
        prompt="test",
    )
    assert "locked_test" in res_both["eval"]
    assert "passed_locked_test" in res_both["summary"]["eval"]


def test_zero_drift_specialist_depth_insertion_prenorm_and_postnorm() -> None:
    from transformers import Gemma3TextConfig, LlamaConfig, Olmo2Config
    from mvm.outpaint import outpaint_causal_lm
    from mvm.tangent_manifold import partition_expanded_depth_layers
    from mvm.theseus import warm_start_target_from_guide

    class _MiniTok:
        pad_token_id = 0
        eos_token_id = 2
        unk_token_id = 3
        eos_token = "<eos>"
        pad_token = "<pad>"
        unk_token = "<unk>"
        padding_side = "right"
        chat_template = None

        def convert_tokens_to_ids(self, _s: str) -> int:
            return self.unk_token_id

        def __call__(
            self,
            texts: str | list[str],
            *,
            padding: bool = False,
            truncation: bool = True,
            max_length: int = 256,
            add_special_tokens: bool = True,
            return_tensors: str = "pt",
        ) -> dict[str, torch.Tensor]:
            del truncation, return_tensors
            batch = [texts] if isinstance(texts, str) else list(texts)
            rows = []
            for t in batch:
                ids = [4 + (b % 240) for b in t.encode("utf-8")[: max(1, max_length - 1)]]
                if add_special_tokens:
                    ids = [1] + ids[: max(1, max_length - 1)]
                rows.append(ids or [4])
            max_l = len(rows[0]) if (not padding or len(rows) == 1) else max(len(r) for r in rows)
            id_mat, mask_mat = [], []
            for r in rows:
                pad_n = max_l - len(r)
                if self.padding_side == "left":
                    id_mat.append([0] * pad_n + r)
                    mask_mat.append([0] * pad_n + [1] * len(r))
                else:
                    id_mat.append(r + [0] * pad_n)
                    mask_mat.append([1] * len(r) + [0] * pad_n)
            return {
                "input_ids": torch.tensor(id_mat, dtype=torch.long),
                "attention_mask": torch.tensor(mask_mat, dtype=torch.long),
            }

        def decode(self, ids: torch.Tensor | list[int], skip_special_tokens: bool = True) -> str:
            del skip_special_tokens
            seq = ids.tolist() if torch.is_tensor(ids) else list(ids)
            bs = bytes([max(32, min(126, (int(v) - 4) % 95 + 32)) for v in seq if int(v) >= 4])
            return bs.decode("ascii", errors="ignore") or "ok"

    anc_4_6, inter_4_6 = partition_expanded_depth_layers(4, 6, family="llama")
    assert len(anc_4_6) == 4 and inter_4_6 == [1, 4]
    anc_mb, inter_mb = partition_expanded_depth_layers(6, 9, family="modernbert")
    assert anc_mb[0] == 0 and len(anc_mb) == 6 and len(inter_mb) == 3

    tok = _MiniTok()
    x_ids = torch.tensor([[1, 17, 42, 88, 105, 19]], dtype=torch.long)

    # 1. Pre-norm (Llama), Post-norm (OLMo-2), and Unit-offset Post-norm (Gemma-3): exact 0.0 step-0 logit identity
    family_specs = [
        (
            "llama",
            LlamaConfig(
                vocab_size=256,
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=4,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=16,
                max_position_embeddings=512,
            ),
            LlamaConfig(
                vocab_size=256,
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=6,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=16,
                max_position_embeddings=512,
            ),
        ),
        (
            "olmo",
            Olmo2Config(
                vocab_size=256,
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=4,
                num_attention_heads=4,
                num_key_value_heads=4,
                head_dim=16,
                max_position_embeddings=256,
                pad_token_id=0,
                bos_token_id=1,
                eos_token_id=2,
            ),
            Olmo2Config(
                vocab_size=256,
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=6,
                num_attention_heads=4,
                num_key_value_heads=4,
                head_dim=16,
                max_position_embeddings=256,
                pad_token_id=0,
                bos_token_id=1,
                eos_token_id=2,
            ),
        ),
        (
            "gemma",
            Gemma3TextConfig(
                vocab_size=256,
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=4,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=16,
                max_position_embeddings=128,
            ),
            Gemma3TextConfig(
                vocab_size=256,
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=6,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=16,
                max_position_embeddings=128,
            ),
        ),
    ]

    for fam, cfg_4, cfg_6 in family_specs:
        torch.manual_seed(31)
        base_4 = instantiate_hf_model(cfg_4).float().eval()
        trunk_sd = {k: v.detach().float().clone() for k, v in base_4.state_dict().items()}
        skel_6 = build_tangent_skeleton_state_dict(cfg_6, fam)
        core_tan = {k: torch.randn_like(v) * 0.015 for k, v in skel_6.items()}
        sp1 = {k: torch.randn_like(v) * 0.025 for k, v in skel_6.items()}
        sp2 = {k: torch.randn_like(v) * 0.025 for k, v in skel_6.items()}

        # Build 4L reference with identical per-anchor deltas mapped via `fam`'s exact anchor partition
        anc_fam, _ = partition_expanded_depth_layers(4, 6, family=fam)
        skel_4 = build_tangent_skeleton_state_dict(cfg_4, fam)
        ref_tan_4: dict[str, torch.Tensor] = {}
        inv_map = {src_l: slot_l for slot_l, src_l in anc_fam.items()}
        for k4, v4 in skel_4.items():
            mapped_k6 = k4
            for src_l, slot_l in inv_map.items():
                if f".layers.{src_l}." in k4:
                    mapped_k6 = k4.replace(f".layers.{src_l}.", f".layers.{slot_l}.")
                    break
            ref_tan_4[k4] = core_tan.get(mapped_k6, torch.zeros_like(v4))

        sd_4 = merge_tangent_into_standalone_sd(
            target_config=cfg_4,
            family=fam,
            unscaled_tangent_sd=ref_tan_4,
            trunk_sd=trunk_sd,
            out_dtype=torch.float32,
            core_delta_scale=0.5,
        )
        sd_6 = merge_tangent_into_standalone_sd(
            target_config=cfg_6,
            family=fam,
            unscaled_tangent_sd=core_tan,
            trunk_sd=trunk_sd,
            out_dtype=torch.float32,
            core_delta_scale=0.5,
            zero_drift_interstitial=True,
            specialist_unscaled_tangent_sds=[sp1, sp2],
        )
        m4 = instantiate_hf_model(cfg_4).float().eval()
        m4.load_state_dict(sd_4, strict=True)
        m6 = instantiate_hf_model(cfg_6).float().eval()
        m6.load_state_dict(sd_6, strict=True)

        with torch.no_grad():
            diff = float((m4(x_ids).logits - m6(x_ids).logits).abs().max().item())
        assert diff < 1e-5, f"{fam} zero-drift depth insertion drifted at step 0 by {diff}"

        if fam in ("llama", "olmo"):
            rep = outpaint_causal_lm(
                guide_lm=None,
                target_lm=m6,
                family=fam,
                tokenizer=tok,
                spec_text="# Spec\nSolve Python and math problems.\n### User\nPing\n### Assistant\nPong\n---\n",
                d_guide_override=64,
                l_guide_override=4,
                skip_warm_start=True,
                rank=6,
                compile_steps=2,
                num_probes=2,
                specialist_grafts=[("coding", sp1), ("math", sp2)],
                seed=13,
                device="cpu",
            )
            assert rep.grafted_specialists == ["coding", "math"]
            if fam == "llama":
                assert float(m6.model.layers[1].self_attn.o_proj.weight.abs().max().item()) > 0.0
            else:
                assert float(m6.model.layers[1].post_attention_layernorm.weight.abs().max().item()) > 0.0

    # 2. Simultaneous width + depth expansion (`4L, d=64 -> 6L, d=96`) preserves step-0 logits to < 1e-5
    for fam, g_c, t_c in [
        (
            "llama",
            LlamaConfig(
                vocab_size=256,
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=4,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=16,
                max_position_embeddings=256,
                rms_norm_eps=1e-10,
            ),
            LlamaConfig(
                vocab_size=256,
                hidden_size=96,
                intermediate_size=192,
                num_hidden_layers=6,
                num_attention_heads=6,
                num_key_value_heads=3,
                head_dim=16,
                max_position_embeddings=256,
                rms_norm_eps=1e-10,
            ),
        ),
        (
            "olmo",
            Olmo2Config(
                vocab_size=256,
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=4,
                num_attention_heads=4,
                num_key_value_heads=4,
                head_dim=16,
                max_position_embeddings=256,
                pad_token_id=0,
                bos_token_id=1,
                eos_token_id=2,
                rms_norm_eps=1e-10,
            ),
            Olmo2Config(
                vocab_size=256,
                hidden_size=96,
                intermediate_size=192,
                num_hidden_layers=6,
                num_attention_heads=6,
                num_key_value_heads=6,
                head_dim=16,
                max_position_embeddings=256,
                pad_token_id=0,
                bos_token_id=1,
                eos_token_id=2,
                rms_norm_eps=1e-10,
            ),
        ),
    ]:
        torch.manual_seed(55)
        gm = instantiate_hf_model(g_c).float().eval()
        tm = instantiate_hf_model(t_c).float().eval()
        warm_start_target_from_guide(gm, tm, fam, fam, seed=55)
        with torch.no_grad():
            wd_diff = float((gm(x_ids).logits - tm(x_ids).logits).abs().max().item())
        assert wd_diff < 2e-4, f"{fam} simultaneous width+depth warm-start drifted by {wd_diff}"


def test_multi_specialist_orthogonal_grafting_and_rmsnorm_decoupling() -> None:
    from transformers import LlamaConfig
    from mvm.outpaint import (
        graft_specialist_tangent_into_slice,
        outpaint_causal_lm,
        partition_orthogonal_complement_slices,
    )
    from mvm.theseus import _project_1d_vec, warm_start_target_from_guide

    # 1. Verify exact `RMSNorm` diagonal orthogonality `P_j.T @ diag(gamma) @ P_k = 0` & `P_k.T @ diag(gamma) @ P_iso = 0`
    for d_g, d_t, n_sl in [(64, 128, 4), (32, 96, 3)]:
        p_iso, slices, stats = partition_orthogonal_complement_slices(d_g, d_t, num_slices=n_sl, seed=19)
        assert stats["max_p_iso_t_p_slice_err"] < 1e-6
        assert stats["max_cross_slice_err"] < 1e-6
        gamma_g = 0.5 + torch.rand(d_g, dtype=torch.float32) * 1.5
        gamma_t = _project_1d_vec(gamma_g, p_iso, is_norm_weight=True, is_rmsnorm=True)
        d_mat = torch.diag(gamma_t)
        for i, sl_i in enumerate(slices):
            assert float((sl_i.T @ d_mat @ p_iso).abs().max().item()) < 1e-5
            for j, sl_j in enumerate(slices):
                if i != j:
                    assert float((sl_i.T @ d_mat @ sl_j).abs().max().item()) < 1e-6

    # 2. Verify step-0 zero-drift specialist reader mounting + multi-slice specialist folding
    torch.manual_seed(71)
    g_cfg = LlamaConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=128,
    )
    t_cfg = LlamaConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=3,
        num_attention_heads=8,
        num_key_value_heads=4,
        head_dim=16,
        max_position_embeddings=128,
    )
    guide = instantiate_hf_model(g_cfg).float().eval()
    target = instantiate_hf_model(t_cfg).float().eval()
    warm_start_target_from_guide(guide, target, "llama", "llama", seed=71)

    skel_g = build_tangent_skeleton_state_dict(g_cfg, "llama")
    sp_coding = {k: torch.randn_like(v) * 0.03 for k, v in skel_g.items()}
    sp_math = {k: torch.randn_like(v) * 0.03 for k, v in skel_g.items()}

    p_iso_w, w_slices, _ = partition_orthogonal_complement_slices(64, 128, num_slices=2, seed=71)
    x_ids = torch.tensor([[1, 9, 24, 67, 111]], dtype=torch.long)
    with torch.no_grad():
        logits_pre = target(x_ids).logits.clone()
    w_graft_map = graft_specialist_tangent_into_slice(
        target, w_slices[0], sp_coding, d_guide=64, seed=71
    )
    assert len(w_graft_map) == 6  # 3 layers x (o_proj, down_proj)
    with torch.no_grad():
        logits_post_mount = target(x_ids).logits
    assert float((logits_pre - logits_post_mount).abs().max().item()) < 1e-5
    # Mounted reader responds on slice 0 (`P_0`) and leaves `P_iso` and `P_1` completely untouched
    wq0 = target.model.layers[0].self_attn.q_proj.weight.detach()
    assert float((wq0 @ w_slices[0]).abs().max().item()) > 1e-3
    assert float((wq0 @ w_slices[1]).abs().max().item()) < 1e-6

    # End-to-end 2-specialist orthogonal outpainting preserves `col(P_iso)` across all writers
    class _ByteTok:
        pad_token_id = 0
        eos_token_id = 2
        unk_token_id = 3
        eos_token = "<eos>"
        pad_token = "<pad>"
        unk_token = "<unk>"
        padding_side = "right"
        chat_template = None

        def convert_tokens_to_ids(self, _s: str) -> int:
            return 3

        def __call__(self, texts: str | list[str], *, padding: bool = False, truncation: bool = True, max_length: int = 256, add_special_tokens: bool = True, return_tensors: str = "pt") -> dict[str, torch.Tensor]:
            del truncation, return_tensors
            batch = [texts] if isinstance(texts, str) else list(texts)
            rows = [[1] + [4 + (b % 240) for b in t.encode("utf-8")[: max(1, max_length - 2)]] if add_special_tokens else [4 + (b % 240) for b in t.encode("utf-8")[: max(1, max_length - 1)]] for t in batch]
            rows = [r or [4] for r in rows]
            max_l = len(rows[0]) if (not padding or len(rows) == 1) else max(len(r) for r in rows)
            id_mat = [([0] * (max_l - len(r)) + r) if self.padding_side == "left" else (r + [0] * (max_l - len(r))) for r in rows]
            mask_mat = [([0] * (max_l - len(r)) + [1] * len(r)) if self.padding_side == "left" else ([1] * len(r) + [0] * (max_l - len(r))) for r in rows]
            return {"input_ids": torch.tensor(id_mat, dtype=torch.long), "attention_mask": torch.tensor(mask_mat, dtype=torch.long)}

        def decode(self, ids: torch.Tensor | list[int], skip_special_tokens: bool = True) -> str:
            del skip_special_tokens
            seq = ids.tolist() if torch.is_tensor(ids) else list(ids)
            return bytes([max(32, min(126, (int(v) - 4) % 95 + 32)) for v in seq if int(v) >= 4]).decode("ascii", errors="ignore") or "ok"

    target_fresh = instantiate_hf_model(t_cfg).float().eval()
    warm_start_target_from_guide(guide, target_fresh, "llama", "llama", seed=71)
    ref_o0 = target_fresh.model.layers[0].self_attn.o_proj.weight.detach().clone()
    rep_sp = outpaint_causal_lm(
        guide_lm=None,
        target_lm=target_fresh,
        family="llama",
        tokenizer=_ByteTok(),
        spec_text="# Multi-Skill Spec\n### User\nHi\n### Assistant\nHello\n---\n",
        d_guide_override=64,
        l_guide_override=3,
        skip_warm_start=True,
        rank=8,
        compile_steps=2,
        num_probes=2,
        specialist_grafts=[("coding", sp_coding), ("math", sp_math)],
        seed=71,
        device="cpu",
    )
    assert rep_sp.recursive_rounds == 2
    assert rep_sp.grafted_specialists == ["coding", "math"]
    dw_o0 = target_fresh.model.layers[0].self_attn.o_proj.weight.detach() - ref_o0
    assert float(dw_o0.abs().max().item()) > 0.0
    assert float((p_iso_w.T @ dw_o0).abs().max().item()) < 1e-5


def test_multidomain_queries_and_self_verified_consensus_filtering() -> None:
    from mvm.engine import _build_specialist_eval_profiles
    from mvm.eval_harness import parse_optimize_for
    from mvm.outpaint import _select_self_verified_candidate, build_multidomain_outpaint_queries

    multi_spec = (
        "# Assistant Spec\n"
        "Write clean Python `def ` functions, solve quantitative word problems ending with `#### <number>`, "
        'emit RFC-8259 JSON `{"tool_calls": ...}`, and obey `IFEval` no commas / lowercase constraints.\n'
    )
    qs = build_multidomain_outpaint_queries(multi_spec, num_queries=12, seed=42)
    tags = [t for (t, _) in qs]
    assert len(qs) == 12
    assert set(tags) == {"coding", "math", "tool_json", "ifeval"}

    dummy_ids = torch.tensor([10, 11, 12], dtype=torch.long)
    # 1. Math `maj@4` consensus accepts majority answer (preferring `####`) and rejects 4-way disagreement
    math_ok = _select_self_verified_candidate(
        "math",
        "Solve and end with #### <number>",
        [
            ("Step 1: 6 * 7 = 43. #### 43", dummy_ids),
            ("6 * 7 = 42, plus 10 is 52.", dummy_ids),
            ("First 6*7=42, then 42+10=52.\n#### 52", dummy_ids),
            ("42 + 10 = 52.\n#### 52", dummy_ids),
        ],
    )
    assert math_ok is not None and "#### 52" in math_ok
    math_disagree = _select_self_verified_candidate(
        "math",
        "Solve and end with #### <number>",
        [
            ("#### 11", dummy_ids),
            ("#### 12", dummy_ids),
            ("#### 13", dummy_ids),
            ("#### 14", dummy_ids),
        ],
    )
    assert math_disagree is None

    # 2. Coding AST validation accepts valid functions with `return` and rejects syntax errors / unsafe imports
    code_ok = _select_self_verified_candidate(
        "coding",
        "Write add(a, b)",
        [
            ("```python\ndef add(a, b)\n    return a + b\n```", dummy_ids),
            ("```python\nimport subprocess\ndef add(a, b):\n    return subprocess.call([])\n```", dummy_ids),
            ("```python\ndef add(a: int, b: int) -> int:\n    return a + b\n```", dummy_ids),
        ],
    )
    assert code_ok is not None and "return a + b" in code_ok
    assert _select_self_verified_candidate("coding", "Write f()", [("def f():\n    pass", dummy_ids)]) is None

    # 3. Tool JSON schema validation (active vs missing-parameter abstention)
    active_q = 'User Request: Scale `api` to 3.\nRespond ONLY with valid JSON `{"tool_calls": ...}`.'
    abstain_q = 'If any required parameter is missing, emit `{"tool_calls": []}`.'
    assert (
        _select_self_verified_candidate(
            "tool_json",
            active_q,
            [('{"tool_calls": []}', dummy_ids), ('{"tool_calls": [{"name": "scale", "arguments": {"n": 3}}]}', dummy_ids)],
        )
        == '{"tool_calls": [{"name": "scale", "arguments": {"n": 3}}]}'
    )
    assert (
        _select_self_verified_candidate(
            "tool_json",
            abstain_q,
            [('{"tool_calls": [{"name": "x", "arguments": {}}]}', dummy_ids), ('{"tool_calls": []}', dummy_ids)],
        )
        == '{"tool_calls": []}'
    )

    # 4. IFEval formatting constraint check & specialist profile ranking
    ifeval_q = "Explain hashing using only lowercase letters and no commas anywhere."
    assert (
        _select_self_verified_candidate(
            "ifeval",
            ifeval_q,
            [("Hashing maps keys, fast.", dummy_ids), ("hashing maps keys to buckets in constant time.", dummy_ids)],
        )
        == "hashing maps keys to buckets in constant time."
    )
    profs = _build_specialist_eval_profiles(parse_optimize_for("math=2.0,coding=1.0"), max_specialists=3)
    assert [name for name, _ in profs[:2]] == ["math", "coding"]

    # 5. Staged GPU offloading interface check (`PromptEncoder.offload_to_cpu`)
    pe_fb = PromptEncoder(use_hash_fallback=True)
    pe_fb.offload_to_cpu()
    pe_fb._ensure_on_device()
    assert pe_fb.encode(["hello"]).shape == (1, 768)


def test_v08_middle_band_depth_and_repaint_block_inpainting() -> None:
    from mvm.flow_generator import FlowGeneratorConfig, LapeFlowTransformer
    from mvm.tangent_manifold import (
        interpolate_expanded_depth_coordinate,
        partition_expanded_depth_layers,
    )

    # 1. `l_anchor >= 8` CausalLMs preserve early (`0..3`) and late (`12..15`) circuits 1-to-1
    anc_map, inter_slots = partition_expanded_depth_layers(16, 20, family="llama")
    assert len(anc_map) == 16
    assert inter_slots == [5, 8, 11, 14]
    for e_i in range(4):
        assert anc_map[e_i] == e_i
    for off in range(4):
        assert anc_map[16 + off] == 12 + off
    for lt in range(20):
        alpha = interpolate_expanded_depth_coordinate(lt, 16, 20, family="llama", anchor_slot_to_src=anc_map)
        if lt in anc_map:
            assert abs(alpha - float(anc_map[lt])) < 1e-6
        else:
            assert 4.0 < alpha < 11.0

    # 2. RePaint masked OT block flow inpainting pins anchor blocks identically to native `L_anchor` ODE
    torch.manual_seed(91)
    f_cfg = FlowGeneratorConfig(
        latent_dim=16,
        lape_dim=32,
        prompt_dim=32,
        max_prompt_tokens=4,
        d_model=32,
        num_layers=2,
        num_heads=4,
        subspace_rank=8,
        subspace_layers=2,
        sliding_block_rank=8,
        sliding_block_layers=2,
        eval_cond_dim=7,
    )
    gen = LapeFlowTransformer(f_cfg).float().eval()
    gen.prior_bank["hf_llama_1b"] = {
        "sliding_blocks": {
            "bp_id": 0,
            "r_nb": 4,
            "r_blk": 6,
            "anchor_num_layers": 4,
            "layer_prefix": "base_model.model.model.layers.",
            "nb_mean": torch.zeros((4, 16), dtype=torch.float32),
            "nb_basis_vh": torch.eye(4, 64, dtype=torch.float32),
            "nb_scales": torch.ones(4, dtype=torch.float32),
            "depth_means": torch.zeros((4, 6, 16), dtype=torch.float32),
            "blk_basis_vh": torch.eye(6, 96, dtype=torch.float32),
            "blk_scales": torch.ones(6, dtype=torch.float32),
        }
    }
    p_emb = torch.randn(32, dtype=torch.float32)
    p_tok = torch.randn(4, 32, dtype=torch.float32)
    p_msk = torch.ones(4, dtype=torch.bool)
    ew = torch.tensor([0.2, 0.5, 0.3, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32)

    c_anc = gen.sample_sliding_coordinates(
        blueprint_name="hf_llama_1b",
        n_blocks=4,
        prompt_emb=p_emb,
        prompt_tokens=p_tok,
        prompt_mask=p_msk,
        steps=8,
        cfg_scale=1.8,
        seed=123,
        eval_weights=ew,
        repaint_inpaint=True,
    )
    c_exp = gen.sample_sliding_coordinates(
        blueprint_name="hf_llama_1b",
        n_blocks=6,
        prompt_emb=p_emb,
        prompt_tokens=p_tok,
        prompt_mask=p_msk,
        steps=8,
        cfg_scale=1.8,
        seed=123,
        eval_weights=ew,
        repaint_inpaint=True,
    )
    anc4, inter4 = partition_expanded_depth_layers(4, 6, family="llama")
    assert float((c_exp[0] - c_anc[0]).abs().max().item()) < 1e-6
    for lt_s, lg_s in anc4.items():
        assert float((c_exp[1 + lt_s] - c_anc[1 + lg_s]).abs().max().item()) < 1e-6
    for lt_i in inter4:
        assert float(c_exp[1 + lt_i, :6].abs().max().item()) > 1e-4


def test_v08_superposition_rank_packing_and_zero_order_subspace_gain() -> None:
    from transformers import LlamaConfig, Olmo2Config
    from mvm.outpaint import outpaint_causal_lm, partition_orthogonal_complement_slices
    from mvm.tangent_manifold import build_tangent_skeleton_state_dict, pack_multi_draw_tangent_sds
    from mvm.theseus import warm_start_target_from_guide

    # 1. Multi-draw `rank > 12` packing doubles singular rank without double-inflating shared dominant modes
    torch.manual_seed(104)
    g_llama_cfg = LlamaConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=128,
        rms_norm_eps=1e-10,
    )
    t_llama_cfg = LlamaConfig(
        vocab_size=256,
        hidden_size=96,
        intermediate_size=192,
        num_hidden_layers=3,
        num_attention_heads=6,
        num_key_value_heads=3,
        head_dim=16,
        max_position_embeddings=128,
        rms_norm_eps=1e-10,
    )
    skel = build_tangent_skeleton_state_dict(g_llama_cfg, "llama", rank=12)
    draw1 = {k: torch.randn_like(v) * 0.04 for k, v in skel.items()}
    draw2 = {k: torch.randn_like(v) * 0.04 for k, v in skel.items()}
    packed = pack_multi_draw_tangent_sds([draw1, draw2])
    kb_test = "base_model.model.model.layers.0.mlp.gate_proj.lora_B.weight"
    ka_test = "base_model.model.model.layers.0.mlp.gate_proj.lora_A.weight"
    assert packed[kb_test].shape[0] == 24
    assert packed[ka_test].shape[0] == 24
    dw_packed = packed[kb_test].T @ packed[ka_test]
    sv_packed = torch.linalg.svdvals(dw_packed)
    assert int((sv_packed > 1e-4).sum().item()) >= 20
    sv1_top = float(torch.linalg.svdvals(draw1[kb_test].T @ draw1[ka_test])[0].item())
    sv2_top = float(torch.linalg.svdvals(draw2[kb_test].T @ draw2[ka_test])[0].item())
    assert float(sv_packed[0].item()) <= max(sv1_top, sv2_top) * 1.36

    # 2. SwiGLU & GQA head superposition exact identity at `DeltaW == 0` across Llama & OLMo-2, plus non-linear diversity at `DeltaW != 0`
    x_ids = torch.tensor([[1, 14, 33, 78, 120]], dtype=torch.long)
    for fam, gc, tc in [
        ("llama", g_llama_cfg, t_llama_cfg),
        (
            "olmo",
            Olmo2Config(
                vocab_size=256,
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=3,
                num_attention_heads=4,
                num_key_value_heads=4,
                head_dim=16,
                max_position_embeddings=128,
                pad_token_id=0,
                bos_token_id=1,
                eos_token_id=2,
                rms_norm_eps=1e-10,
            ),
            Olmo2Config(
                vocab_size=256,
                hidden_size=96,
                intermediate_size=192,
                num_hidden_layers=3,
                num_attention_heads=6,
                num_key_value_heads=6,
                head_dim=16,
                max_position_embeddings=128,
                pad_token_id=0,
                bos_token_id=1,
                eos_token_id=2,
                rms_norm_eps=1e-10,
            ),
        ),
    ]:
        gm = instantiate_hf_model(gc).float().eval()
        tm_zero = instantiate_hf_model(tc).float().eval()
        zero_sp = build_tangent_skeleton_state_dict(gc, fam, rank=12)
        for zk in zero_sp:
            zero_sp[zk] = torch.zeros_like(zero_sp[zk])
        warm_start_target_from_guide(
            gm,
            tm_zero,
            fam,
            fam,
            seed=42,
            specialist_tangent_sds=[zero_sp, zero_sp],
            superposition_alpha=0.25,
        )
        with torch.no_grad():
            z_diff = float((gm(x_ids).logits - tm_zero(x_ids).logits).abs().max().item())
        assert z_diff < 2e-4, f"{fam} zero-delta superposition drifted by {z_diff}"

    gm_l = instantiate_hf_model(g_llama_cfg).float().eval()
    tm_dup = instantiate_hf_model(t_llama_cfg).float().eval()
    tm_sup = instantiate_hf_model(t_llama_cfg).float().eval()
    warm_start_target_from_guide(gm_l, tm_dup, "llama", "llama", seed=42)
    warm_start_target_from_guide(
        gm_l,
        tm_sup,
        "llama",
        "llama",
        seed=42,
        specialist_tangent_sds=[packed, draw2],
        superposition_alpha=0.24,
    )
    # Extra SwiGLU rows (128..191) and extra GQA Q heads (64..95) now carry distinct specialist directions
    assert (
        float(
            (
                tm_sup.model.layers[0].mlp.gate_proj.weight[128:]
                - tm_dup.model.layers[0].mlp.gate_proj.weight[128:]
            )
            .abs()
            .max()
            .item()
        )
        > 1e-3
    )
    assert (
        float(
            (
                tm_sup.model.layers[0].self_attn.q_proj.weight[64:]
                - tm_dup.model.layers[0].self_attn.q_proj.weight[64:]
            )
            .abs()
            .max()
            .item()
        )
        > 1e-3
    )

    # 3. Zero-backprop (`compile_steps=0`) & calibrated (`compile_steps=2`) subspace gain search
    class _MiniTok:
        pad_token_id = 0
        eos_token_id = 2
        unk_token_id = 3
        eos_token = "<eos>"
        pad_token = "<pad>"
        unk_token = "<unk>"
        padding_side = "right"
        chat_template = None

        def convert_tokens_to_ids(self, _s: str) -> int:
            return 3

        def __call__(self, texts: str | list[str], *, padding: bool = False, truncation: bool = True, max_length: int = 256, add_special_tokens: bool = True, return_tensors: str = "pt") -> dict[str, torch.Tensor]:
            del truncation, return_tensors
            batch = [texts] if isinstance(texts, str) else list(texts)
            rows = [[1] + [4 + (b % 240) for b in t.encode("utf-8")[: max(1, max_length - 2)]] if add_special_tokens else [4 + (b % 240) for b in t.encode("utf-8")[: max(1, max_length - 1)]] for t in batch]
            rows = [r or [4] for r in rows]
            max_l = len(rows[0]) if (not padding or len(rows) == 1) else max(len(r) for r in rows)
            id_mat = [([0] * (max_l - len(r)) + r) if self.padding_side == "left" else (r + [0] * (max_l - len(r))) for r in rows]
            mask_mat = [([0] * (max_l - len(r)) + [1] * len(r)) if self.padding_side == "left" else ([1] * len(r) + [0] * (max_l - len(r))) for r in rows]
            return {"input_ids": torch.tensor(id_mat, dtype=torch.long), "attention_mask": torch.tensor(mask_mat, dtype=torch.long)}

        def decode(self, ids: torch.Tensor | list[int], skip_special_tokens: bool = True) -> str:
            del skip_special_tokens
            seq = ids.tolist() if torch.is_tensor(ids) else list(ids)
            return bytes([max(32, min(126, (int(v) - 4) % 95 + 32)) for v in seq if int(v) >= 4]).decode("ascii", errors="ignore") or "ok"

    p_iso_sup, _, _ = partition_orthogonal_complement_slices(64, 96, num_slices=2, seed=42)
    ref_o0 = tm_sup.model.layers[0].self_attn.o_proj.weight.detach().clone()
    rep_z = outpaint_causal_lm(
        guide_lm=None,
        target_lm=tm_sup,
        family="llama",
        tokenizer=_MiniTok(),
        spec_text="# Spec\n### User\nSolve 2+2\n### Assistant\n4\n---\n",
        d_guide_override=64,
        l_guide_override=3,
        skip_warm_start=True,
        rank=8,
        compile_steps=0,
        num_probes=2,
        specialist_grafts=[("coding", packed), ("math", draw2)],
        seed=42,
        device="cpu",
    )
    assert rep_z.compile_steps == 0
    assert len(rep_z.subspace_gains) == 2
    dw_z = tm_sup.model.layers[0].self_attn.o_proj.weight.detach() - ref_o0
    assert float((p_iso_sup.T @ dw_z).abs().max().item()) < 1e-5


def test_v08_humaneval_bbh_and_docs_recall_harness() -> None:
    from transformers import LlamaConfig
    from mvm.eval_harness import (
        CAPABILITY_AXES,
        KNOWN_GATE_KEYS,
        assemble_humaneval_program,
        evaluate_docs_recall,
        extract_bbh_answer,
        parse_eval_rubric,
        parse_optimize_for,
        run_humaneval_check,
    )

    assert "humaneval" in CAPABILITY_AXES and "bbh" in CAPABILITY_AXES
    assert len(CAPABILITY_AXES) == 9
    assert {"humaneval", "bbh", "docs_recall", "docs_exact"}.issubset(KNOWN_GATE_KEYS)

    opt = parse_optimize_for("humaneval=1.0,bbh=1.0")
    assert opt.shape == (9,)
    idx_he = CAPABILITY_AXES.index("humaneval")
    idx_bbh = CAPABILITY_AXES.index("bbh")
    assert abs(float(opt[idx_he].item()) - 0.5) < 1e-6
    assert abs(float(opt[idx_bbh].item()) - 0.5) < 1e-6

    rub = parse_eval_rubric("## Eval\n- humaneval: 40%\n- bbh: 55%\n- docs_recall: 75%\n")
    assert rub is not None
    assert rub.gates == {"humaneval": 40.0, "bbh": 55.0, "docs_recall": 75.0}

    # 1. HumanEval assembly + sandbox execution (both body continuation and full def re-emission)
    he_prompt = (
        "from typing import List\n\n\n"
        "def double_evens(xs: List[int]) -> List[int]:\n"
        '    """Double even integers and keep odd integers unchanged."""\n'
    )
    he_test = (
        "def check(candidate):\n"
        "    assert candidate([1, 2, 3, 4]) == [1, 4, 3, 8]\n"
        "    assert candidate([]) == []\n"
    )
    prog_body = assemble_humaneval_program(
        he_prompt, "    return [x * 2 if x % 2 == 0 else x for x in xs]\n```\n", "double_evens"
    )
    assert run_humaneval_check(prog_body, he_test, "double_evens")
    prog_redef = assemble_humaneval_program(
        he_prompt,
        "def double_evens(xs: List[int]) -> List[int]:\n    return [x * 2 if x % 2 == 0 else x for x in xs]\n",
        "double_evens",
    )
    assert run_humaneval_check(prog_redef, he_test, "double_evens")
    prog_bad = assemble_humaneval_program(he_prompt, "    return xs\n", "double_evens")
    assert not run_humaneval_check(prog_bad, he_test, "double_evens")

    # 2. BBH answer extraction across boolean, option, and Yes/No formats
    assert extract_bbh_answer("Step 1: True and False is False. Answer: False", "boolean_expressions") == "False"
    assert extract_bbh_answer("Therefore Bob holds Lolita. Answer: (c)", "tracking_shuffled_objects_three_objects") == "(C)"
    assert extract_bbh_answer("Maya lies so Liam tells the truth. Answer: yes", "web_of_lies") == "Yes"

    # 3. Closed-book `evaluate_docs_recall`
    class _FixedTok:
        pad_token_id = 0
        eos_token_id = 2
        unk_token_id = 3
        eos_token = "<eos>"
        pad_token = "<pad>"
        unk_token = "<unk>"
        padding_side = "left"
        chat_template = None

        def convert_tokens_to_ids(self, _s: str) -> int:
            return 3

        def __call__(self, texts: str | list[str], *, padding: bool = False, truncation: bool = True, max_length: int = 256, add_special_tokens: bool = True, return_tensors: str = "pt") -> dict[str, torch.Tensor]:
            del padding, truncation, max_length, add_special_tokens, return_tensors
            batch = [texts] if isinstance(texts, str) else list(texts)
            return {
                "input_ids": torch.tensor([[1, 5, 6] for _ in batch], dtype=torch.long),
                "attention_mask": torch.ones((len(batch), 3), dtype=torch.long),
            }

        def decode(self, _ids: Any, skip_special_tokens: bool = True) -> str:
            del skip_special_tokens
            return "Use port `8443` with flag `--tls-strict` and error code `ERR_QUORUM_42`."

    tiny_m = instantiate_hf_model(
        LlamaConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=16,
            max_position_embeddings=64,
        )
    ).float().eval()
    doc_md = "## Cluster TLS\n- **Quorum Endpoint**: Bind port `8443` with `--tls-strict` (halts with `ERR_QUORUM_42` on split brain).\n"
    dr_val = evaluate_docs_recall(tiny_m, _FixedTok(), doc_md, split="val", max_new_tokens=4, device="cpu")
    dr_tst = evaluate_docs_recall(tiny_m, _FixedTok(), doc_md, split="test", max_new_tokens=4, device="cpu")
    assert dr_val["token_recall_pct"] == 100.0 and dr_val["entry_exact_pct"] == 100.0
    assert dr_tst["token_recall_pct"] == 100.0 and dr_tst["entry_exact_pct"] == 100.0

    # Multi-function HumanEval prompts preserve helper definitions when the model re-emits `def <entry_point>`
    multi_he_prompt = (
        "def is_palindrome(string: str) -> bool:\n"
        "    return string == string[::-1]\n\n\n"
        "def make_palindrome(string: str) -> str:\n"
        '    """Find the shortest palindrome that begins with a supplied string."""\n'
    )
    multi_he_gen = (
        "def make_palindrome(string: str) -> str:\n"
        "    if not string:\n"
        "        return ''\n"
        "    i = 0\n"
        "    while not is_palindrome(string[i:]):\n"
        "        i += 1\n"
        "    return string + string[:i][::-1]\n"
    )
    multi_he_test = (
        "def check(candidate):\n"
        "    assert candidate('') == ''\n"
        "    assert candidate('cata') == 'catac'\n"
    )
    prog_multi = assemble_humaneval_program(multi_he_prompt, multi_he_gen, "make_palindrome")
    assert run_humaneval_check(prog_multi, multi_he_test, "make_palindrome")


def test_gemma_tied_widening_joint_width_depth_and_32l_eval_head_resampling(tmp_path: Path) -> None:
    from safetensors.torch import save_file
    from transformers import Gemma3TextConfig, LlamaConfig, Olmo2Config

    from mvm.autoconfig_planner import build_anchor_hf_config, solve_family_topology
    from mvm.eval_harness import CAPABILITY_AXES, EvalRubric, evaluate_vended_directory_splits, parse_optimize_for
    from mvm.flow_generator import FlowGeneratorConfig, LapeFlowTransformer
    from mvm.outpaint import outpaint_causal_lm
    from mvm.tangent_manifold import partition_expanded_depth_layers
    from mvm.theseus import warm_start_target_from_guide

    # 1. Scaling `--params` upward never drops pretrained layers or width across all 4 CausalLM families
    for fam in ("llama", "gemma", "qwen", "olmo"):
        anc = build_anchor_hf_config(fam)
        for budget in (2_000_000_000, 3_000_000_000, 4_000_000_000):
            scaled_cfg = solve_family_topology(fam, target_params=budget)
            assert int(scaled_cfg.num_hidden_layers) >= int(anc.num_hidden_layers), (
                f"{fam} @ {budget} dropped layers {anc.num_hidden_layers} -> {scaled_cfg.num_hidden_layers}"
            )
            assert int(scaled_cfg.hidden_size) >= int(anc.hidden_size), (
                f"{fam} @ {budget} dropped width {anc.hidden_size} -> {scaled_cfg.hidden_size}"
            )

    # 2. ModernBERT expanded depth preserves period-3 (`idx % 3 == 0`) global/local attention alignment
    mb_anc, _ = partition_expanded_depth_layers(22, 31, family="modernbert")
    assert len(mb_anc) == 22
    for slot_t, src_g in mb_anc.items():
        assert (slot_t % 3 == 0) == (src_g % 3 == 0)

    # 3. Widened Gemma-3 (`tie_word_embeddings=True`, non-integer 2.5x width `64 -> 160` + `6L -> 12L`)
    # preserves exact step-0 output logits without double `sqrt(d_g / d_t)` attenuation!
    torch.manual_seed(404)
    g_gemma_cfg = Gemma3TextConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        query_pre_attn_scalar=16,
        max_position_embeddings=512,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        tie_word_embeddings=True,
        rms_norm_eps=1e-12,
    )
    t_gemma_cfg = Gemma3TextConfig(
        vocab_size=256,
        hidden_size=160,
        intermediate_size=320,
        num_hidden_layers=12,
        num_attention_heads=10,
        num_key_value_heads=5,
        head_dim=16,
        query_pre_attn_scalar=16,
        max_position_embeddings=512,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        tie_word_embeddings=True,
        rms_norm_eps=1e-12,
    )
    g_gemma = instantiate_hf_model(g_gemma_cfg).float().eval()
    t_gemma = instantiate_hf_model(t_gemma_cfg).float().eval()
    warm_start_target_from_guide(g_gemma, t_gemma, "gemma", "gemma", seed=404)
    x_ids = torch.tensor([[2, 19, 41, 88, 123]], dtype=torch.long)
    with torch.no_grad():
        lg_g = g_gemma(x_ids).logits
        lg_t = t_gemma(x_ids).logits
    assert float((lg_g - lg_t).abs().max().item()) < 2e-5

    # 4. Simultaneous width + depth expansion (`64 -> 96`, `4L -> 6L`) unlocks interstitial layers on BOTH pre-norm & post-norm
    class _MiniTok:
        pad_token_id = 0
        eos_token_id = 2
        unk_token_id = 3
        eos_token = "<eos>"
        pad_token = "<pad>"
        unk_token = "<unk>"
        padding_side = "right"
        chat_template = None

        def convert_tokens_to_ids(self, _s: str) -> int:
            return 3

        def __call__(self, texts: str | list[str], *, padding: bool = False, truncation: bool = True, max_length: int = 256, add_special_tokens: bool = True, return_tensors: str = "pt") -> dict[str, torch.Tensor]:
            del truncation, return_tensors
            batch = [texts] if isinstance(texts, str) else list(texts)
            rows = [[1] + [4 + (b % 220) for b in t.encode("utf-8")[: max(1, max_length - 2)]] if add_special_tokens else [4 + (b % 220) for b in t.encode("utf-8")[: max(1, max_length - 1)]] for t in batch]
            rows = [r or [4] for r in rows]
            max_l = len(rows[0]) if (not padding or len(rows) == 1) else max(len(r) for r in rows)
            id_mat = [([0] * (max_l - len(r)) + r) if self.padding_side == "left" else (r + [0] * (max_l - len(r))) for r in rows]
            mask_mat = [([0] * (max_l - len(r)) + [1] * len(r)) if self.padding_side == "left" else ([1] * len(r) + [0] * (max_l - len(r))) for r in rows]
            return {"input_ids": torch.tensor(id_mat, dtype=torch.long), "attention_mask": torch.tensor(mask_mat, dtype=torch.long)}

        def decode(self, ids: Any, skip_special_tokens: bool = True) -> str:
            del skip_special_tokens
            seq = ids.tolist() if hasattr(ids, "tolist") else list(ids)
            return "".join(chr(97 + (int(i) % 26)) for i in seq if int(i) > 3) or "ok"

    spec_joint = "Concise Python assistant.\n\n### User\n Compute 3 + 4.\n### Assistant\n7\n---\n"
    g_ll = instantiate_hf_model(
        LlamaConfig(vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=512, pad_token_id=0, bos_token_id=1, eos_token_id=2)
    ).float().eval()
    t_ll = instantiate_hf_model(
        LlamaConfig(vocab_size=256, hidden_size=96, intermediate_size=192, num_hidden_layers=6, num_attention_heads=6, num_key_value_heads=3, head_dim=16, max_position_embeddings=512, pad_token_id=0, bos_token_id=1, eos_token_id=2)
    ).float().eval()
    rep_joint_ll = outpaint_causal_lm(
        guide_lm=g_ll,
        target_lm=t_ll,
        family="llama",
        tokenizer=_MiniTok(),
        spec_text=spec_joint,
        rank=4,
        compile_steps=1,
        num_probes=1,
        recursive_rounds=2,
        use_consensus_verification=False,
        seed=51,
        device="cpu",
    )
    assert rep_joint_ll.recursive_rounds == 3  # 2 width slices + 1 interstitial depth round
    _, inter_ll = partition_expanded_depth_layers(4, 6, family="llama")
    assert any(
        float(t_ll.model.layers[li].mlp.down_proj.weight.abs().max().item()) > 1e-6
        for li in inter_ll
    )

    g_ol = instantiate_hf_model(
        Olmo2Config(vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=512, pad_token_id=0, bos_token_id=1, eos_token_id=2)
    ).float().eval()
    t_ol = instantiate_hf_model(
        Olmo2Config(vocab_size=256, hidden_size=96, intermediate_size=192, num_hidden_layers=6, num_attention_heads=6, num_key_value_heads=6, max_position_embeddings=512, pad_token_id=0, bos_token_id=1, eos_token_id=2)
    ).float().eval()
    rep_joint_ol = outpaint_causal_lm(
        guide_lm=g_ol,
        target_lm=t_ol,
        family="olmo",
        tokenizer=_MiniTok(),
        spec_text=spec_joint,
        rank=4,
        compile_steps=1,
        num_probes=1,
        recursive_rounds=2,
        use_consensus_verification=False,
        seed=52,
        device="cpu",
    )
    assert rep_joint_ol.recursive_rounds == 3
    # Non-interstitial post-norms must stay constant within each residue class mod 64
    pnorm0 = t_ol.model.layers[0].post_feedforward_layernorm.weight.detach()
    for r_c in range(32):
        assert abs(float(pnorm0[r_c] - pnorm0[r_c + 64])) < 1e-6

    # Gemma-3 joint width+depth outpainting applies scalar post-norm variance compensation while preserving exact residue-class symmetry!
    rep_joint_gm = outpaint_causal_lm(
        guide_lm=g_gemma,
        target_lm=t_gemma,
        family="gemma",
        tokenizer=_MiniTok(),
        spec_text=spec_joint,
        skip_warm_start=True,
        rank=4,
        compile_steps=1,
        num_probes=1,
        recursive_rounds=2,
        use_consensus_verification=False,
        seed=53,
        device="cpu",
    )
    assert rep_joint_gm.recursive_rounds == 3
    gpnorm0 = t_gemma.model.layers[0].post_feedforward_layernorm.weight.detach()
    for idx_j in range(160):
        assert abs(float(gpnorm0[idx_j] - gpnorm0[idx_j % 64])) < 1e-6

    # 5. `LatentEvalHead` 32L (`1 + 32 = 33 > 29`) block resampling + `9 <-> 7` semantic axis mapping
    gen7 = LapeFlowTransformer(
        FlowGeneratorConfig(
            latent_dim=16,
            lape_dim=16,
            prompt_dim=32,
            d_model=32,
            num_layers=1,
            num_heads=2,
            subspace_rank=8,
            subspace_layers=1,
            sliding_block_rank=8,
            sliding_block_layers=1,
            max_blueprints=4,
            eval_cond_dim=7,
        )
    ).eval()
    assert gen7.latent_eval_head is not None
    with torch.no_grad():
        nn.init.normal_(gen7.latent_eval_head.net[-1].weight, std=0.1)
    gen7.prior_bank["hf_llama_1b"] = {
        "sliding_blocks": {
            "bp_id": 0,
            "anchor_num_layers": 16,
            "depth_means": torch.zeros(16, 8),
        }
    }
    gen7.prior_bank["hf_qwen_1b"] = {
        "sliding_blocks": {
            "bp_id": 1,
            "anchor_num_layers": 28,
            "depth_means": torch.zeros(28, 8),
        }
    }
    v9 = parse_optimize_for("tool_active=1,ifeval=1")
    assert v9.shape == (9,) and len(CAPABILITY_AXES) == 9
    v7_aligned = gen7._align_eval_vec(v9, device=torch.device("cpu"), dtype=torch.float32)
    assert v7_aligned.shape == (7,)
    # `tool_active` (v0.7 idx 3) and `ifeval` (v0.7 idx 5) each preserve 0.5 weight!
    assert abs(float(v7_aligned[3].item()) - 0.5) < 1e-6
    assert abs(float(v7_aligned[5].item()) - 0.5) < 1e-6

    # Area-pooled 32L trajectory evaluates identically on `LatentEvalHead` to its 16L anchor & backprops to all 32 blocks!
    glob_1 = torch.randn(1, 1, 8)
    blks_16 = torch.linspace(-1.0, 1.0, 16).view(1, 16, 1).expand(1, 16, 8).clone()
    blks_32 = blks_16.repeat_interleave(2, dim=1).clone().requires_grad_(True)
    seq_16 = torch.cat([glob_1, blks_16], dim=1)
    seq_32 = torch.cat([glob_1, blks_32], dim=1)
    pred_16 = gen7.predict_latent_eval_delta(
        seq_16, torch.ones(1), torch.zeros(1, dtype=torch.long), window_valid_mask=torch.ones(1, 17, dtype=torch.bool)
    )
    pred_32 = gen7.predict_latent_eval_delta(
        seq_32, torch.ones(1), torch.zeros(1, dtype=torch.long)
    )
    assert torch.allclose(pred_16, pred_32, atol=1e-5)
    pred_32.sum().backward()
    assert blks_32.grad is not None and bool((blks_32.grad.abs().sum(dim=-1) > 0).all().item())

    # 6. Moved checkpoint directory with bare basename `docs_files` never crashes `evaluate_vended_directory_splits`
    doc_md_local = "## Cluster TLS\n- **Quorum Endpoint**: Bind port `8443` with `--tls-strict` (halts with `ERR_QUORUM_42` on split brain).\n"

    class _LocalDocTok:
        pad_token_id = 0
        eos_token_id = 2
        unk_token_id = 3
        eos_token = "<eos>"
        pad_token = "<pad>"
        unk_token = "<unk>"
        padding_side = "left"
        chat_template = None

        def convert_tokens_to_ids(self, _s: str) -> int:
            return 3

        def __call__(self, texts: str | list[str], *, padding: bool = False, truncation: bool = True, max_length: int = 256, add_special_tokens: bool = True, return_tensors: str = "pt") -> dict[str, torch.Tensor]:
            del padding, truncation, max_length, add_special_tokens, return_tensors
            batch = [texts] if isinstance(texts, str) else list(texts)
            return {
                "input_ids": torch.tensor([[1, 5, 6] for _ in batch], dtype=torch.long),
                "attention_mask": torch.ones((len(batch), 3), dtype=torch.long),
            }

        def decode(self, _ids: Any, skip_special_tokens: bool = True) -> str:
            del skip_special_tokens
            return "Use port `8443` with flag `--tls-strict` and error code `ERR_QUORUM_42`."

    moved_dir = tmp_path / "moved_vended_llm"
    moved_dir.mkdir()
    tiny_cfg = LlamaConfig(
        vocab_size=256,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=64,
    )
    tiny_cfg.save_pretrained(moved_dir)
    tiny_v_m = instantiate_hf_model(tiny_cfg).float().eval()
    save_file(tiny_v_m.state_dict(), moved_dir / "model.safetensors")
    (moved_dir / "mvm_docs_context.md").write_text(doc_md_local, encoding="utf-8")
    (moved_dir / "mvm_metadata.json").write_text(
        json.dumps(
            {
                "hf_family": "llama",
                "topology": {"hidden_size": 32, "layers": 2},
                "outpaint": {"docs_files": ["nonexistent_subdir/endpoints.md"]},
            }
        ),
        encoding="utf-8",
    )
    import mvm.eval_harness as eh_mod

    orig_loader = eh_mod._load_model_dir_for_eval
    eh_mod._load_model_dir_for_eval = lambda *_a, **_kw: (tiny_v_m, _LocalDocTok(), "llm", [])
    try:
        rep_moved = evaluate_vended_directory_splits(
            moved_dir,
            rubric=EvalRubric(gates={"docs_recall": 90.0}),
            splits=("val",),
            device="cpu",
        )
    finally:
        eh_mod._load_model_dir_for_eval = orig_loader
    assert rep_moved["val"]["passed"] is True
    assert rep_moved["val"]["metrics"]["docs_recall"] == 100.0

    # 7. Gemma-3 6-layer hybrid RoPE epoch snapping (`26 + 6k`) & phase-matched interstitial Q/K + post-norm mapping
    from mvm.autoconfig_planner import build_anchor_hf_config, solve_family_topology
    from mvm.outpaint import _select_phase_matched_anchor_depth
    from mvm.tangent_manifold import interpolate_expanded_depth_coordinate, partition_expanded_depth_layers

    anc_g = build_anchor_hf_config("gemma")
    for p_budget in (2_000_000_000, 3_000_000_000, 4_000_000_000):
        cfg_g_scaled = solve_family_topology("gemma", target_params=p_budget)
        assert cfg_g_scaled.num_hidden_layers >= 26
        assert (cfg_g_scaled.num_hidden_layers - 26) % 6 == 0
        assert cfg_g_scaled.num_attention_heads * cfg_g_scaled.head_dim <= cfg_g_scaled.hidden_size
    cfg_g_1792 = solve_family_topology("gemma", target_layers=38, target_hidden_size=1792)
    assert cfg_g_1792.num_attention_heads == 4 and cfg_g_1792.num_key_value_heads == 1
    for l_exp in (32, 38, 44):
        cfg_exp = solve_family_topology("gemma", target_layers=l_exp)
        anc_map_g, inter_g = partition_expanded_depth_layers(26, l_exp, family="gemma")
        anchored_set = set(anc_map_g.keys())
        for lt_i in inter_g:
            alpha_g = interpolate_expanded_depth_coordinate(
                lt_i, 26, l_exp, family="gemma3_text", anchor_slot_to_src=anc_map_g
            )
            lg_i = int(round(alpha_g))
            assert cfg_exp.layer_types[lt_i] == anc_g.layer_types[lg_i], (
                f"RoPE type mismatch at L={l_exp} slot {lt_i} ({cfg_exp.layer_types[lt_i]}) -> src {lg_i} ({anc_g.layer_types[lg_i]})"
            )
            matched_anc = _select_phase_matched_anchor_depth(lt_i, anchored_set, "gemma3_text")
            assert cfg_exp.layer_types[lt_i] == cfg_exp.layer_types[matched_anc]








