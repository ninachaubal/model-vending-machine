from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from mvm.blueprints import BLUEPRINT_CLASSES, build_blueprint_model, route_prompt
from mvm.cli import build_parser, resolve_prompt
from mvm.flow_generator import (
    FlowGeneratorConfig,
    LapeFlowTransformer,
    build_token_semantic_conditioning,
    resolve_blueprint_token_prior,
)
from mvm.prompt_encoder import PromptEncoder
from mvm.verifier import compute_r2


def test_no_batchnorm_in_any_blueprint() -> None:
    """Theta §5.2 invariant: vended blueprints must not use BatchNorm running statistics."""
    bn_types = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)
    for bp_name in BLUEPRINT_CLASSES:
        model = build_blueprint_model(bp_name, num_outputs=4)
        for mod_name, mod in model.named_modules():
            assert not isinstance(mod, bn_types), f"{bp_name}.{mod_name} uses BatchNorm"
        # Also confirm no non-parameter buffers exist that could go stale
        assert len(list(model.buffers())) == 0, f"{bp_name} should have zero stateful buffers"


def test_all_blueprints_forward_shapes() -> None:
    shapes = {
        "vision_cnn_ln": (2, 3, 32, 32),
        "vision_convnext_pico": (2, 3, 32, 32),
        "vision_vit_6l": (2, 3, 64, 64),
        "vision_mini_vit": (2, 3, 32, 32),
        "audio_conv1d_ln": (2, 32, 64),
        "text_conv1d_ln": (2, 256, 48),
        "timeseries_conv1d_ln": (2, 4, 64),
        "tabular_mlp_ln": (2, 24),
        "rl_policy_mlp": (2, 8),
    }
    for bp_name, in_shape in shapes.items():
        m = build_blueprint_model(bp_name, num_outputs=5).eval()
        x = torch.randn(in_shape)
        out = m(x)
        assert out.shape == (2, 5), f"{bp_name} expected (2, 5), got {out.shape}"
        assert torch.isfinite(out).all()
        if bp_name == "text_conv1d_ln":
            txt_out = m.forward_texts(["Breaking sports championship victory!", "New quantum chip breakthrough"])
            assert txt_out.shape == (2, 5)
            assert torch.isfinite(txt_out).all()


def test_prompt_routing_modalities_and_labels() -> None:
    s1 = route_prompt("Binary 32x32 vision classifier: distinguish airplanes from wild cats")
    assert s1.slot == "vision"
    assert s1.num_outputs == 2
    assert s1.labels == ["airplanes", "wild cats"]

    s2 = route_prompt("Audio command classifier: yes, no, stop, go (16kHz)")
    assert s2.slot == "audio"
    assert s2.blueprint if hasattr(s2, "blueprint") else s2.name == "audio_conv1d_ln"
    assert s2.num_outputs == 4
    assert s2.labels == ["yes", "no", "stop", "go"]

    s3 = route_prompt("RL policy for LunarLander continuous control")
    assert s3.slot == "rl"
    assert s3.name == "rl_policy_mlp"
    assert s3.num_outputs == 4

    s4 = route_prompt("Tabular fraud detector over 24 structured numeric features")
    assert s4.slot == "tabular"
    assert s4.name == "tabular_mlp_ln"

    s5 = route_prompt("Binary ViT vision transformer: distinguish rockets from tigers")
    assert s5.slot == "vision"
    assert s5.name == "vision_mini_vit"
    assert s5.labels == ["rockets", "tigers"]

    s6 = route_prompt("4-class text NLP emotion detector: joy, anger, sadness, fear")
    assert s6.slot == "text"
    assert s6.name == "text_conv1d_ln"
    assert s6.num_outputs == 4
    assert s6.labels == ["joy", "anger", "sadness", "fear"]

    s7 = route_prompt("Binary time-series telemetry classifier: thermal drift vs spike fault")
    assert s7.slot == "timeseries"
    assert s7.name == "timeseries_conv1d_ln"
    assert s7.num_outputs == 2

    s8 = route_prompt("CartPole RL balancing policy shifted right")
    assert s8.slot == "rl"
    assert s8.num_outputs == 2

    s9 = route_prompt("5-class 32x32 vision classifier: rocket, tiger, sunflower, whale, skyscraper")
    assert s9.slot == "vision"
    assert s9.num_outputs == 5
    assert len(s9.labels) == 5

    s10 = route_prompt("Cross-modal 64-d MiniCLIP embedding model for vehicles and wildlife")
    assert s10.slot == "embed"
    assert s10.name == "embed_miniclip"
    assert s10.num_outputs == 64

    s11 = route_prompt("32x32 RGB image diffusion generator for red sneakers")
    assert s11.slot == "diffusion"
    assert s11.name == "diffusion_unet_32"

    s12 = route_prompt("Tiny Char-GPT language model generating JSON user records")
    assert s12.slot == "tiny_lm"
    assert s12.name == "tiny_chargpt_2l"

    s13 = route_prompt("Qwen3-1.7B PEFT LoRA adapter cartridge for strict JSON output")
    assert s13.slot == "lora"
    assert s13.name == "lora_qwen3_1p7b"

    s14 = route_prompt("Qwen3-8B LoRA cartridge for concise SQL queries")
    assert s14.slot == "lora"
    assert s14.name == "lora_qwen3_8b"

    s15 = route_prompt("Multimodal 32x32 vision and 16kHz audio classifier: distinguish cat from dog")
    assert s15.slot == "fusion"
    assert s15.name == "multimodal_fusion"
    assert s15.num_outputs == 2
    assert s15.labels == ["cat", "dog"]
    assert s15.arch_kwargs["tower_blueprints"] == {
        "vision": "vision_convnext_pico",
        "audio": "audio_conv1d_ln",
    }

    s16 = route_prompt(
        "Trimodal ViT vision, 16kHz audio, and text NLP classifier: airplane, cat, dog"
    )
    assert s16.slot == "fusion"
    assert s16.name == "multimodal_fusion"
    assert s16.num_outputs == 3
    assert s16.arch_kwargs["tower_blueprints"] == {
        "vision": "vision_mini_vit",
        "audio": "audio_conv1d_ln",
        "text": "text_conv1d_ln",
    }

    # Multi-Million Mini-tier routing (via prompt cues and explicit size='mini')
    s17 = route_prompt("64x64 RGB image diffusion generator for crimson red sneaker")
    assert s17.slot == "diffusion" and s17.name == "diffusion_unet_64"

    s18 = route_prompt("Binary vision classifier: distinguish airplanes from cats", size="mini")
    assert s18.slot == "vision" and s18.name == "vision_vit_6l"

    s19 = route_prompt("4-layer Char-GPT language model generating JSON flight records")
    assert s19.slot == "tiny_lm" and s19.name == "chargpt_4l"

    s20 = route_prompt("Full-module Qwen3-1.7B PEFT LoRA adapter cartridge for strict JSON")
    assert s20.slot == "lora" and s20.name == "lora_qwen3_1p7b_full"

    s21 = route_prompt("Qwen3-8B LoRA cartridge for concise SQL queries", size="mini")
    assert s21.slot == "lora" and s21.name == "lora_qwen3_8b_full"

    s22 = route_prompt("Multimodal vision and 16kHz audio classifier: cat vs dog", size="mini")
    assert s22.slot == "fusion"
    assert s22.arch_kwargs["tower_blueprints"]["vision"] == "vision_vit_6l"

    # 26.4B-35B open-weights LLM LoRA routing (Gemma-4-31B, Inkling-2-Mini, Qwen4-35B-A3B)
    s23 = route_prompt("Gemma-4-31B PEFT LoRA adapter cartridge emitting strict JSON cards")
    assert s23.slot == "lora" and s23.name == "lora_gemma4_31b"

    s24 = route_prompt("Gemma-4-31B q,k,v,o all-attn LoRA adapter cartridge")
    assert s24.slot == "lora" and s24.name == "lora_gemma4_31b_attn"

    s25 = route_prompt("Inkling-2-Mini PEFT LoRA adapter cartridge for XML packet responses")
    assert s25.slot == "lora" and s25.name == "lora_inkling2_mini"

    s26 = route_prompt("Inkling-2-Mini PEFT LoRA cartridge for concise JSON", size="micro")
    assert s26.slot == "lora" and s26.name == "lora_inkling2_mini_qv"

    s27 = route_prompt("Qwen4-35B-A3B PEFT LoRA adapter cartridge emitting strict JSON cards")
    assert s27.slot == "lora" and s27.name == "lora_qwen4_35b_a3b"

    s28 = route_prompt("Qwen4-35B attn-only LoRA adapter cartridge")
    assert s28.slot == "lora" and s28.name == "lora_qwen4_35b_a3b_attn"

    # 11.01M conversational text LLM routing
    s29 = route_prompt("11M conversational text LLM discussing neural networks and weight-space manifolds")
    assert s29.slot == "tiny_lm" and s29.name == "chat_lm_11m" and s29.num_outputs == 2048

    s30 = route_prompt("Conversational chat LLM assistant for ocean ecology in warm island style")
    assert s30.slot == "tiny_lm" and s30.name == "chat_lm_11m"


def test_cli_prompt_and_prompt_file(tmp_path: Path) -> None:
    parser = build_parser()
    args_str = parser.parse_args(["--prompt", "  vision model: cats vs dogs  ", "--out", str(tmp_path / "m1")])
    assert resolve_prompt(args_str) == "vision model: cats vs dogs"

    pfile = tmp_path / "spec.md"
    pfile.write_text("Audio keyword detector: stop, go\n", encoding="utf-8")
    args_file = parser.parse_args(["--prompt-file", str(pfile), "--out", str(tmp_path / "m2")])
    assert resolve_prompt(args_file) == "Audio keyword detector: stop, go"


def test_lape_flow_transformer_mixed_length_train_and_sample(tmp_path: Path) -> None:
    pcond = PromptEncoder(use_hash_fallback=True).encode_with_tokens(
        ["vision cats vs dogs", "audio yes vs no", "rl lander policy"],
        max_tokens=16,
    )
    cfg = FlowGeneratorConfig(
        latent_dim=128,
        lape_dim=512,
        prompt_dim=384,
        max_prompt_tokens=16,
        d_model=128,
        num_layers=2,
        num_heads=4,
    )
    gen = LapeFlowTransformer(cfg)
    gen.set_latent_stats(torch.zeros(128), torch.full((128,), 0.9))

    b, l = 3, 24
    z_target = torch.randn(b, l, 128) * 0.9
    pos = torch.zeros(b, l, 3, dtype=torch.int32)
    pos[:, :, 1] = torch.arange(l)
    pos[:, 12:, 0] = 1
    lape = torch.nn.functional.normalize(torch.randn(b, l, 512), dim=-1)
    valid_mask = torch.ones(b, l, dtype=torch.bool)
    valid_mask[1, 16:] = False
    valid_mask[2, 10:] = False

    gen.train()
    loss = gen.compute_flow_loss(
        z_target,
        pos,
        lape,
        pcond.pooled,
        valid_mask,
        prompt_tokens=pcond.tokens,
        prompt_mask=pcond.mask,
    )
    assert torch.isfinite(loss) and loss.item() > 0.0
    loss.backward()

    gen.prior_bank = {
        "vision_convnext_pico": {
            "global_mean": torch.zeros(128),
            "global_std": torch.full((128,), 0.8),
            "layers": {
                "stages.0.dwconv.weight": {
                    "mean": torch.zeros(4, 128),
                    "std": torch.ones(4, 128),
                    "per_row_tiled": False,
                },
                "classifier.weight": {
                    "mean": torch.full((1, 128), 0.1),
                    "std": torch.full((1, 128), 0.8),
                    "per_row_tiled": True,
                },
            },
            "subspace": {
                "bp_id": 0,
                "r_eff": 4,
                "mean_body": torch.zeros(10, 128),
                "basis_vh": torch.randn(4, 1280, dtype=torch.bfloat16),
                "scales": torch.ones(4),
                "mode_weights": torch.full((4,), 0.25),
            },
        }
    }

    ckpt_path = tmp_path / "gen.pt"
    gen.save_checkpoint(ckpt_path, metadata={"test": True})
    loaded, meta = LapeFlowTransformer.load_checkpoint(ckpt_path)
    assert meta["test"] is True

    ckpt_dir = tmp_path / "mvm-sharded"
    gen.save_checkpoint(ckpt_dir, metadata={"test": True, "name": "sharded"}, max_shard_bytes=512 * 1024)
    assert (ckpt_dir / "config.json").is_file()
    assert any(ckpt_dir.glob("flow-*.safetensors"))
    assert any(ckpt_dir.glob("prior_bank-*.safetensors"))
    loaded_dir, meta_dir = LapeFlowTransformer.load_checkpoint(ckpt_dir)
    assert meta_dir["name"] == "sharded"
    assert "vision_convnext_pico" in loaded_dir.prior_bank
    assert loaded_dir.prior_bank["vision_convnext_pico"]["subspace"]["r_eff"] == 4
    assert loaded_dir.prior_bank["vision_convnext_pico"]["layers"]["classifier.weight"]["per_row_tiled"] is True

    sampled = loaded_dir.sample(
        pos=pos[0, :14],
        lape=lape[0, :14],
        prompt_emb=pcond.pooled[0],
        prompt_tokens=pcond.tokens[0],
        prompt_mask=pcond.mask[0],
        steps=4,
        cfg_scale=1.5,
        seed=123,
    )
    assert sampled.shape == (14, 128)
    assert torch.isfinite(sampled).all()


def test_compute_r2() -> None:
    x = torch.linspace(-2.0, 2.0, 100)
    assert compute_r2(x, x) == pytest.approx(1.0, abs=1e-6)
    assert compute_r2(x, torch.full_like(x, x.mean())) == pytest.approx(0.0, abs=1e-6)


def test_per_row_semantic_and_arbitrary_k_prior() -> None:
    from theta.tokenizer import ThetaTokenizer

    tok = ThetaTokenizer()
    m_k5 = build_blueprint_model("rl_policy_mlp", num_outputs=5).eval()
    sd_k5 = m_k5.state_dict()
    _, _, pos_k5 = tok.tokenize(sd_k5)

    pooled = torch.full((384,), 0.5)
    lbl_vecs = torch.eye(5, 384)
    tsem = build_token_semantic_conditioning(pos_k5, sd_k5, pooled, lbl_vecs)
    assert tsem.shape == (pos_k5.shape[0], 384)
    # Find classifier.weight layer index (index 4 in PolicyMLP: fc1.w, fc1.b, norm1.w, norm1.b, fc2.w, fc2.b, norm2.w, norm2.b, classifier.w, classifier.b -> index 8)
    f_keys = [k for k, v in sd_k5.items() if v.is_floating_point()]
    cw_idx = f_keys.index("classifier.weight")
    cw_rows = tsem[pos_k5[:, 0] == cw_idx]
    assert cw_rows.shape == (5, 384)
    assert torch.allclose(cw_rows, lbl_vecs)

    # Prior bank built from K=2 tiles mean seamlessly to K=5 with isometric blueprint std
    prior_bank = {
        "rl_policy_mlp": {
            "global_mean": torch.zeros(128),
            "global_std": torch.full((128,), 0.55),
            "layers": {
                "classifier.weight": {
                    "mean": torch.full((1, 128), 0.42),
                    "std": torch.full((1, 128), 0.33),
                    "per_row_tiled": True,
                }
            },
        }
    }
    tm, ts = resolve_blueprint_token_prior(
        prior_bank, "rl_policy_mlp", pos_k5, sd_k5, torch.zeros(128), torch.ones(128)
    )
    assert torch.allclose(tm[pos_k5[:, 0] == cw_idx], torch.full((5, 128), 0.42))
    assert torch.allclose(ts[pos_k5[:, 0] == cw_idx], torch.full((5, 128), 0.55))


def test_nonclassifier_modules_and_lora_svd() -> None:
    from mvm.lora_utils import QwenLoRACartridge, canonicalize_lora_svd

    # 1. MiniCLIP dual encoder
    clip = build_blueprint_model("embed_miniclip", num_outputs=64).eval()
    iz = clip.encode_image(torch.randn(3, 3, 32, 32))
    tz = clip.encode_text(["red sports car", "ocean sailboat", "pine forest"])
    assert iz.shape == (3, 64) and tz.shape == (3, 64)
    assert torch.allclose(iz.norm(dim=-1), torch.ones(3), atol=1e-4)
    assert torch.allclose(tz.norm(dim=-1), torch.ones(3), atol=1e-4)

    # 2. ImageFlowUNet32 sampler
    unet = build_blueprint_model("diffusion_unet_32", num_outputs=3).eval()
    imgs = unet.sample(num_samples=4, steps=2, seed=7)
    assert imgs.shape == (4, 3, 32, 32)
    assert float(imgs.min()) >= 0.0 and float(imgs.max()) <= 1.0

    # 3. TinyCharGPT generator
    gpt = build_blueprint_model("tiny_chargpt_2l", num_outputs=96).eval()
    txt = gpt.generate_text(prefix="{", max_new_tokens=12, seed=5)
    assert isinstance(txt, str) and len(txt) >= 12

    # 4. SVD LoRA canonicalization preserves exact delta_W = B @ A and equilibrates norms
    cart = QwenLoRACartridge("Qwen/Qwen3-0.6B")
    sd = cart.state_dict()
    ka = "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"
    kb = "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight"
    sd[ka] = torch.randn_like(sd[ka]) * 0.5
    sd[kb] = torch.randn_like(sd[kb]) * 0.01
    orig_delta = sd[kb].float() @ sd[ka].float()

    canon = canonicalize_lora_svd(sd)
    new_delta = canon[kb].float() @ canon[ka].float()
    assert torch.allclose(orig_delta, new_delta, atol=1e-4)
    assert canon[ka].float().norm() == pytest.approx(canon[kb].float().norm(), rel=1e-3)


def test_theta_atlas_static_viz_png(tmp_path: Path) -> None:
    from PIL import Image
    from mvm.atlas_viz import DEFAULT_ATLAS_2D_PATH, render_theta_atlas_png

    if not DEFAULT_ATLAS_2D_PATH.is_file():
        pytest.skip("Precomputed 50k 2D atlas not present")

    out_png = tmp_path / "theta_atlas.png"
    res = render_theta_atlas_png(
        pooled_128=torch.randn(128),
        out_path=out_png,
        blueprint="vision_mini_vit",
        slot="vision",
        prompt="Binary ViT vision transformer: distinguish rockets from tigers",
        n_params=108000,
        n_theta_tokens=1456,
        verification={"on_theta_manifold": True, "roundtrip_global_r2": 0.961},
    )
    assert res == out_png and out_png.is_file()
    with Image.open(out_png) as im:
        assert im.size == (1200, 1340)


def test_checkpoint_resolver_and_bundled_atlas_assets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import mvm.engine as eng
    from mvm.atlas_viz import DEFAULT_ATLAS_2D_PATH, DEFAULT_ATLAS_BASE_PNG, load_atlas_2d_file
    from mvm.engine import DEFAULT_HF_CHECKPOINT_REPO, resolve_checkpoint_path

    assert DEFAULT_ATLAS_2D_PATH.is_file()
    assert DEFAULT_ATLAS_BASE_PNG.is_file()
    assert DEFAULT_HF_CHECKPOINT_REPO == "ninachaubal/mvm-theta3b"

    atlas_data = load_atlas_2d_file(DEFAULT_ATLAS_2D_PATH)
    assert atlas_data["coords_01"].shape == (50000, 2)
    assert len(atlas_data["families"]) == 8

    assert resolve_checkpoint_path("none") is None
    fake_ckpt = tmp_path / "custom.pt"
    fake_ckpt.write_bytes(b"ok")
    assert resolve_checkpoint_path(fake_ckpt) == fake_ckpt

    fake_dir = tmp_path / "custom-dir"
    fake_dir.mkdir()
    (fake_dir / "config.json").write_text("{}", encoding="utf-8")
    assert resolve_checkpoint_path(fake_dir) == fake_dir

    monkeypatch.setenv("MVM_CHECKPOINT", str(fake_dir))
    assert resolve_checkpoint_path(None) == fake_dir

    # When no local checkpoint exists and auto_download_hf is disabled, returns None cleanly
    monkeypatch.delenv("MVM_CHECKPOINT", raising=False)
    monkeypatch.setattr(eng, "DEFAULT_GENERATOR_PATH", tmp_path / "no-local-dir")
    monkeypatch.setattr(eng, "VERSIONED_GENERATOR_PATH", tmp_path / "no-ver-dir")
    monkeypatch.setattr(eng, "PREV_GENERATOR_PATH", tmp_path / "no-prev-dir")
    monkeypatch.setattr(eng, "LEGACY_GENERATOR_PATH", tmp_path / "no-legacy.pt")
    assert resolve_checkpoint_path(None, auto_download_hf=False) is None

    with pytest.raises(FileNotFoundError):
        resolve_checkpoint_path("./nonexistent_local_ckpt")


def test_checkpoint_version_mismatch_handling(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from mvm.engine import parse_semver_tuple
    from mvm.flow_generator import FlowGeneratorConfig, LapeFlowTransformer

    assert parse_semver_tuple("0.4.0") == (0, 4, 0)
    assert parse_semver_tuple("v0.5.1") > parse_semver_tuple("0.4.0")

    # 1. Newer checkpoint with extra future FlowGeneratorConfig fields loads cleanly with a helpful note
    ckpt_dir = tmp_path / "future_v05"
    m = LapeFlowTransformer(FlowGeneratorConfig(d_model=64, num_layers=1, num_heads=2, subspace_layers=1))
    m.save_checkpoint(ckpt_dir, metadata={"version": "0.5.0"})
    cfg_json = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
    cfg_json["config"]["future_tool_cond_dim"] = 128
    (ckpt_dir / "config.json").write_text(json.dumps(cfg_json), encoding="utf-8")

    loaded, meta = LapeFlowTransformer.load_checkpoint(ckpt_dir)
    assert meta["version"] == "0.5.0"
    assert loaded.config.d_model == 64
    err_out = capsys.readouterr().err
    assert "future_tool_cond_dim" in err_out

    # 2. Incompatible future major checkpoint format raises an actionable upgrade message
    cfg_json["format"] = "mvm-incompatible-v99"
    (ckpt_dir / "config.json").write_text(json.dumps(cfg_json), encoding="utf-8")
    with pytest.raises(RuntimeError, match="git pull"):
        LapeFlowTransformer.load_checkpoint(ckpt_dir)

    # 3. Newer checkpoint metadata naming an unknown future blueprint falls back cleanly
    spec = route_prompt(
        "11m conversational text llm assistant",
        preferred_slot_blueprints={"chat_lm": "future_chat_lm_25m"},
    )
    assert spec.name == "chat_lm_11m"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires ROCm/CUDA GPU for fast Theta-3B test")
def test_end_to_end_cli_vend_and_load(tmp_path: Path) -> None:
    from mvm.cli import main
    from mvm.engine import load_vended_model

    out_dir = tmp_path / "vended_audio"
    rc = main(
        [
            "--prompt",
            "Binary 16kHz audio classifier: distinguish go from alarm",
            "--out",
            str(out_dir),
            "--steps",
            "16",
        ]
    )
    assert rc == 0
    assert (out_dir / "model.safetensors").is_file()
    assert (out_dir / "config.json").is_file()
    assert (out_dir / "verification.json").is_file()
    assert (out_dir / "theta_atlas.png").is_file()

    model, cfg = load_vended_model(out_dir)
    assert cfg["slot"] == "audio"
    assert cfg["num_outputs"] == 2
    ver = json.loads((out_dir / "verification.json").read_text(encoding="utf-8"))
    assert ver["passed_structural"] is True
    assert ver["on_theta_manifold"] is True
    assert ver["reference_zoo"]["nearest_group"].startswith("audio")

    dummy = torch.randn(4, 32, 64)
    logits = model(dummy)
    assert logits.shape == (4, 2)
    assert torch.isfinite(logits).all()


def test_multimodal_fusion_cartridge_forward_modes() -> None:
    cart = build_blueprint_model(
        "multimodal_fusion",
        num_outputs=3,
        tower_blueprints={
            "vision": "vision_convnext_pico",
            "audio": "audio_conv1d_ln",
            "text": "text_conv1d_ln",
        },
    ).eval()
    imgs = torch.randn(2, 3, 32, 32)
    specs = torch.randn(2, 32, 64)
    texts = ["a sleek jet airplane in the sky", "a golden retriever barking"]

    # Keyword + raw text strings
    out_kw = cart(vision=imgs, audio=specs, text=texts)
    assert out_kw.shape == (2, 3) and torch.isfinite(out_kw).all()
    assert torch.allclose(out_kw.exp().sum(dim=-1), torch.ones(2), atol=1e-4)

    # Dict calling convention
    out_dict = cart({"vision": imgs, "audio": specs, "text": texts})
    assert torch.allclose(out_kw, out_dict, atol=1e-5)

    # Graceful partial modality fallback (e.g. audio sensor missing)
    out_partial = cart(vision=imgs, text=texts)
    assert out_partial.shape == (2, 3) and torch.isfinite(out_partial).all()


def test_dual_tier_menu_catalog_and_mini_param_counts() -> None:
    from mvm.blueprints import format_menu_table, get_menu_catalog

    cat = get_menu_catalog()
    by_bp = {r["blueprint"]: r for r in cat}
    for mini_bp in (
        "vision_vit_6l",
        "diffusion_unet_64",
        "chargpt_4l",
        "lora_qwen3_1p7b_full",
        "lora_qwen3_8b_full",
        "lora_gemma4_31b",
        "lora_inkling2_mini",
        "lora_qwen4_35b_a3b",
    ):
        assert mini_bp in by_bp
        assert by_bp[mini_bp]["tier"] == "mini"
        assert by_bp[mini_bp]["n_params"] >= 1_000_000
        assert by_bp[mini_bp]["n_theta_tokens"] > 4_000

    menu_txt = format_menu_table()
    assert "MICRO" in menu_txt and "MINI" in menu_txt
    assert "diffusion_unet_64" in menu_txt

    from mvm.cli import main

    assert main(["--list-menu"]) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires ROCm/CUDA GPU for fast Theta-3B test")
def test_end_to_end_mini_tier_stretched_window_vend(tmp_path: Path) -> None:
    from mvm.cli import main
    from mvm.engine import load_vended_model

    out_dir = tmp_path / "vended_mini_lora"
    rc = main(
        [
            "--size",
            "mini",
            "--prompt",
            "Full-module Qwen3-1.7B PEFT LoRA adapter cartridge emitting strict JSON card objects in pirate high-seas ahoy style",
            "--out",
            str(out_dir),
            "--steps",
            "16",
        ]
    )
    assert rc == 0
    assert (out_dir / "model.safetensors").is_file()
    assert (out_dir / "adapter_config.json").is_file()
    assert (out_dir / "adapter_model.safetensors").is_file()
    assert (out_dir / "theta_atlas.png").is_file()

    _, cfg = load_vended_model(out_dir)
    assert cfg["blueprint"] == "lora_qwen3_1p7b_full"
    assert cfg["n_params"] > 2_000_000
    assert cfg["n_theta_tokens"] > 8_000

    ver = json.loads((out_dir / "verification.json").read_text(encoding="utf-8"))
    assert ver["passed_structural"] is True
    assert ver["on_theta_manifold"] is True


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires ROCm/CUDA GPU for fast Theta-3B test")
def test_end_to_end_multimodal_fusion_vend_and_verify(tmp_path: Path) -> None:
    from mvm.cli import main
    from mvm.engine import load_vended_model

    out_dir = tmp_path / "vended_fusion"
    rc = main(
        [
            "--prompt",
            "Multimodal 32x32 vision, 16kHz audio, and text NLP classifier: cat, dog, helicopter",
            "--out",
            str(out_dir),
            "--steps",
            "16",
        ]
    )
    assert rc == 0
    assert (out_dir / "model.safetensors").is_file()
    assert (out_dir / "theta_atlas.png").is_file()

    model, cfg = load_vended_model(out_dir)
    assert cfg["slot"] == "fusion"
    assert cfg["blueprint"] == "multimodal_fusion"
    assert list(cfg["arch_kwargs"]["tower_blueprints"].keys()) == ["vision", "audio", "text"]
    assert cfg["n_theta_tokens"] > 1900  # 3 clean windows combined

    ver = json.loads((out_dir / "verification.json").read_text(encoding="utf-8"))
    assert ver["on_theta_manifold"] is True
    assert ver["n_theta_windows"] == 3
    assert set(ver["fusion_towers"].keys()) == {"vision", "audio", "text"}

    logits = model(
        vision=torch.randn(2, 3, 32, 32),
        audio=torch.randn(2, 32, 64),
        text=["loud rotor blades chopping air", "fluffy tabby purring"],
    )
    assert logits.shape == (2, 3) and torch.isfinite(logits).all()


def test_26b_35b_gemma4_inkling2_qwen4_lora_cartridges() -> None:
    from theta.tokenizer import ThetaTokenizer
    from mvm.lora_utils import canonicalize_lora_svd

    tok = ThetaTokenizer()

    # 1. Gemma-4-31B-it: 60 layers (50 sliding q+v, 10 attention_k_eq_v global q+k)
    gem = build_blueprint_model("lora_gemma4_31b", num_outputs=1)
    gem_sd = gem.state_dict()
    assert sum(v.numel() for v in gem_sd.values()) == 2_887_680
    w_gem, _, _ = tok.tokenize(gem_sd)
    assert w_gem.shape[0] == 11_280

    pfx_g = "base_model.model.model.language_model.layers"
    assert gem_sd[f"{pfx_g}.0.self_attn.q_proj.lora_B.weight"].shape == (8192, 2)
    assert gem_sd[f"{pfx_g}.0.self_attn.v_proj.lora_B.weight"].shape == (4096, 2)
    assert f"{pfx_g}.5.self_attn.v_proj.lora_B.weight" not in gem_sd
    assert gem_sd[f"{pfx_g}.5.self_attn.q_proj.lora_B.weight"].shape == (16384, 2)
    assert gem_sd[f"{pfx_g}.5.self_attn.k_proj.lora_B.weight"].shape == (2048, 2)
    gem_cfg = gem.peft_adapter_config()
    assert gem_cfg["base_model_name_or_path"] == "google/gemma-4-31B-it"
    assert gem_cfg["target_modules"] == ["q_proj", "v_proj", "k_proj"]

    # 2. Inkling-2-Mini: 24 physical layers (48 looped passes) x 5 gated-attention projections
    ink = build_blueprint_model("lora_inkling2_mini", num_outputs=1)
    ink_sd = ink.state_dict()
    assert sum(v.numel() for v in ink_sd.values()) == 1_093_632
    w_ink, _, _ = tok.tokenize(ink_sd)
    assert w_ink.shape[0] == 4_272

    pfx_i = "base_model.model.model.llm.layers"
    assert ink_sd[f"{pfx_i}.6.attn.wq_du.lora_B.weight"].shape == (3072, 2)
    assert ink_sd[f"{pfx_i}.6.attn.gate_attn.lora_B.weight"].shape == (3072, 2)
    assert ink_sd[f"{pfx_i}.6.attn.wo_ud.lora_A.weight"].shape == (2, 3072)
    assert ink_sd[f"{pfx_i}.6.attn.wo_ud.lora_B.weight"].shape == (2304, 2)

    ka = f"{pfx_i}.6.attn.gate_attn.lora_A.weight"
    kb = f"{pfx_i}.6.attn.gate_attn.lora_B.weight"
    ink_sd[ka] = torch.randn_like(ink_sd[ka]) * 0.2
    ink_sd[kb] = torch.randn_like(ink_sd[kb]) * 0.05
    orig_prod = ink_sd[kb].float() @ ink_sd[ka].float()
    canon_ink = canonicalize_lora_svd(ink_sd)
    assert torch.allclose(orig_prod, canon_ink[kb].float() @ canon_ink[ka].float(), atol=1e-4)

    # 3. Qwen4-35B-A3B: 40 hybrid layers (30 Gated-DeltaNet linear_attn + 10 QSA self_attn + 40 shared_expert MLPs)
    q4 = build_blueprint_model("lora_qwen4_35b_a3b", num_outputs=1)
    q4_sd = q4.state_dict()
    assert sum(v.numel() for v in q4_sd.values()) == 2_396_160
    w_q4, _, _ = tok.tokenize(q4_sd)
    assert w_q4.shape[0] == 9_360

    pfx_q4 = "base_model.model.model.language_model.layers"
    assert q4_sd[f"{pfx_q4}.0.linear_attn.in_proj_qkv.lora_B.weight"].shape == (8192, 2)
    assert q4_sd[f"{pfx_q4}.0.mlp.shared_expert.down_proj.lora_B.weight"].shape == (2048, 2)
    assert f"{pfx_q4}.0.self_attn.q_proj.lora_B.weight" not in q4_sd
    assert q4_sd[f"{pfx_q4}.3.self_attn.q_proj.lora_B.weight"].shape == (8192, 2)
    assert q4_sd[f"{pfx_q4}.3.self_attn.k_proj.lora_B.weight"].shape == (512, 2)
    assert q4_sd[f"{pfx_q4}.3.mlp.shared_expert.gate_proj.lora_B.weight"].shape == (512, 2)
    assert f"{pfx_q4}.3.linear_attn.in_proj_qkv.lora_B.weight" not in q4_sd


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires ROCm/CUDA GPU for fast Theta-3B test")
def test_end_to_end_26b_35b_lora_vend(tmp_path: Path) -> None:
    from mvm.cli import main
    from mvm.engine import load_vended_model

    for bp_expected, prompt_txt, min_params, slug in (
        (
            "lora_inkling2_mini",
            "Inkling-2-Mini PEFT LoRA adapter cartridge emitting XML packet tags in warm Hawaiian aloha island style",
            1_000_000,
            "vended_inkling2_lora",
        ),
        (
            "lora_gemma4_31b",
            "Gemma-4-31B PEFT LoRA adapter cartridge emitting strict JSON card objects in pirate high-seas ahoy style",
            2_800_000,
            "vended_gemma4_31b_lora",
        ),
        (
            "lora_qwen4_35b_a3b",
            "Qwen4-35B-A3B PEFT LoRA adapter cartridge emitting YAML key-value blocks in crisp NASA mission control style",
            2_300_000,
            "vended_qwen4_35b_lora",
        ),
    ):
        out_dir = tmp_path / slug
        rc = main(["--prompt", prompt_txt, "--out", str(out_dir), "--steps", "16"])
        assert rc == 0
        assert (out_dir / "model.safetensors").is_file()
        assert (out_dir / "adapter_config.json").is_file()
        assert (out_dir / "adapter_model.safetensors").is_file()
        assert (out_dir / "theta_atlas.png").is_file()

        _, cfg = load_vended_model(out_dir)
        assert cfg["blueprint"] == bp_expected
        assert cfg["n_params"] >= min_params
        ver = json.loads((out_dir / "verification.json").read_text(encoding="utf-8"))
        assert ver["passed_structural"] is True
        assert ver["on_theta_manifold"] is True


def test_chat_lm_11m_blueprint_and_bpe_roundtrip() -> None:
    from theta.tokenizer import ThetaTokenizer
    from mvm.blueprints import MiniLlamaChat11M

    m = build_blueprint_model("chat_lm_11m", num_outputs=2048)
    assert isinstance(m, MiniLlamaChat11M)
    sd = m.state_dict()
    assert sum(v.numel() for v in sd.values()) == 11_014_656
    assert len(list(m.buffers())) == 0

    w_tok, _, _ = ThetaTokenizer().tokenize(sd)
    assert w_tok.shape[0] == 43_026

    sample = "User: Aloha! How does a weight-space vending machine synthesize an 11M LLM?\nAssistant: Zero gradient steps!"
    ids = MiniLlamaChat11M.encode_str(sample)
    assert MiniLlamaChat11M.decode_ids(ids) == sample

    x = torch.tensor([ids[:16]], dtype=torch.long)
    logits = m(x)
    assert logits.shape == (1, 16, 2048) and torch.isfinite(logits).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires ROCm/CUDA GPU for fast Theta-3B test")
def test_end_to_end_11m_chat_lm_vend(tmp_path: Path) -> None:
    from mvm.cli import main
    from mvm.engine import load_vended_model

    out_dir = tmp_path / "vended_chat_lm_11m"
    rc = main(
        [
            "--prompt",
            "11M conversational text LLM discussing neural networks, synthetic weights, and Theta latent manifolds in a thoughtful reflective voice",
            "--out",
            str(out_dir),
            "--steps",
            "16",
        ]
    )
    assert rc == 0
    assert (out_dir / "model.safetensors").is_file()
    assert (out_dir / "theta_atlas.png").is_file()

    model, cfg = load_vended_model(out_dir)
    assert cfg["blueprint"] == "chat_lm_11m"
    assert cfg["n_params"] == 11_014_656
    assert cfg["n_theta_tokens"] == 43_026
    reply = model.chat_reply("Hello! Who are you?", max_new_tokens=32, seed=42)
    assert isinstance(reply, str) and len(reply) > 0

    ver = json.loads((out_dir / "verification.json").read_text(encoding="utf-8"))
    assert ver["passed_structural"] is True
    assert ver["on_theta_manifold"] is True
    assert ver["roundtrip_global_r2"] >= 0.90


def test_autoconfig_planner_param_solver_and_hf_reload(tmp_path: Path) -> None:
    from safetensors.torch import save_file
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer, LlamaForCausalLM
    from mvm.autoconfig_planner import (
        build_anchor_hf_config,
        convert_minillama11m_sd_to_hf_llama,
        estimate_config_params,
        instantiate_hf_model,
        load_hf_auto_dir,
        parse_param_budget,
        plan_autoconfig,
        save_hf_companion_artifacts,
    )
    from mvm.blueprints import MiniLlamaChat11M

    assert parse_param_budget("600K") == 600_000
    assert parse_param_budget("2.5M") == 2_500_000
    assert parse_param_budget(1_250_000) == 1_250_000

    bn_types = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)
    for fam in ("vit", "convnextv2", "bert", "whisper", "llama"):
        cfg = build_anchor_hf_config(fam, num_outputs=4, labels=["a", "b", "c", "d"])
        m = instantiate_hf_model(cfg).eval()
        for mod_name, mod in m.named_modules():
            assert not isinstance(mod, bn_types), f"hf_{fam}.{mod_name} uses BatchNorm"
        param_keys = set(dict(m.named_parameters()).keys())
        persistent_bufs = [k for k in m.state_dict() if k not in param_keys]
        assert persistent_bufs == [], f"hf_{fam} has unexpected persistent buffers: {persistent_bufs}"

    # Anchor topology requires zero morphing; custom --params / --layers triggers Theseus morphing
    p_anchor = plan_autoconfig("4-class text sentiment classifier: joy, anger, sadness, fear", arch="bert")
    assert p_anchor.family == "bert"
    assert p_anchor.needs_morph is False
    assert p_anchor.num_outputs == 4

    p_custom = plan_autoconfig(
        "5-class vision classifier: rocket, tiger, sunflower, whale, skyscraper",
        arch="vit",
        params="600K",
        layers=3,
    )
    assert p_custom.needs_morph is True
    assert p_custom.target_config.num_hidden_layers == 3
    solved_p = estimate_config_params(p_custom.target_config)
    assert 400_000 <= solved_p <= 900_000

    # Bit-identical RoPE permutation from MiniLlamaChat11M -> HF LlamaForCausalLM
    m_minillama = MiniLlamaChat11M(dim=512, depth=4, num_heads=8, intermediate_size=768).eval()
    hf_llama_cfg = build_anchor_hf_config("llama")
    m_hf_llama = LlamaForCausalLM(hf_llama_cfg).eval()
    m_hf_llama.load_state_dict(convert_minillama11m_sd_to_hf_llama(m_minillama.state_dict(), num_heads=8), strict=True)
    tok_ids = torch.randint(0, 2048, (2, 20))
    assert torch.allclose(m_minillama(tok_ids), m_hf_llama(tok_ids).logits, atol=1e-5)

    # Pure Hugging Face save & reload with trust_remote_code=False
    bert_dir = tmp_path / "hf_bert_native"
    bert_dir.mkdir()
    p_anchor.target_config.save_pretrained(bert_dir)
    bert_m = instantiate_hf_model(p_anchor.target_config).eval()
    save_file(bert_m.state_dict(), bert_dir / "model.safetensors")
    save_hf_companion_artifacts(bert_dir, "bert")

    reloaded_cfg = AutoConfig.from_pretrained(bert_dir, trust_remote_code=False)
    reloaded_tok = AutoTokenizer.from_pretrained(bert_dir, trust_remote_code=False)
    reloaded_m = AutoModelForSequenceClassification.from_pretrained(
        bert_dir, config=reloaded_cfg, trust_remote_code=False
    ).eval()
    enc = reloaded_tok(["Aloha! Synthetic weights on Theta manifold."], return_tensors="pt")
    out = reloaded_m(**enc)
    assert out.logits.shape == (1, 4) and torch.isfinite(out.logits).all()
    m2, _ = load_hf_auto_dir(bert_dir)
    assert torch.allclose(out.logits, m2(**enc).logits, atol=1e-5)


def test_theseus_zero_data_cka_morphing_cpu() -> None:
    from mvm.autoconfig_planner import instantiate_hf_model, plan_autoconfig
    from mvm.theseus import linear_cka, theseus_morph

    torch.manual_seed(7)
    x = torch.randn(64, 32)
    q, _ = torch.linalg.qr(torch.randn(32, 32))
    assert float(linear_cka(x, x).item()) == pytest.approx(1.0, abs=1e-5)
    assert float(linear_cka(x, 2.7 * (x @ q)).item()) == pytest.approx(1.0, abs=1e-4)

    plan = plan_autoconfig(
        "Binary vision classifier: rocket vs tiger",
        arch="vit",
        params="350K",
        layers=2,
    )
    guide = instantiate_hf_model(plan.guide_config).eval()
    target = instantiate_hf_model(plan.target_config).eval()
    morphed, rep = theseus_morph(
        guide,
        target,
        family="vit",
        guide_family="vit",
        steps_per_stage=6,
        polish_steps=8,
        num_probes=32,
        device="cpu",
    )
    assert rep.data_free is True
    assert rep.real_task_gradient_steps == 0
    assert rep.param_ratio < 0.35
    assert rep.mean_cka_after >= 0.85
    logits = morphed(pixel_values=torch.randn(2, 3, 32, 32)).logits
    assert logits.shape == (2, 2) and torch.isfinite(logits).all()


def test_sliding_block_flow_net_arbitrary_depth_scaling(tmp_path: Path) -> None:
    from theta.tokenizer import ThetaTokenizer
    from transformers import ViTConfig, ViTForImageClassification
    from mvm.autoconfig_planner import estimate_config_params, plan_autoconfig
    from mvm.flow_generator import (
        FlowGeneratorConfig,
        LapeFlowTransformer,
        partition_sliding_block_masks,
    )

    # Verify tierless continuous planning & direct depth sliding (zero --size flags needed across 50K -> 133M!)
    p_small = plan_autoconfig("50M conversational Llama text LLM", arch="llama", layers=8)
    assert p_small.tier == "small"
    assert p_small.anchor_blueprint == "hf_llama_small"
    assert p_small.sliding_window_blocks is True
    assert p_small.needs_morph is False
    assert estimate_config_params(p_small.target_config) >= 49_000_000

    p_mid_vit = plan_autoconfig("5-class vision classifier: rocket, tiger, sunflower, whale, skyscraper", params="19M")
    assert p_mid_vit.anchor_blueprint == "hf_vit_small"
    assert p_mid_vit.sliding_window_blocks is True
    assert p_mid_vit.needs_morph is False
    assert 17_000_000 <= estimate_config_params(p_mid_vit.target_config) <= 21_000_000

    p_98m = plan_autoconfig("Conversational Llama text LLM", params="98M")
    assert p_98m.anchor_blueprint == "hf_llama_small"
    assert p_98m.needs_morph is False
    assert p_98m.target_config.num_hidden_layers == 16
    assert estimate_config_params(p_98m.target_config) >= 95_000_000

    assert route_prompt("RGB image diffusion generator for royal purple bag", target_params=4_000_000).name == "diffusion_unet_64"
    assert route_prompt("RGB image diffusion generator for royal purple bag", target_params=450_000).name == "diffusion_unet_32"

    tok = ThetaTokenizer()
    m_2l = ViTForImageClassification(
        ViTConfig(image_size=32, patch_size=4, hidden_size=64, num_hidden_layers=2, num_attention_heads=4, intermediate_size=128, num_labels=3)
    ).eval()
    _, _, pos_2l = tok.tokenize(m_2l.state_dict())
    nb_m, blk_ms, hd_m = partition_sliding_block_masks(pos_2l, m_2l.state_dict(), "vit.layers.")
    assert len(blk_ms) == 2 and int(blk_ms[0].sum()) == int(blk_ms[1].sum())
    t_nb = int(nb_m.sum())
    t_blk = int(blk_ms[0].sum())

    cfg = FlowGeneratorConfig(d_model=64, num_layers=1, num_heads=2, subspace_layers=1, sliding_block_rank=8, sliding_block_layers=2)
    gen = LapeFlowTransformer(cfg)
    gen.train()
    loss_sb = gen.compute_sliding_block_flow_loss(
        c_seq_target=torch.randn(2, 3, 8),
        bp_ids=torch.tensor([0, 0]),
        window_valid_mask=torch.ones(2, 3, dtype=torch.bool),
        mode_mask=torch.ones(2, 3, 8, dtype=torch.bool),
        num_blocks_vec=torch.tensor([2, 2]),
        prompt_emb=torch.randn(2, 384),
        prompt_tokens=torch.randn(2, 16, 384),
        prompt_mask=torch.ones(2, 16, dtype=torch.bool),
    )
    assert torch.isfinite(loss_sb) and loss_sb.item() > 0.0
    loss_sb.backward()

    gen.eval()
    gen.prior_bank = {
        "hf_vit_small": {
            "global_mean": torch.zeros(128),
            "global_std": torch.ones(128),
            "layers": {},
            "sliding_blocks": {
                "bp_id": 0,
                "r_nb": 4,
                "r_blk": 4,
                "anchor_num_layers": 2,
                "layer_prefix": "vit.layers.",
                "nb_mean": torch.zeros(t_nb, 128),
                "nb_basis_vh": torch.randn(4, t_nb * 128) * 0.01,
                "nb_scales": torch.ones(4),
                "depth_means": torch.full((2, t_blk, 128), 0.2),
                "blk_basis_vh": torch.randn(4, t_blk * 128) * 0.01,
                "blk_scales": torch.ones(4),
                "mode_weights": torch.ones(8),
            },
        }
    }
    ckpt_d = tmp_path / "sb_ckpt"
    gen.save_checkpoint(ckpt_d, metadata={"version": "0.5.0"})
    loaded, _ = LapeFlowTransformer.load_checkpoint(ckpt_d)

    # Slide from 2 anchor layers out to an unseen 4-layer ViT skeleton directly in latent space!
    m_4l = ViTForImageClassification(
        ViTConfig(image_size=32, patch_size=4, hidden_size=64, num_hidden_layers=4, num_attention_heads=4, intermediate_size=128, num_labels=3)
    ).eval()
    _, _, pos_4l = tok.tokenize(m_4l.state_dict())
    lape_4l = torch.nn.functional.normalize(torch.randn(pos_4l.shape[0], 512), dim=-1)
    z_4l = loaded.sample(
        pos=pos_4l,
        lape=lape_4l,
        prompt_emb=torch.randn(384),
        steps=4,
        blueprint_name="hf_vit_small",
        reference_state_dict=m_4l.state_dict(),
    )
    assert z_4l.shape == (pos_4l.shape[0], 128) and torch.isfinite(z_4l).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires ROCm/CUDA GPU for fast Theta-3B test")
def test_end_to_end_hf_autoconfig_and_theseus_vend(tmp_path: Path) -> None:
    from transformers import (
        AutoConfig,
        AutoModelForImageClassification,
        AutoModelForSequenceClassification,
        AutoTokenizer,
    )
    from mvm.cli import main
    from mvm.engine import load_vended_model

    # 1. Native HF AutoConfig BERT dispense (trust_remote_code=False)
    bert_out = tmp_path / "vended_hf_bert"
    rc1 = main(
        [
            "--hf-auto",
            "--arch",
            "bert",
            "--prompt",
            "Binary Hugging Face BERT text NLP classifier: distinguish sports from science and technology",
            "--out",
            str(bert_out),
            "--steps",
            "16",
        ]
    )
    assert rc1 == 0
    assert (bert_out / "config.json").is_file()
    assert (bert_out / "model.safetensors").is_file()
    assert (bert_out / "tokenizer.json").is_file()
    assert (bert_out / "mvm_metadata.json").is_file()
    assert (bert_out / "theta_atlas.png").is_file()

    b_cfg = AutoConfig.from_pretrained(bert_out, trust_remote_code=False)
    b_tok = AutoTokenizer.from_pretrained(bert_out, trust_remote_code=False)
    b_mod = AutoModelForSequenceClassification.from_pretrained(
        bert_out, config=b_cfg, trust_remote_code=False
    ).eval()
    enc = b_tok(["Championship finals overtime victory", "Quantum semiconductor transistor fabrication"], padding=True, return_tensors="pt")
    b_logits = b_mod(**enc).logits
    assert b_logits.shape == (2, 2) and torch.isfinite(b_logits).all()
    ver1 = json.loads((bert_out / "verification.json").read_text(encoding="utf-8"))
    assert ver1["on_theta_manifold"] is True

    # 2. Custom --params / --layers unseen topology via Zero-Data Network-of-Theseus CKA morphing
    vit_out = tmp_path / "vended_theseus_vit_3l"
    rc2 = main(
        [
            "--hf-auto",
            "--arch",
            "vit",
            "--params",
            "600K",
            "--layers",
            "3",
            "--morph-steps",
            "16",
            "--prompt",
            "5-class Hugging Face ViT vision classifier: rocket, tiger, sunflower, whale, skyscraper",
            "--out",
            str(vit_out),
            "--steps",
            "16",
        ]
    )
    assert rc2 == 0
    v_cfg = AutoConfig.from_pretrained(vit_out, trust_remote_code=False)
    assert v_cfg.model_type == "vit" and v_cfg.num_hidden_layers == 3 and v_cfg.num_labels == 5
    v_mod = AutoModelForImageClassification.from_pretrained(
        vit_out, config=v_cfg, trust_remote_code=False
    ).eval()
    v_logits = v_mod(pixel_values=torch.randn(2, 3, 32, 32)).logits
    assert v_logits.shape == (2, 5) and torch.isfinite(v_logits).all()

    m_via_mvm, meta2 = load_vended_model(vit_out)
    assert meta2["hf_native"] is True and meta2["trust_remote_code"] is False
    ver2 = json.loads((vit_out / "verification.json").read_text(encoding="utf-8"))
    assert ver2["on_theta_manifold"] is True
    assert ver2["theseus_morph"]["mean_cka_after"] >= 0.85

    # 3. Tierless continuous 32M dispense (zero --size and zero --hf-auto flags!) -> auto-routes to 10L ViT (~31.59M, 123,789 tok)
    small_out = tmp_path / "vended_tierless_vit_32m"
    rc3 = main(
        [
            "--params",
            "32M",
            "--prompt",
            "Binary vision classifier: distinguish rocket from tiger",
            "--out",
            str(small_out),
            "--steps",
            "12",
        ]
    )
    assert rc3 == 0
    s_cfg = AutoConfig.from_pretrained(small_out, trust_remote_code=False)
    assert s_cfg.model_type == "vit" and s_cfg.num_hidden_layers == 10 and s_cfg.hidden_size == 512
    s_mod = AutoModelForImageClassification.from_pretrained(
        small_out, config=s_cfg, trust_remote_code=False
    ).eval()
    s_logits = s_mod(pixel_values=torch.randn(1, 3, 32, 32)).logits
    assert s_logits.shape == (1, 2) and torch.isfinite(s_logits).all()
    ver3 = json.loads((small_out / "verification.json").read_text(encoding="utf-8"))
    assert ver3["on_theta_manifold"] is True
    assert ver3["n_params"] > 30_000_000
    assert ver3["n_theta_tokens"] > 120_000
