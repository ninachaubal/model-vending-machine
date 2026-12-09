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

    ckpt_path = tmp_path / "gen.pt"
    gen.save_checkpoint(ckpt_path, metadata={"test": True})
    loaded, meta = LapeFlowTransformer.load_checkpoint(ckpt_path)
    assert meta["test"] is True

    sampled = loaded.sample(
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

    model, cfg = load_vended_model(out_dir)
    assert cfg["slot"] == "audio"
    assert cfg["num_outputs"] == 2
    ver = json.loads((out_dir / "verification.json").read_text(encoding="utf-8"))
    assert ver["passed_structural"] is True
    assert ver["on_theta_manifold"] is True
    assert ver["reference_zoo"]["nearest_group"] == "audio"

    dummy = torch.randn(4, 32, 64)
    logits = model(dummy)
    assert logits.shape == (4, 2)
    assert torch.isfinite(logits).all()
