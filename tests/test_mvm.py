from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from mvm.blueprints import BLUEPRINT_CLASSES, build_blueprint_model, route_prompt
from mvm.cli import build_parser, resolve_prompt
from mvm.flow_generator import FlowGeneratorConfig, LapeFlowTransformer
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
        "tabular_mlp_ln": (2, 24),
        "rl_policy_mlp": (2, 8),
    }
    for bp_name, in_shape in shapes.items():
        m = build_blueprint_model(bp_name, num_outputs=5).eval()
        x = torch.randn(in_shape)
        out = m(x)
        assert out.shape == (2, 5), f"{bp_name} expected (2, 5), got {out.shape}"
        assert torch.isfinite(out).all()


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
