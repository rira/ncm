import os
import sys

from omegaconf import OmegaConf
import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import generate
from models.next_concept import NextConceptTransformer
from models.quant import MultiscaleResidualVectorQuantizer
from models.vqvae import VQVAE
from utils.fast_generation import enable_resize_matmuls


def _build_tiny_transformer(*, query_level0: bool, use_level_encoding: bool, use_rope: bool) -> NextConceptTransformer:
    levels = [2, 4, 8]
    vocab_size = 16
    embed_dim = 8
    vqvae = VQVAE(
        in_vocab_size=32,
        context_length=8,
        embed_dim=embed_dim,
        vqvae_vocab_size=[vocab_size] * len(levels),
        n_layers=1,
        compression_factor=1,
        dropout=0.0,
        vector_quantizer_config=OmegaConf.create(
            {
                "clss": "multiscale_residual_vector_quantizer",
                "levels": {"use_manual_levels": True, "manual_levels": levels},
            }
        ),
    ).eval()
    target_heads = len(levels) if query_level0 else len(levels) - 1
    config = OmegaConf.create(
        {
            "n_embd": embed_dim,
            "n_layer": 1,
            "n_head": 2,
            "dropout": 0.0,
            "bias": False,
            "vocab_size": [vocab_size] * target_heads,
            "attn_pattern": "block_diagonal",
            "prefix_len": 4,
            "query_level0": query_level0,
            "predict_level0": not query_level0,
            "use_level_encoding": use_level_encoding,
            "use_rope": use_rope,
            "use_qk_norm": False,
            "raw_token_prefix": True,
        }
    )
    return NextConceptTransformer(vqvae_local=vqvae, config=config).eval()


def _build_tiny_vq() -> MultiscaleResidualVectorQuantizer:
    levels_cfg = OmegaConf.create({"use_manual_levels": True, "manual_levels": [2, 4, 8]})
    return MultiscaleResidualVectorQuantizer(
        vqvae_vocab_size=[16, 16, 16],
        embed_dim=8,
        levels=levels_cfg,
        quant_resi={"enabled": False},
    ).eval()


def _write_temp_generation_configs(tmp_path, *, soft_decisions=True, soft_temperature=0.8):
    checkpoint_dir = tmp_path / "ckpt"
    checkpoint_dir.mkdir()
    (checkpoint_dir / "vqvae.pt").write_bytes(b"")
    (checkpoint_dir / "generator.pt").write_bytes(b"")

    model_cfg_path = tmp_path / "model.yaml"
    model_cfg_path.write_text(
        OmegaConf.to_yaml(
            {
                "task": "dummy",
                "checkpoints": {"tokenizer": "vqvae.pt", "generator": "generator.pt"},
                "generation": {
                    "temperature": 1.0,
                    "top_k": 1,
                    "top_p": 0.0,
                    "cfg_scale": 0.0,
                    "soft_decisions": soft_decisions,
                    "soft_temperature": soft_temperature,
                },
            }
        )
    )
    gen_cfg_path = tmp_path / "gen.yaml"
    gen_cfg_path.write_text(
        OmegaConf.to_yaml(
            {
                "model_config": model_cfg_path.name,
                "checkpoint_dir": str(checkpoint_dir),
                "samples": 1,
                "batch_size": 1,
                "seed": 1,
            }
        )
    )
    return gen_cfg_path


@pytest.mark.parametrize("use_rope", [False, True])
def test_generate_query_level0_without_level_encoding_produces_all_levels(use_rope):
    torch.manual_seed(0)
    model = _build_tiny_transformer(query_level0=True, use_level_encoding=False, use_rope=use_rope)
    prefix = torch.randint(0, 32, (2, 4))

    out = model.generate(None, prefix, temperature=0.0, use_kv_cache=True)

    assert out.shape == (2, sum(model.levels))


def test_generate_without_query_level0_and_without_level_encoding_produces_all_levels():
    torch.manual_seed(0)
    model = _build_tiny_transformer(query_level0=False, use_level_encoding=False, use_rope=False)
    prefix = torch.randint(0, 32, (2, 4))

    out = model.generate(None, prefix, temperature=0.0, use_kv_cache=True)

    assert out.shape == (2, sum(model.levels))


def test_generate_cli_parses_soft_decision_flags():
    parser = generate.build_parser()

    default_args = parser.parse_args(["--config", "dummy.yaml"])
    soft_on = parser.parse_args(["--config", "dummy.yaml", "--soft-decisions", "--soft-temperature", "0.6"])
    soft_off = parser.parse_args(["--config", "dummy.yaml", "--no-soft-decisions"])

    assert default_args.soft_decisions is None
    assert default_args.soft_temperature is None
    assert soft_on.soft_decisions is True
    assert soft_on.soft_temperature == pytest.approx(0.6)
    assert soft_off.soft_decisions is False


@pytest.mark.parametrize("bad_value", ["0", "-0.5", "nan", "inf"])
def test_generate_cli_rejects_non_positive_soft_temperature(bad_value):
    parser = generate.build_parser()

    with pytest.raises(SystemExit):
        parser.parse_args(["--config", "dummy.yaml", "--soft-temperature", bad_value])


def test_generate_load_config_preserves_yaml_soft_decision_defaults(tmp_path):
    gen_cfg = _write_temp_generation_configs(tmp_path, soft_decisions=True, soft_temperature=0.8)
    args = generate.build_parser().parse_args(["--config", str(gen_cfg)])

    _, model_config = generate.load_config(args)

    assert model_config.generation.soft_decisions is True
    assert model_config.generation.soft_temperature == pytest.approx(0.8)


def test_generate_load_config_applies_soft_decision_cli_overrides(tmp_path):
    gen_cfg = _write_temp_generation_configs(tmp_path, soft_decisions=True, soft_temperature=0.8)
    args = generate.build_parser().parse_args(
        ["--config", str(gen_cfg), "--no-soft-decisions", "--soft-temperature", "0.25"]
    )

    _, model_config = generate.load_config(args)

    assert model_config.generation.soft_decisions is False
    assert model_config.generation.soft_temperature == pytest.approx(0.25)


def test_enable_resize_matmuls_up_to_full_survives_dtype_conversions():
    torch.manual_seed(0)
    vq = _build_tiny_vq()
    enable_resize_matmuls(vq)
    q_fp32 = torch.randn(2, vq.levels[1], vq.embed_dim, dtype=torch.float32)

    vq.to(dtype=torch.bfloat16)
    out_bf16 = vq._up_to_full(q_fp32.to(torch.bfloat16), 1, vq.levels[-1])
    ref_bf16 = F.interpolate(q_fp32.transpose(-1, -2), size=(vq.levels[-1],), mode="linear").transpose(-1, -2).to(torch.bfloat16)

    vq.to(dtype=torch.float32)
    out_fp32 = vq._up_to_full(q_fp32, 1, vq.levels[-1])
    ref_fp32 = F.interpolate(q_fp32.transpose(-1, -2), size=(vq.levels[-1],), mode="linear").transpose(-1, -2)

    assert out_bf16.dtype == torch.bfloat16
    assert torch.allclose(out_bf16.float(), ref_bf16.float(), atol=1e-2, rtol=1e-2)
    assert out_fp32.dtype == torch.float32
    assert torch.allclose(out_fp32, ref_fp32, atol=1e-5, rtol=1e-5)


def test_enable_resize_matmuls_next_autoregressive_input_survives_dtype_conversions():
    torch.manual_seed(0)
    vq = _build_tiny_vq()
    enable_resize_matmuls(vq)
    z_base = torch.randn(2, vq.levels[-1], vq.embed_dim, dtype=torch.float32)
    q_base = torch.randn(2, vq.levels[1], vq.embed_dim, dtype=torch.float32)

    vq.to(dtype=torch.bfloat16)
    z_bf16, nxt_bf16 = vq.get_next_autoregressive_input(1, z_base.to(torch.bfloat16), q_base.to(torch.bfloat16))
    up_ref_bf16 = F.interpolate(q_base.transpose(-1, -2), size=(vq.levels[-1],), mode="linear").transpose(-1, -2)
    expected_z_bf16 = (z_base + up_ref_bf16).to(torch.bfloat16)
    expected_nxt_bf16 = F.interpolate(expected_z_bf16.float().transpose(-1, -2), size=(vq.levels[2],), mode="area").transpose(-1, -2).to(torch.bfloat16)

    vq.to(dtype=torch.float32)
    z_fp32, nxt_fp32 = vq.get_next_autoregressive_input(1, z_base.clone(), q_base)
    expected_z_fp32 = z_base + up_ref_bf16
    expected_nxt_fp32 = F.interpolate(expected_z_fp32.transpose(-1, -2), size=(vq.levels[2],), mode="area").transpose(-1, -2)

    assert z_bf16.dtype == torch.bfloat16
    assert nxt_bf16.dtype == torch.bfloat16
    assert torch.allclose(nxt_bf16.float(), expected_nxt_bf16.float(), atol=1e-2, rtol=1e-2)
    assert z_fp32.dtype == torch.float32
    assert nxt_fp32.dtype == torch.float32
    assert torch.allclose(nxt_fp32, expected_nxt_fp32, atol=1e-5, rtol=1e-5)


def test_enable_resize_matmuls_survives_device_move():
    vq = _build_tiny_vq()
    enable_resize_matmuls(vq)
    vq.to(device="meta")

    q_meta = torch.empty(2, vq.levels[1], vq.embed_dim, device="meta", dtype=torch.bfloat16)
    z_meta = torch.empty(2, vq.levels[-1], vq.embed_dim, device="meta", dtype=torch.bfloat16)

    up_out = vq._up_to_full(q_meta, 1, vq.levels[-1])
    z_out, down_out = vq.get_next_autoregressive_input(1, z_meta, q_meta)

    assert up_out.device.type == "meta" and up_out.dtype == torch.bfloat16
    assert up_out.shape == (2, vq.levels[-1], vq.embed_dim)
    assert z_out.device.type == "meta" and z_out.dtype == torch.bfloat16
    assert down_out.device.type == "meta" and down_out.dtype == torch.bfloat16
    assert down_out.shape == (2, vq.levels[2], vq.embed_dim)
