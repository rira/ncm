import os
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.common import Block, SelfAttention, precompute_rope_cos_sin  # noqa: E402
from models.next_concept import NextConceptTransformer  # noqa: E402
from models.vqvae import VQVAE  # noqa: E402


def _make_attn_config(
    n_embd=16,
    n_head=4,
    n_kv_heads=4,
    use_qk_norm=True,
    parallel_block=False,
):
    return SimpleNamespace(
        n_embd=n_embd,
        n_head=n_head,
        n_kv_heads=n_kv_heads,
        bias=False,
        dropout=0.0,
        use_qk_norm=use_qk_norm,
        parallel_block=parallel_block,
    )


def _make_tiny_ncm(*, prefix_pad_token_id=None, query_level0=False):
    torch.manual_seed(0)
    levels = [1, 2, 4]
    vqvae = VQVAE(
        in_vocab_size=32,
        context_length=8,
        embed_dim=16,
        vqvae_vocab_size=[16] * len(levels),
        n_layers=1,
        compression_factor=2,
        dropout=0.0,
        vector_quantizer_config=OmegaConf.create({
            "clss": "multiscale_residual_vector_quantizer",
            "decay": 0.99,
            "commitment_cost": 0.25,
            "levels": {
                "use_manual_levels": True,
                "manual_levels": levels,
            },
        }),
    )
    n_heads = len(levels) if query_level0 else len(levels) - 1
    config = OmegaConf.create({
        "n_embd": 16,
        "n_layer": 2,
        "n_head": 4,
        "n_kv_heads": 2,
        "dropout": 0.0,
        "bias": False,
        "vocab_size": [16] * n_heads,
        "prefix_len": 4,
        "use_level_encoding": True,
        "use_rope": True,
        "use_qk_norm": True,
        "predict_level0": not query_level0,
        "query_level0": query_level0,
        "prefix_pad_token_id": prefix_pad_token_id,
    })
    model = NextConceptTransformer(vqvae_local=vqvae, config=config)
    model.eval()
    return model


def test_qk_norm_autocast_aligns_kv_cache_and_sdpa_dtypes(monkeypatch):
    torch.manual_seed(1)
    attn = SelfAttention(_make_attn_config(use_qk_norm=True)).eval()
    x = torch.randn(2, 5, 16)
    rope = precompute_rope_cos_sin(torch.arange(8), head_dim=4)
    sdpa_dtypes = []
    orig_sdpa = F.scaled_dot_product_attention

    def spy_sdpa(q, k, v, *args, **kwargs):
        sdpa_dtypes.append((q.dtype, k.dtype, v.dtype))
        return orig_sdpa(q, k, v, *args, **kwargs)

    monkeypatch.setattr(F, "scaled_dot_product_attention", spy_sdpa)

    with torch.autocast("cpu", dtype=torch.bfloat16):
        y1, new_kv = attn(x, rope_cos_sin=rope, return_kv=True, is_causal=False)
        y2 = attn(x[:, :3], rope_cos_sin=rope, past_kv=new_kv, is_causal=False)

    assert new_kv[0].dtype == torch.bfloat16
    assert new_kv[1].dtype == torch.bfloat16
    assert y1.dtype == torch.bfloat16
    assert y2.dtype == torch.bfloat16
    assert sdpa_dtypes == [
        (torch.bfloat16, torch.bfloat16, torch.bfloat16),
        (torch.bfloat16, torch.bfloat16, torch.bfloat16),
    ]


def test_qk_norm_autocast_gqa_aligns_kv_cache_dtypes():
    torch.manual_seed(2)
    attn = SelfAttention(_make_attn_config(n_head=4, n_kv_heads=2, use_qk_norm=True)).eval()
    x = torch.randn(2, 4, 16)
    rope = precompute_rope_cos_sin(torch.arange(6), head_dim=4)

    with torch.autocast("cpu", dtype=torch.bfloat16):
        y, (new_k, new_v) = attn(x, rope_cos_sin=rope, return_kv=True, is_causal=False)

    assert new_k.dtype == torch.bfloat16
    assert new_v.dtype == torch.bfloat16
    assert y.dtype == torch.bfloat16


def test_self_attention_non_causal_matches_zero_mask():
    torch.manual_seed(3)
    attn = SelfAttention(_make_attn_config(use_qk_norm=False)).eval()
    x = torch.randn(2, 6, 16)
    zero_mask = torch.zeros(1, 1, 6, 6)

    y_fast = attn(x, attn_mask=None, is_causal=False)
    y_mask = attn(x, attn_mask=zero_mask)

    assert torch.allclose(y_fast, y_mask, atol=1e-6, rtol=1e-5)


def test_self_attention_non_causal_differs_from_causal():
    torch.manual_seed(4)
    attn = SelfAttention(_make_attn_config(use_qk_norm=False)).eval()
    x = torch.randn(2, 6, 16)

    y_non_causal = attn(x, attn_mask=None, is_causal=False)
    y_causal = attn(x, attn_mask=None, is_causal=True)

    assert not torch.allclose(y_non_causal[:, :-1], y_causal[:, :-1], atol=1e-5)
    assert torch.allclose(y_non_causal[:, -1], y_causal[:, -1], atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("parallel_block", [False, True])
def test_block_forwards_is_causal_flag(parallel_block):
    torch.manual_seed(5)
    block = Block(_make_attn_config(use_qk_norm=False, parallel_block=parallel_block)).eval()
    x = torch.randn(2, 5, 16)
    zero_mask = torch.zeros(1, 1, 5, 5)

    y_fast = block(x, attn_mask=None, is_causal=False)
    y_mask = block(x, attn_mask=zero_mask)
    y_causal = block(x, attn_mask=None, is_causal=True)

    assert torch.allclose(y_fast, y_mask, atol=1e-6, rtol=1e-5)
    assert not torch.allclose(y_fast[:, :-1], y_causal[:, :-1], atol=1e-5)


def test_self_attention_past_kv_keeps_is_causal_false(monkeypatch):
    torch.manual_seed(6)
    attn = SelfAttention(_make_attn_config(use_qk_norm=False)).eval()
    x = torch.randn(1, 3, 16)
    past_kv = (torch.randn(1, 4, 4, 4), torch.randn(1, 4, 4, 4))
    causal_flags = []
    orig_sdpa = F.scaled_dot_product_attention

    def spy_sdpa(q, k, v, *args, **kwargs):
        causal_flags.append(kwargs.get("is_causal"))
        return orig_sdpa(q, k, v, *args, **kwargs)

    monkeypatch.setattr(F, "scaled_dot_product_attention", spy_sdpa)

    attn(x, attn_mask=None, past_kv=past_kv, is_causal=True)

    assert causal_flags == [False]


@pytest.mark.parametrize("use_kv_cache", [True, False])
def test_generate_unpadded_avoids_all_zero_masks_under_bf16_autocast(monkeypatch, use_kv_cache):
    model = _make_tiny_ncm(prefix_pad_token_id=None)
    prefix_tokens = torch.randint(1, 32, (2, 8))
    sdpa_calls = []
    orig_sdpa = F.scaled_dot_product_attention

    def spy_sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False):
        sdpa_calls.append({
            "dtypes": (q.dtype, k.dtype, v.dtype),
            "has_mask": attn_mask is not None,
            "is_all_zero": bool(attn_mask is not None and torch.all(attn_mask == 0).item()),
            "is_causal": is_causal,
        })
        return orig_sdpa(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal)

    monkeypatch.setattr(F, "scaled_dot_product_attention", spy_sdpa)

    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = model.generate(
            idx=None,
            prefix_tokens=prefix_tokens,
            temperature=0.0,
            use_kv_cache=use_kv_cache,
        )

    assert out.shape == (2, 7)
    assert all(c["dtypes"] == (torch.bfloat16, torch.bfloat16, torch.bfloat16) for c in sdpa_calls)
    assert not any(c["is_all_zero"] for c in sdpa_calls)
    assert not any(c["is_causal"] for c in sdpa_calls)
    if use_kv_cache:
        assert all(not c["has_mask"] for c in sdpa_calls)


@pytest.mark.parametrize("use_kv_cache", [True, False])
def test_generate_unpadded_matches_explicit_zero_bias_under_bf16_autocast(use_kv_cache):
    model_fast = _make_tiny_ncm(prefix_pad_token_id=None)
    model_zero_bias = _make_tiny_ncm(prefix_pad_token_id=999)
    model_zero_bias.load_state_dict(model_fast.state_dict())
    prefix_tokens = torch.randint(1, 32, (2, 8))

    with torch.autocast("cpu", dtype=torch.bfloat16):
        out_fast, z_fast = model_fast.generate(
            idx=None,
            prefix_tokens=prefix_tokens,
            temperature=0.0,
            use_kv_cache=use_kv_cache,
            return_latent=True,
        )
        out_zero, z_zero = model_zero_bias.generate(
            idx=None,
            prefix_tokens=prefix_tokens,
            temperature=0.0,
            use_kv_cache=use_kv_cache,
            return_latent=True,
        )

    assert torch.equal(out_fast, out_zero)
    assert torch.allclose(z_fast, z_zero, atol=1e-4, rtol=1e-3)


@pytest.mark.parametrize("use_kv_cache", [True, False])
def test_generate_padded_prefix_retains_padding_mask_under_bf16_autocast(monkeypatch, use_kv_cache):
    model = _make_tiny_ncm(prefix_pad_token_id=0)
    prefix_tokens = torch.randint(1, 32, (2, 8))
    prefix_tokens[0, :2] = 0
    seen_neg_inf = []
    orig_sdpa = F.scaled_dot_product_attention

    def spy_sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False):
        if attn_mask is not None:
            seen_neg_inf.append(bool(torch.isneginf(attn_mask).any().item()))
        return orig_sdpa(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal)

    monkeypatch.setattr(F, "scaled_dot_product_attention", spy_sdpa)

    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = model.generate(
            idx=None,
            prefix_tokens=prefix_tokens,
            temperature=0.0,
            use_kv_cache=use_kv_cache,
        )

    assert out.shape == (2, 7)
    assert any(seen_neg_inf)
