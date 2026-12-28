#!/usr/bin/env python3
"""Check that Qwen3-VL vision attention/ops are independent across temporal patch planes.

Small random Qwen3VLVisionModel, no checkpoint required.  The assertions match the
semantics used by the native budget study:

  1. perturbing one temporal patch plane does not change the outputs of another;
  2. running [t,h,w] in one call is equivalent to running the t planes separately
     and concatenating in t order (up to floating-point association).

Run:
    ./.venv-xpu/bin/python rt/test/vision_temporal_independence.py
"""

import torch
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel


def max_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a - b).abs().max().item()


def main() -> None:
    torch.manual_seed(0)
    cfg = Qwen3VLVisionConfig(
        depth=2,
        hidden_size=16,
        num_heads=2,
        intermediate_size=32,
        num_position_embeddings=4,
        patch_size=2,
        temporal_patch_size=2,
        spatial_merge_size=2,
        out_hidden_size=8,
        deepstack_visual_indexes=[0],
        rope_parameters={"rope_type": "axial", "rope_theta": 10000.0},
    )
    model = Qwen3VLVisionModel(cfg).eval()

    t, h, w = 3, 4, 4
    patch_dim = 3 * 2 * 2 * 2
    x = torch.randn(t * h * w, patch_dim)
    grid = torch.tensor([[t, h, w]])

    with torch.no_grad():
        full = model(x, grid)
        split = [
            model(x[0 : 2 * h * w], torch.tensor([[2, h, w]])),
            model(x[2 * h * w :], torch.tensor([[1, h, w]])),
        ]

    # 1. The temporal planes must be independent: change plane 1 only.
    x2 = x.clone()
    x2[h * w : 2 * h * w] += 100.0
    with torch.no_grad():
        perturbed = model(x2, grid)

    pool_per_t = (h * w) // (cfg.spatial_merge_size**2)
    for plane in (0, 2):
        lo, hi = plane * pool_per_t, (plane + 1) * pool_per_t
        d = max_diff(
            full.pooler_output[lo:hi], perturbed.pooler_output[lo:hi]
        )
        print(f"perturb t=1 -> pooler plane {plane}: max abs diff {d:.3e}")
        assert d == 0.0, d

    # 2. Full forward == concatenation of per-t-plane forwards, in t order.
    cat_pool = torch.cat([p.pooler_output for p in split], dim=0)
    d_pool = max_diff(full.pooler_output, cat_pool)
    print(f"full vs t-split pooler: max abs diff {d_pool:.3e}")
    assert d_pool < 1e-5, d_pool

    for idx, a in enumerate(full.deepstack_features):
        b = torch.cat([p.deepstack_features[idx] for p in split], dim=0)
        d = max_diff(a, b)
        print(f"full vs t-split deepstack[{idx}]: max abs diff {d:.3e}")
        assert d < 1e-5, d

    d_last = max_diff(
        full.last_hidden_state, torch.cat([p.last_hidden_state for p in split], dim=0)
    )
    print(f"full vs t-split last_hidden: max abs diff {d_last:.3e}")
    assert d_last < 1e-5, d_last

    print("PASS: temporal patch planes are independent; t-split is exact (FP association only).")


if __name__ == "__main__":
    main()
