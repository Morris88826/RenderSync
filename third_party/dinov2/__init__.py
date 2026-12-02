# Copyright (c) Meta Platforms, Inc. and affiliates. Licensed under the Apache License 2.0 (see LICENSE).
# Vendored subset of facebookresearch/dinov2: the ViT backbone code, no weights and no torch.hub.


def dinov2_vitb14():
    """ViT-B/14 with the same arguments as torch.hub's `dinov2_vitb14` (dinov2/hub/backbones.py), untrained.
    The weights come from the GAGAvatar renderer checkpoint."""
    from .models.vision_transformer import vit_base
    return vit_base(
        img_size=518, patch_size=14, init_values=1.0, ffn_layer="mlp", block_chunks=0,
        num_register_tokens=0, interpolate_antialias=False, interpolate_offset=0.1,
    )
