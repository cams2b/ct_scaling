import torch.nn as nn

from model.vit import vit_micro_patch16, vit_tiny_patch16, vit_small_patch16, vit_base_patch16, vit_large_patch16, vit_huge_patch16

BUILDERS = {
    "micro": vit_micro_patch16,
    "tiny": vit_tiny_patch16,
    "small": vit_small_patch16,
    "base": vit_base_patch16,
    "large": vit_large_patch16,
    "huge": vit_huge_patch16,
}


class vision_tower(nn.Module):
    """
    3D vision transformer plus a linear CLIP head. encode(vol) -> (B, embed_dim) CLS token is what the
    frozen downstream probe reads; forward(vol) -> (B, projection_dim).
    """

    def __init__(self, vision_cfg, projection_dim):
        super().__init__()
        self.patch_size = tuple(vision_cfg["patch_size"])
        self.grad_checkpointing = vision_cfg.get("grad_checkpointing", True)

        self.backbone = BUILDERS[vision_cfg["name"]](img_size=vision_cfg["image_size"],
                                                     patch_size=self.patch_size,
                                                     in_chans=vision_cfg.get("in_channels", 1),
                                                     grad_checkpointing=self.grad_checkpointing,
                                                     drop_path_rate=vision_cfg.get("drop_path_rate", 0.0),
                                                     proj_drop_rate=vision_cfg.get("proj_drop_rate", 0.0),
                                                     attn_drop_rate=vision_cfg.get("attn_drop_rate", 0.0),
                                                     rope_temperature=vision_cfg.get("rope_temperature", 100.0))

        self.embed_dim = self.backbone.embed_dim
        self.num_prefix_tokens = self.backbone.num_prefix_tokens
        self.out_dim = self.embed_dim
        self.clip_head = nn.Linear(self.out_dim, projection_dim, bias=False)

    def encode(self, vol, spacings=None):
        tokens = self.backbone._final_tokens(vol)
        return tokens[:, 0]

    def forward(self, vol):
        return self.clip_head(self.encode(vol))
