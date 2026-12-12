"""
Image-text contrastive model for the data-scaling runs: a 3D ViT vision tower bound to a FROZEN cached
report embedding (Qwen3-Embedding-8B, embedded offline) through a learned projection, trained with the
CLIP loss (softmax InfoNCE) and one learned scalar temperature.

Only `.encoder` matters after training: `save_encoder` persists the bare vision-tower state_dict the
linear probes read; `save_all` persists everything needed to re-embed images AND reports in
the shared space.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.language_tower import cache_text_encoder
from model.loss import ClipLoss
from model.vision_tower import vision_tower


class clip_model(nn.Module):

    def __init__(self, vision_cfg, projection_dim, logit_scale_init=2.6593, text_embedding_dim=4096,
                 text_proj_type="mlp"):
        super().__init__()
        self.encoder = vision_tower(vision_cfg, projection_dim)
        self.text = cache_text_encoder(embedding_dim=text_embedding_dim,
                                       output_dim=projection_dim,
                                       proj_type=text_proj_type)

        self.logit_scale = nn.Parameter(torch.tensor(float(logit_scale_init)))
        self.criterion = ClipLoss(local_loss=False, gather_with_grad=True, cache_labels=True,
                                  rank=0, world_size=1)

    def encode_image(self, img):
        """
        (B,1,D,H,W) -> (B, projection_dim), L2-normalised: the image side of the shared space.
        """
        return F.normalize(self.encoder(img), dim=-1)

    def encode_text(self, text_emb):
        """
        (B, 4096) cached report embedding -> (B, projection_dim), L2-normalised.
        """
        return F.normalize(self.text(text_emb), dim=-1)

    def forward(self, img, text_emb):
        z_img = self.encode_image(img)
        z_txt = self.encode_text(text_emb)
        loss = self.criterion(z_img, z_txt, self.logit_scale.exp())
        return {"loss": loss}

    def clamp_logit_scale(self):
        """
        OpenCLIP keeps the softmax temperature in [1, 100].
        """
        with torch.no_grad():
            self.logit_scale.clamp_(0, math.log(100))

    def set_distributed(self, rank, world_size):
        self.criterion.rank = rank
        self.criterion.world_size = world_size

    def save_encoder(self, path):
        """
        The bare vision-tower state_dict, what the linear probes read.
        """
        torch.save(self.encoder.state_dict(), path)

    def save_all(self, path):
        torch.save({"model": self.state_dict()}, path)
