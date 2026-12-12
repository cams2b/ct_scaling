"""
Training dataset for the pretraining runs: one xlsx manifest, image + cached report embedding only,
default collate.

The manifest has columns
    pt_path, subject_key, corpus, text_emb_path
pt_path is a .pt file holding {"volume": (D, H, W) HU tensor}; text_emb_path a .pt file holding
{"text_embedding": (4096,) tensor}. `subject_key` feeds the patient-disjoint batch sampler; `corpus` is
only reported.
"""

import pandas as pd
import torch
from torch.utils.data import Dataset


def crop_or_pad(img, target_size):
    """
    Center crop/pad a (C, D, H, W) tensor to target_size (D, H, W).
    """
    _, d, h, w = img.shape

    pad_d = max(target_size[0] - d, 0)
    pad_h = max(target_size[1] - h, 0)
    pad_w = max(target_size[2] - w, 0)
    pad_d1, pad_d2 = pad_d // 2, pad_d - pad_d // 2
    pad_h1, pad_h2 = pad_h // 2, pad_h - pad_h // 2
    pad_w1, pad_w2 = pad_w // 2, pad_w - pad_w // 2

    img = torch.nn.functional.pad(img[None, ...], (pad_w1, pad_w2, pad_h1, pad_h2, pad_d1, pad_d2),
                                  mode="constant", value=0).squeeze(0)

    _, d, h, w = img.shape
    sd = (d - target_size[0]) // 2
    sh = (h - target_size[1]) // 2
    sw = (w - target_size[2]) // 2

    return img[:, sd:sd + target_size[0], sh:sh + target_size[1], sw:sw + target_size[2]].contiguous()


def random_crop_or_pad(img, target_size):
    """
    Random-offset crop/pad of a (C, D, H, W) tensor to target_size (D, H, W).
    """
    _, d, h, w = img.shape

    pad_d = max(target_size[0] - d, 0)
    pad_h = max(target_size[1] - h, 0)
    pad_w = max(target_size[2] - w, 0)
    pad_d1 = int(torch.randint(0, pad_d + 1, (1,)))
    pad_h1 = int(torch.randint(0, pad_h + 1, (1,)))
    pad_w1 = int(torch.randint(0, pad_w + 1, (1,)))
    pad_d2, pad_h2, pad_w2 = pad_d - pad_d1, pad_h - pad_h1, pad_w - pad_w1

    img = torch.nn.functional.pad(img[None, ...], (pad_w1, pad_w2, pad_h1, pad_h2, pad_d1, pad_d2),
                                  mode="constant", value=0).squeeze(0)

    _, d, h, w = img.shape
    sd = int(torch.randint(0, d - target_size[0] + 1, (1,)))
    sh = int(torch.randint(0, h - target_size[1] + 1, (1,)))
    sw = int(torch.randint(0, w - target_size[2] + 1, (1,)))

    return img[:, sd:sd + target_size[0], sh:sh + target_size[1], sw:sw + target_size[2]].contiguous()


def jitter_hu(img, scale, shift):
    gain = 1.0 + float(torch.empty(1).uniform_(-scale, scale))
    offset = float(torch.empty(1).uniform_(-shift, shift))
    return img * gain + offset


class scaling_dataset(Dataset):

    def __init__(self, manifest, image_size, hu_clip=(-1000.0, 1000.0), random_crop=False,
                 random_crop_p=0.5, hu_jitter=False, hu_jitter_p=0.5, hu_jitter_scale=0.05,
                 hu_jitter_shift=20.0):
        self.manifest = manifest
        self.image_size = tuple(image_size)
        self.hu_lo = float(hu_clip[0])
        self.hu_hi = float(hu_clip[1])
        self.random_crop = random_crop
        self.random_crop_p = random_crop_p
        self.hu_jitter = hu_jitter
        self.hu_jitter_p = hu_jitter_p
        self.hu_jitter_scale = hu_jitter_scale
        self.hu_jitter_shift = hu_jitter_shift

        df = pd.read_excel(manifest)

        self.pt_paths = df["pt_path"].astype(str).tolist()
        self.subject_ids = df["subject_key"].astype(str).tolist()
        self.corpora = df["corpus"].astype(str).tolist()
        self.text_emb_paths = df["text_emb_path"].astype(str).tolist()

    def rows_per_corpus(self):
        counts = {}
        for corpus in self.corpora:
            counts[corpus] = counts.get(corpus, 0) + 1
        return counts

    def coverage(self):
        counts = self.rows_per_corpus()
        n = len(self.pt_paths)
        rows = [f"{n:,} rows, {len(set(self.subject_ids)):,} subjects from {self.manifest}"]
        for corpus in sorted(counts):
            rows.append(f"  {corpus:<12} {counts[corpus]:>8,} ({100 * counts[corpus] / n:5.1f}%)")
        return "\n".join(rows)

    def __len__(self):
        return len(self.pt_paths)

    def load_pt(self, pt_path):
        """
        .pt volume -> (1, D, H, W) in [0, 1]: optional HU jitter, clamp to hu_clip, crop/pad to image_size.
        torch.rand rather than random.random: DataLoader reseeds torch per worker per epoch.
        """
        d = torch.load(pt_path, map_location="cpu", weights_only=False)
        img = d["volume"].unsqueeze(0).float()

        if self.hu_jitter and float(torch.rand(1)) < self.hu_jitter_p:
            img = jitter_hu(img, self.hu_jitter_scale, self.hu_jitter_shift)

        img = img.clamp(self.hu_lo, self.hu_hi)
        img = (img - self.hu_lo) / (self.hu_hi - self.hu_lo)

        if self.random_crop and float(torch.rand(1)) < self.random_crop_p:
            return random_crop_or_pad(img, self.image_size)
        else:
            return crop_or_pad(img, self.image_size)

    def __getitem__(self, i):
        image = self.load_pt(self.pt_paths[i])
        text_emb = torch.load(self.text_emb_paths[i], weights_only=True)["text_embedding"].float()

        return {
            "image": image,
            "text_emb": text_emb,
            "index": i,
        }
