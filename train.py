"""
Entry point for the pretraining runs: build clip_model from the yaml and train.

    accelerate launch --num_processes 4 train.py --config <run>.yaml

A finished run (done.json present) exits immediately, so a chained resubmission is a no-op.
"""

import os

import argparse

import yaml
from accelerate.utils import set_seed

from model.model import clip_model
from trainer import train


def build_model(config):
    mdl = config["model"]
    model = clip_model(
        vision_cfg=mdl["vision"],
        projection_dim=mdl["projection_dim"],
        logit_scale_init=mdl.get("logit_scale_init", 2.6593),
        text_embedding_dim=mdl.get("txt_emb_dim", 4096),
        text_proj_type=mdl.get("txt_proj_type", "mlp"),
    )
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)
    set_seed(config["training"]["seed"])

    out_dir = os.path.join(config["experiment"]["output_path"], config["experiment"]["name"])
    if os.path.exists(os.path.join(out_dir, "done.json")):
        print(f"[train] {out_dir}/done.json exists -- nothing to do", flush=True)
        return

    model = build_model(config)
    train(model, config)


if __name__ == "__main__":
    main()
