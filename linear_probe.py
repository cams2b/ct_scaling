"""
Linear-probe evaluation of a pretrained encoder. Each volume is HU-clipped to [0, 1], center cropped or
padded to the training image size and encoded once; the CLS token is the feature. Per task: StandardScaler
+ class-balanced L2 logistic regression fit on train at every C in C_GRID, the C with the best val AUC is
kept and scored on val and on test (set TEST_PATH = None when there is no test split). Tasks with fewer than MIN_PER_CLASS train
positives or negatives, or one class in an evaluated split, are skipped.

Train, val and test tables (.csv or .xlsx): a pt_path column and one 0/1 column per task (-1 = missing
label). STUDY_COL names a column whose duplicates are dropped (first row kept) before encoding, e.g.
"study" for CT-RATE, which has several reconstructions per study; STUDY_COL is not a task.

    python linear_probe.py
"""

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from dataset import crop_or_pad
from train import build_model

CONFIG_PATH = "path to run yaml"
CHECKPOINT_PATH = "path to model_final.pth"
TRAIN_PATH = "path to csv or xlsx"
VAL_PATH = "path to csv or xlsx"
TEST_PATH = "path to csv or xlsx"
STUDY_COL = None

C_GRID = [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.316, 1.0]
MIN_PER_CLASS = 10


def read_table(path):
    if path.endswith(".csv"):
        df = pd.read_csv(path)
    else:
        df = pd.read_excel(path)
    if STUDY_COL is not None:
        df = df.drop_duplicates(subset=STUDY_COL, keep="first").reset_index(drop=True)
    return df


@torch.no_grad()
def encode(encoder, pt_paths, image_size, hu_clip):
    lo, hi = hu_clip
    feats = []
    for pt_path in pt_paths:
        vol = torch.load(pt_path, map_location="cpu")["volume"].float()[None]
        vol = (vol.clamp(lo, hi) - lo) / (hi - lo)
        vol = crop_or_pad(vol, image_size)[None].to("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            feats.append(encoder.encode(vol).float().cpu())
    return torch.cat(feats).numpy()


def main():
    with open(CONFIG_PATH) as f:
        config = yaml.safe_load(f)
    image_size = tuple(config["model"]["vision"]["image_size"])
    hu_clip = tuple(config["data"]["hu_clip"])

    model = build_model(config)
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location="cpu")["model"])
    encoder = model.encoder.to("cuda").eval()

    tables = {"train": read_table(TRAIN_PATH), "val": read_table(VAL_PATH)}
    if TEST_PATH is not None:
        tables["test"] = read_table(TEST_PATH)
    feats = {}
    for split in tables:
        feats[split] = encode(encoder, tables[split]["pt_path"], image_size, hu_clip)

    tasks = []
    for column in tables["train"].columns:
        if column != "pt_path" and column != STUDY_COL:
            tasks.append(column)

    rows = []
    for task in tasks:
        x = {}
        y = {}
        for split in tables:
            keep = (tables[split][task] != -1).to_numpy()
            x[split] = feats[split][keep]
            y[split] = tables[split][task].to_numpy()[keep]
        if (y["train"] == 1).sum() < MIN_PER_CLASS or (y["train"] == 0).sum() < MIN_PER_CLASS:
            continue
        one_class = False
        for split in tables:
            if split != "train" and len(np.unique(y[split])) < 2:
                one_class = True
        if one_class:
            continue

        scaler = StandardScaler().fit(x["train"])
        best_auc = -1.0
        for c in C_GRID:
            probe = LogisticRegression(C=c, class_weight="balanced", max_iter=5000).fit(scaler.transform(x["train"]), y["train"])
            auc = roc_auc_score(y["val"], probe.predict_proba(scaler.transform(x["val"]))[:, 1])
            if auc > best_auc:
                best_auc = auc
                best_c = c
                best_probe = probe

        row = {"task": task, "C": best_c, "val_auc": best_auc}
        if TEST_PATH is not None:
            row["test_auc"] = roc_auc_score(y["test"], best_probe.predict_proba(scaler.transform(x["test"]))[:, 1])
        rows.append(row)
        print(row)

    results = pd.DataFrame(rows)
    print(f"mean val AUC over {len(results)} tasks: {results['val_auc'].mean():.3f}")
    if TEST_PATH is not None:
        print(f"mean test AUC over {len(results)} tasks: {results['test_auc'].mean():.3f}")


if __name__ == "__main__":
    main()
