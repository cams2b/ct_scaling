"""
Reporting helpers for the data-scaling trainer. Nothing here touches the loss, the gradient or the
optimizer. `step_report` is the periodic stdout + wandb line; `write_json` is the atomic sidecar write every run artifact goes through.
"""

import json
import os
import time


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


class step_report:
    """
    The periodic training line -- one stdout print and one wandb dict. Owns the throughput window.
    """

    def __init__(self, global_batch, wandb_enabled, every=50):
        self.global_batch = global_batch
        self.wandb_enabled = wandb_enabled
        self.every = every
        self.reset()

    def reset(self):
        self.t0 = time.time()
        self.steps = 0

    def tick(self):
        self.steps += 1

    def due(self, global_step):
        return global_step % self.every == 0

    def emit(self, model, batch, epoch, global_step, loss, lr, grad_norm):
        """
        `model` is the UNWRAPPED clip_model.
        """
        loss_val = float(loss.detach())
        vol_per_sec = self.global_batch * self.steps / max(time.time() - self.t0, 1e-6)
        logit_scale = float(model.logit_scale.detach().exp())

        log = {
            "train/loss": loss_val,
            "train/lr": lr,
            "train/volumes_per_sec": vol_per_sec,
            "train/logit_scale": logit_scale,
            "train/samples_seen": global_step * self.global_batch,
            "epoch": epoch,
        }
        if grad_norm is not None:
            log["train/grad_norm"] = float(grad_norm)

        print(f"[train e{epoch} s{global_step}] loss {loss_val:.4f} lr {lr:.2e} "
              f"scale {logit_scale:.2f} | {vol_per_sec:.2f} vol/s", flush=True)
        if self.wandb_enabled:
            import wandb
            wandb.log(log, step=global_step)

        self.reset()
