"""
Training loop for the pretraining runs:

  * a FIXED SAMPLES-SEEN budget (training.samples_seen) instead of epochs. total_steps =
    ceil(samples_seen / global_batch) and one cosine schedule spans exactly those steps, so every rung
    of the data ladder sees the same number of samples and its LR reaches zero at the same point; a
    small rung simply runs more epochs of the per-epoch sampler.
  * validation loss at fixed FRACTIONS of the budget (training.n_evals; the last one is the final
    checkpoint), not per epoch -- a 1/32 rung runs ~160 epochs.
  * step-cadence RESUME (training.resume, training.checkpoint_every_steps): accelerator.save_state
    into a rolling train_state/ dir plus a rank-0 JSON sidecar. A relaunch with the same
    experiment.name continues mid-epoch; done.json short-circuits a finished run.
  * run_meta.json at start, evals.jsonl per evaluation, done.json at the end.

Checkpoints (vision tower only, plus the full model):
    weights/encoder_last.pth, model_last.pth            every evaluation
    weights/encoder_final.pth, model_final.pth          the last evaluation of the schedule
"""

import json
import math
import os
import shutil
import time
from datetime import timedelta

import torch
import transformers
from accelerate import Accelerator, DistributedDataParallelKwargs, InitProcessGroupKwargs
from accelerate import skip_first_batches

from dataset import scaling_dataset
from sampler import subject_disjoint_batch_sampler
from utils import step_report, write_json


def param_groups(model, weight_decay):
    """
    No weight decay on 1-D tensors and the temperature.
    """
    decay = []
    no_decay = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or "logit_scale" in name:
            no_decay.append(p)
        else:
            decay.append(p)
    return [{"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0}]


def make_sampler(dataset, batch_size, world_size, seed, shuffle, disjoint):
    """
    None when subject-disjoint batches are not requested (plain shuffled loader).
    """
    if not disjoint:
        return None
    return subject_disjoint_batch_sampler(dataset.subject_ids, batch_size, world_size, seed, shuffle=shuffle)


def make_loader(dataset, batch_size, num_workers, shuffle, batch_sampler):
    kwargs = {}
    if num_workers > 0:
        kwargs = {"prefetch_factor": 2, "persistent_workers": False}
    if batch_sampler is not None:
        return torch.utils.data.DataLoader(dataset, batch_sampler=batch_sampler,
                                           num_workers=num_workers, pin_memory=False, **kwargs)
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=True,
                                       num_workers=num_workers, pin_memory=False, **kwargs)


@torch.no_grad()
def validate(model, val_loader, accelerator):
    """
    Mean contrastive loss over the val-loss subset, all-reduced.
    """
    model.eval()
    local_sum = 0.0
    local_n = 0
    for batch in val_loader:
        out = model(batch["image"], batch["text_emb"])
        local_sum += float(out["loss"].detach())
        local_n += 1
    model.train()

    stats = accelerator.reduce(torch.tensor([local_sum, float(local_n)], device=accelerator.device), "sum")
    return float(stats[0]) / max(float(stats[1]), 1.0)


def save_train_state(accelerator, state_dir, progress_path, progress):
    """
    Crash-safe rolling checkpoint: save_state writes to a side dir, rank 0
    promotes it with two atomic renames, and the JSON sidecar is the commit marker, written last.
    """
    tmp_dir = state_dir + ".saving"
    prev_dir = state_dir + ".prev"
    if accelerator.is_main_process and os.path.isdir(tmp_dir):
        shutil.rmtree(tmp_dir)
    accelerator.wait_for_everyone()
    accelerator.save_state(tmp_dir)
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        if os.path.isdir(prev_dir):
            shutil.rmtree(prev_dir)
        if os.path.isdir(state_dir):
            os.rename(state_dir, prev_dir)
        os.rename(tmp_dir, state_dir)
        write_json(progress_path, progress)
    accelerator.wait_for_everyone()


def train(model, config):
    exp, data, trn, wb = config["experiment"], config["data"], config["training"], config["wandb"]
    mdl = config["model"]
    vision = mdl["vision"]
    accum = trn.get("accumulation_steps", 1)

    mixed_precision = "bf16"
    if not trn.get("use_amp", True):
        mixed_precision = "no"
    accelerator = Accelerator(
        mixed_precision=mixed_precision,
        gradient_accumulation_steps=accum,
        kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=False),
                         InitProcessGroupKwargs(timeout=timedelta(hours=8))],
    )
    world_size = accelerator.num_processes
    out_dir = os.path.join(exp["output_path"], exp["name"])
    weights_dir = os.path.join(out_dir, "weights")
    if accelerator.is_main_process:
        os.makedirs(weights_dir, exist_ok=True)
        print(f"[train] world_size={world_size} mp={accelerator.mixed_precision}", flush=True)

    # --- data ---
    image_size = tuple(vision["image_size"])
    hu_clip = tuple(data.get("hu_clip", [-1000.0, 1000.0]))
    train_ds = scaling_dataset(manifest=data["train_manifest"],
                               image_size=image_size,
                               hu_clip=hu_clip,
                               random_crop=data.get("random_crop", False),
                               random_crop_p=data.get("random_crop_p", 0.5),
                               hu_jitter=data.get("hu_jitter", False),
                               hu_jitter_p=data.get("hu_jitter_p", 0.5),
                               hu_jitter_scale=data.get("hu_jitter_scale", 0.05),
                               hu_jitter_shift=data.get("hu_jitter_shift", 20.0))
    val_ds = scaling_dataset(manifest=data["val_loss_manifest"], image_size=image_size, hu_clip=hu_clip)

    disjoint = data.get("subject_disjoint_batches", False)
    seed = trn.get("seed", 0)
    train_sampler = make_sampler(train_ds, trn["batch_size"], world_size, seed, True, disjoint)
    val_sampler = make_sampler(val_ds, trn["batch_size"], world_size, seed, False, disjoint)
    train_loader = make_loader(train_ds, trn["batch_size"], trn["num_workers"], True, train_sampler)
    val_loader = make_loader(val_ds, trn["batch_size"], trn["num_workers"], False, val_sampler)

    if accelerator.is_main_process:
        print(f"[train] train corpus:\n{train_ds.coverage()}", flush=True)
        print(f"[train] val-loss corpus:\n{val_ds.coverage()}", flush=True)
        if train_sampler is not None:
            print(f"[train] subject-disjoint batches | {train_sampler.n_subjects:,} subjects, "
                  f"max {train_sampler.max_scans_per_subject} rows each | global batch {train_sampler.global_batch}", flush=True)

    # --- optimizer ---
    optimizer = torch.optim.AdamW(param_groups(model, trn["weight_decay"]), lr=trn["learning_rate"],
                                  betas=(trn.get("beta1", 0.9), trn.get("beta2", 0.98)),
                                  eps=trn.get("eps", 1.0e-6))
    model, optimizer, train_loader, val_loader = accelerator.prepare(model, optimizer, train_loader, val_loader)
    unwrapped = accelerator.unwrap_model(model)
    unwrapped.set_distributed(accelerator.process_index, world_size)

    # --- fixed samples-seen schedule ---
    global_batch = trn["batch_size"] * world_size * accum
    total_steps = math.ceil(trn["samples_seen"] / global_batch)
    warmup_steps = math.ceil(total_steps * trn.get("warmup_ratio", 0.04))
    # ceil: accelerate syncs on the last batch of the loader, so a partial accumulation window still steps
    steps_per_epoch = math.ceil(len(train_loader) / accum)
    n_evals = trn.get("n_evals", 5)
    eval_steps = []
    for k in range(1, n_evals + 1):
        eval_steps.append(round(total_steps * k / n_evals))
    checkpoint_every = trn.get("checkpoint_every_steps", 0)
    scheduler = transformers.get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    schedule = {"global_batch": global_batch, "total_steps": total_steps, "warmup_steps": warmup_steps,
                "steps_per_epoch": steps_per_epoch, "world_size": world_size, "samples_seen": trn["samples_seen"]}

    # --- resume ---
    resume_enabled = bool(trn.get("resume", False))
    state_dir = os.path.join(out_dir, "train_state")
    progress_path = os.path.join(out_dir, "train_state_progress.json")
    do_resume = resume_enabled and os.path.exists(progress_path) and os.path.isdir(state_dir)
    global_step = 0
    epoch = 0
    offset = 0
    eval_idx = 0
    wandb_run_id = None
    train_seconds = 0.0
    n_resumes = 0
    if do_resume:
        with open(progress_path) as f:
            prog = json.load(f)
        if prog["schedule"] != schedule:
            raise RuntimeError(f"[RESUME] schedule changed since the checkpoint: saved {prog['schedule']} vs current {schedule}. "
                               f"Start a fresh run (new experiment.name / delete {state_dir}*).")
        global_step = prog["global_step"]
        epoch = prog["epoch"]
        offset = prog["offset"]
        eval_idx = prog["eval_idx"]
        wandb_run_id = prog["wandb_run_id"]
        train_seconds = prog["train_seconds"]
        n_resumes = prog["n_resumes"] + 1
    if resume_enabled:
        # register order is load-bearing: save_state/load_state restore custom objects positionally
        accelerator.register_for_checkpointing(scheduler)
    if do_resume:
        accelerator.load_state(state_dir)
        if accelerator.is_main_process:
            print(f"[train] RESUME #{n_resumes}: step {global_step}/{total_steps}, eval {eval_idx}", flush=True)

    if accelerator.is_main_process:
        print(f"[train] global_batch={global_batch} total_steps={total_steps} warmup={warmup_steps} "
              f"steps/epoch~{steps_per_epoch} epochs~{math.ceil(total_steps / steps_per_epoch)} evals at {eval_steps}", flush=True)
        if wb["enabled"]:
            import wandb
            if do_resume and wandb_run_id:
                run = wandb.init(project=wb["project"], entity=wb["entity"], name=exp["name"], config=config,
                                 id=wandb_run_id, resume="allow")
            else:
                run = wandb.init(project=wb["project"], entity=wb["entity"], name=exp["name"], config=config)
            wandb_run_id = run.id
        if not do_resume:
            n_params = 0
            for p in unwrapped.encoder.parameters():
                n_params += p.numel()
            meta = {
                "name": exp["name"],
                "encoder": vision["name"],
                "encoder_params": n_params,
                "image_size": list(image_size),
                "patch_size": list(vision["patch_size"]),
                "subject_disjoint_batches": disjoint,
                "train_manifest": data["train_manifest"],
                "n_rows": len(train_ds),
                "n_subjects": len(set(train_ds.subject_ids)),
                "rows_per_corpus": train_ds.rows_per_corpus(),
                "seed": seed,
                "learning_rate": trn["learning_rate"],
                "weight_decay": trn["weight_decay"],
                "batch_size": trn["batch_size"],
                "n_evals": n_evals,
                "eval_steps": eval_steps,
                "compute": config.get("compute", {}),
            }
            meta.update(schedule)
            write_json(os.path.join(out_dir, "run_meta.json"), meta)

    grad_clip = trn.get("grad_clip", 0.0)
    stepper = step_report(global_batch, wb["enabled"])

    # Epochs run until the step budget is spent, not for a precomputed count: the patient-disjoint
    # sampler can deliver a few windows more or fewer than its dry-run count in a given epoch, and the
    # schedule is defined in steps. (epoch, offset) are checkpointed explicitly for the same reason.
    model.train()
    t_last = time.time()
    while global_step < total_steps:
        loader = train_loader
        if train_sampler is not None:
            # the sampler's __iter__ bumps its own counter, so set it to what a fresh run would hold here
            train_sampler.epoch = epoch
        if offset > 0:
            loader = skip_first_batches(train_loader, offset * accum)
        steps_this_epoch = 0

        for batch in loader:
            with accelerator.accumulate(model):
                out = model(batch["image"], batch["text_emb"])
                loss = out["loss"]
                accelerator.backward(loss)
                grad_norm = None
                if grad_clip and accelerator.sync_gradients:
                    grad_norm = accelerator.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if accelerator.sync_gradients:
                    scheduler.step()
                    unwrapped.clamp_logit_scale()
            if not accelerator.sync_gradients:
                continue

            global_step += 1
            offset += 1
            steps_this_epoch += 1
            stepper.tick()
            if accelerator.is_main_process and stepper.due(global_step):
                stepper.emit(model=unwrapped, batch=batch, epoch=epoch, global_step=global_step, loss=loss,
                             lr=optimizer.param_groups[0]["lr"], grad_norm=grad_norm)

            due_eval = global_step in eval_steps
            due_ckpt = checkpoint_every and global_step % checkpoint_every == 0
            if not due_eval and not due_ckpt and global_step < total_steps:
                continue
            train_seconds += time.time() - t_last

            if due_eval:
                eval_idx += 1
                val_loss = validate(model, val_loader, accelerator)
                accelerator.wait_for_everyone()
                if accelerator.is_main_process:
                    print(f"[train eval {eval_idx}/{n_evals} @ step {global_step}] val_loss {val_loss:.4f}", flush=True)
                    if wb["enabled"]:
                        import wandb
                        wandb.log({"val/loss": val_loss, "eval/idx": eval_idx, "epoch": epoch}, step=global_step)
                    with open(os.path.join(out_dir, "evals.jsonl"), "a") as f:
                        f.write(json.dumps({"eval_idx": eval_idx, "global_step": global_step,
                                            "samples_seen": global_step * global_batch, "val_loss": val_loss,
                                            "train_seconds": train_seconds}) + "\n")
                    unwrapped.save_encoder(os.path.join(weights_dir, "encoder_last.pth"))
                    unwrapped.save_all(os.path.join(weights_dir, "model_last.pth"))
                    if eval_idx == n_evals:
                        unwrapped.save_encoder(os.path.join(weights_dir, "encoder_final.pth"))
                        unwrapped.save_all(os.path.join(weights_dir, "model_final.pth"))
                accelerator.wait_for_everyone()

            if resume_enabled:
                progress = {"global_step": global_step, "epoch": epoch, "offset": offset, "eval_idx": eval_idx,
                            "wandb_run_id": wandb_run_id,
                            "train_seconds": train_seconds, "n_resumes": n_resumes, "schedule": schedule}
                save_train_state(accelerator, state_dir, progress_path, progress)

            t_last = time.time()
            stepper.reset()
            if global_step >= total_steps:
                break
        train_seconds += time.time() - t_last
        t_last = time.time()
        if steps_this_epoch == 0:
            # legitimate only when a resume skipped a whole epoch (checkpoint written at its last step)
            assert offset > 0, f"epoch {epoch} yielded no optimizer steps (loader len {len(train_loader)})"
        epoch += 1
        offset = 0

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        write_json(os.path.join(out_dir, "done.json"), {
            "global_step": global_step,
            "samples_seen": global_step * global_batch,
            "train_seconds": train_seconds,
            "train_volumes_per_sec": global_step * global_batch / max(train_seconds, 1e-6),
            "n_resumes": n_resumes,
            "final_eval_idx": eval_idx,
        })
        print("[train] training complete.", flush=True)
        if wb["enabled"]:
            import wandb
            wandb.finish()
