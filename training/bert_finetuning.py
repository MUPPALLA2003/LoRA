import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import argparse
import json
from types import SimpleNamespace
import yaml
import torch
import torch.nn.functional as F
from tqdm import tqdm
from torch.utils.data import DataLoader
from accelerate import Accelerator
from datasets import load_dataset
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          DataCollatorWithPadding, get_cosine_schedule_with_warmup)

from src.lora_model import LoRAModel
from utils.seed import set_seed, seed_worker, get_torch_generator
from utils.wandb_logging import WandbLogger
from utils.profiler import PyTorchProfiler
from utils.nsight_profiler import NsightProfiler, nvtx
from utils.checkpointing import save_checkpoint, load_checkpoint

import warnings
warnings.filterwarnings("ignore")


def load_config():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/bert_config.yaml")
    parser.add_argument("--set", nargs="*", default=[],
                        help="override values, e.g. --set epochs=1 rank=16")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    for item in args.set:
        key, value = item.split("=", 1)
        cfg[key] = yaml.safe_load(value)

    cfg["learning_rate"] = float(cfg["learning_rate"])
    cfg["weight_decay"] = float(cfg["weight_decay"])
    return SimpleNamespace(**cfg), cfg


def load_base_model(cfg, num_labels):
    # Re-seeding before every load gives the raw and the LoRA model the same classifier init.
    set_seed(cfg.seed, deterministic=cfg.deterministic)
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.hf_model_name, num_labels=num_labels, ignore_mismatched_sizes=True)
    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model


@torch.no_grad()
def evaluate(model, loader, accelerator, desc="eval"):
    model.eval()
    losses, correct = [], []
    for batch in tqdm(loader, desc=desc, leave=False, disable=not accelerator.is_local_main_process):
        labels = batch.pop("labels")
        with accelerator.autocast():
            logits = model(**batch)["logits"]
        ce = F.cross_entropy(logits.float(), labels, reduction="none")
        ce, ok = accelerator.gather_for_metrics((ce, logits.argmax(dim=-1) == labels))
        losses.append(ce)
        correct.append(ok)
    model.train()
    return {"loss": torch.cat(losses).mean().item(), "acc": torch.cat(correct).float().mean().item()}


def main():
    cfg, cfg_dict = load_config()
    set_seed(cfg.seed, deterministic=cfg.deterministic)

    path_to_experiment = os.path.join(cfg.working_directory, cfg.experiment_name)
    ckpt_dir = os.path.join(path_to_experiment,"checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    accelerator = Accelerator(project_dir=path_to_experiment, mixed_precision=cfg.mixed_precision)

    logger = WandbLogger(project=cfg.experiment_name, run_name=cfg.wandb_run_name, config=cfg_dict,
                         mode=cfg.wandb_mode, enabled=cfg.log_wandb and accelerator.is_main_process)

    dataset = load_dataset(cfg.hf_dataset)
    labels = dataset["train"].features["label"].names
    tokenizer = AutoTokenizer.from_pretrained(cfg.hf_model_name)

    def preprocess(examples):
        return tokenizer(examples["text"], truncation=True, max_length=cfg.max_length)

    with accelerator.main_process_first():
        dataset = dataset.map(preprocess, batched=True, remove_columns="text")

    collator = DataCollatorWithPadding(tokenizer=tokenizer, padding=True)

    def make_loader(split, shuffle):
        return DataLoader(split, batch_size=cfg.batch_size, collate_fn=collator, shuffle=shuffle,
                          num_workers=cfg.num_workers, worker_init_fn=seed_worker,
                          generator=get_torch_generator(cfg.seed))

    # IMDB test is sorted by label, so take a seeded random subset, not the first N rows.
    eval_subset = dataset["test"].shuffle(seed=cfg.seed).select(range(cfg.eval_subset_size))
    trainloader = make_loader(dataset["train"], shuffle=True)
    # Prepared now so the baseline can run before the train loader/model are prepared.
    testloader, evalloader = accelerator.prepare(make_loader(dataset["test"], False),
                                                 make_loader(eval_subset, False))

    # 1) Baseline: raw pretrained weights, full test set.
    raw = load_base_model(cfg, len(labels)).to(accelerator.device)
    baseline_fp = evaluate(raw, testloader, accelerator, desc="baseline raw (fp)")
    del raw
    torch.cuda.empty_cache()

    model = load_base_model(cfg, len(labels))
    model = LoRAModel(model, rank=cfg.rank, lora_alpha=cfg.lora_alpha, lora_p=cfg.lora_p,
                      use_rslora=cfg.use_rslora, target_modules=cfg.target_modules,
                      exclude_modules=cfg.exclude_modules, bias=cfg.bias).to(accelerator.device)

    accelerator.print(f"Trainable: {model.lora_params:,} / {model.original_params:,}")
    accelerator.print(f"baseline raw fp: {baseline_fp}")

    logger.watch(model, log="gradients", log_freq=100)

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=cfg.warmup_steps * accelerator.num_processes,
        num_training_steps=cfg.epochs * len(trainloader) * accelerator.num_processes)

    model, optimizer, trainloader, scheduler = accelerator.prepare(model, optimizer, trainloader, scheduler)

    start_epoch = load_checkpoint(accelerator, ckpt_dir) if cfg.resume else 0
    if start_epoch:
        accelerator.print(f"Resumed from epoch {start_epoch - 1}")
    else:
        logger.log({"baseline_fp/test_loss": baseline_fp["loss"],
                    "baseline_fp/test_acc": baseline_fp["acc"]}, step=0)

    torch_prof = (PyTorchProfiler(log_dir=os.path.join(path_to_experiment,"profiler"),
                                  export_mode="chrome") if cfg.use_torch_profiler else None)
    nsight = NsightProfiler(start_step=cfg.nsight_start_step, end_step=cfg.nsight_end_step,
                            enabled=cfg.use_nsight)

    global_step = start_epoch * len(trainloader)
    run_step = 0
    if torch_prof:
        torch_prof.start()

    train_curve, eval_curve, epoch_metrics = [], [], []

    # 2) Train: train loss every `log_every` steps, subset validation every `eval_every` steps,
    #    full test set at the end of each epoch.
    for epoch in range(start_epoch, cfg.epochs):
        accelerator.print(f"Training Epoch {epoch}")
        window = []  # per-step losses since the last log point
        progress_bar = tqdm(trainloader, disable=not accelerator.is_local_main_process)

        model.train()
        for batch in progress_bar:
            nsight.step(run_step)

            with nvtx("forward"):
                loss = model(**batch)["loss"]

            with nvtx("backward"):
                accelerator.backward(loss)
                accelerator.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)

            with nvtx("optimizer"):
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            window.append(loss.detach())
            global_step += 1
            run_step += 1

            if global_step % cfg.log_every == 0:
                train_loss = accelerator.reduce(torch.stack(window).mean(), "mean").item()
                window.clear()
                lr = scheduler.get_last_lr()[0]
                train_curve.append({"step": global_step, "train_loss": train_loss, "lr": lr})
                logger.log({"train/loss": train_loss, "train/lr": lr}, step=global_step)
                progress_bar.set_postfix(loss=f"{train_loss:.4f}")

            if global_step % cfg.eval_every == 0:
                m = evaluate(model, evalloader, accelerator, desc="eval subset")
                eval_curve.append({"step": global_step, "eval_loss": m["loss"], "eval_acc": m["acc"]})
                logger.log({"eval/loss": m["loss"], "eval/acc": m["acc"]}, step=global_step)

            if torch_prof:
                torch_prof.step()
                if run_step >= 6:
                    break

        if torch_prof:
            torch_prof.stop()
            torch_prof.summary()
            torch_prof.export_chrome_trace(os.path.join(path_to_experiment, "trace.json"))
            nsight.stop()
            logger.finish()
            return

        m = evaluate(model, testloader, accelerator, desc="full test")
        epoch_metrics.append({"epoch": epoch, "step": global_step, "test_loss": m["loss"], "test_acc": m["acc"]})
        accelerator.print(epoch_metrics[-1])
        logger.log({"test/loss": m["loss"], "test/acc": m["acc"], "epoch": epoch}, step=global_step)

        save_checkpoint(accelerator, ckpt_dir, epoch)

    nsight.stop()
    accelerator.wait_for_everyone()

    # 3) Save adapter + merged weights, then evaluate the merged model.
    merged_metrics = None
    if accelerator.is_main_process and cfg.use_lora:
        base = accelerator.unwrap_model(model)
        adapter_path = os.path.join(path_to_experiment, "imdb_lora_adapter_checkpoint.safetensors")
        base._save_model(adapter_path, merge_weights=False)
        logger.log_checkpoint(adapter_path, name="bert-lora-adapter")
        base._save_model(os.path.join(path_to_experiment, "imdb_merged_lora_checkpoint.safetensors"),
                         merge_weights=True)
        if cfg.eval_merged and accelerator.num_processes == 1:
            merged_metrics = evaluate(base, testloader, accelerator, desc="merged model")

        results = {"baseline_raw_fp": baseline_fp,
                   "finetuned_lora": epoch_metrics[-1] if epoch_metrics else None, "merged": merged_metrics,
                   "epochs": epoch_metrics, "train_curve": train_curve, "eval_curve": eval_curve}
        with open(os.path.join(path_to_experiment, "metrics.json"), "w") as f:
            json.dump(results, f, indent=2)
        print(json.dumps({k: results[k] for k in ("baseline_raw_fp", "finetuned_lora", "merged")}, indent=2))

    logger.finish()
    accelerator.end_training()


if __name__ == "__main__":

    main()