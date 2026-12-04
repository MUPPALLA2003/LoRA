import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"  

import argparse
from types import SimpleNamespace
import yaml
import numpy as np
import torch
from tqdm import tqdm
from torch.utils.data import DataLoader
from accelerate import Accelerator
from torchmetrics import Accuracy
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


def main():
    cfg, cfg_dict = load_config()
    set_seed(cfg.seed, deterministic=cfg.deterministic)

    path_to_experiment = os.path.join(cfg.working_directory, cfg.experiment_name)
    ckpt_dir = os.path.join(path_to_experiment, "checkpoints")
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
    trainloader = DataLoader(dataset["train"], batch_size=cfg.batch_size, collate_fn=collator,
                             shuffle=True, num_workers=cfg.num_workers,
                             worker_init_fn=seed_worker, generator=get_torch_generator(cfg.seed))
    testloader = DataLoader(dataset["test"], batch_size=cfg.batch_size, collate_fn=collator,
                            shuffle=False, num_workers=cfg.num_workers,
                            worker_init_fn=seed_worker, generator=get_torch_generator(cfg.seed))

    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.hf_model_name, num_labels=len(labels), ignore_mismatched_sizes=True)
    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    if cfg.use_lora:
        model = LoRAModel(model, rank=cfg.rank, lora_alpha=cfg.lora_alpha, lora_p=cfg.lora_p,
                          use_rslora=cfg.use_rslora, target_modules=cfg.target_modules,
                          exclude_modules=cfg.exclude_modules, bias=cfg.bias).to(accelerator.device)
        accelerator.print(f"Trainable: {model.lora_params:,} / {model.original_params:,}")

    logger.watch(model, log="gradients", log_freq=100)

    accuracy_fn = Accuracy(task="multiclass", num_classes=len(labels)).to(accelerator.device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=cfg.warmup_steps * accelerator.num_processes,
        num_training_steps=cfg.epochs * len(trainloader) * accelerator.num_processes)

    model, optimizer, trainloader, testloader, scheduler = accelerator.prepare(
        model, optimizer, trainloader, testloader, scheduler)

    start_epoch = load_checkpoint(accelerator, ckpt_dir) if cfg.resume else 0
    if start_epoch:
        accelerator.print(f"Resumed from epoch {start_epoch - 1}")

    torch_prof = (PyTorchProfiler(log_dir=os.path.join(path_to_experiment, "profiler"),
                                  export_mode="chrome") if cfg.use_torch_profiler else None)
    nsight = NsightProfiler(start_step=cfg.nsight_start_step, end_step=cfg.nsight_end_step,
                            enabled=cfg.use_nsight)
    global_step = start_epoch * len(trainloader)    
    run_step = 0                                    
    if torch_prof:
        torch_prof.start()

    
    for epoch in range(start_epoch, cfg.epochs):
        accelerator.print(f"Training Epoch {epoch}")
        train_loss, test_loss, train_acc, test_acc = [], [], [], []
        progress_bar = tqdm(range(len(trainloader)), disable=not accelerator.is_local_main_process)

        model.train()
        for batch in trainloader:
            nsight.step(run_step)

            with nvtx("forward"):
                pred = model(**batch)
                loss = pred["loss"]
            accuracy = accuracy_fn(pred["logits"].argmax(dim=1), batch["labels"])

            with nvtx("backward"):
                accelerator.backward(loss)
                accelerator.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)

            with nvtx("optimizer"):
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            train_loss.append(torch.mean(accelerator.gather_for_metrics(loss)).item())
            train_acc.append(torch.mean(accelerator.gather_for_metrics(accuracy)).item())
            progress_bar.update(1)
            global_step += 1
            run_step += 1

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

        model.eval()
        for batch in tqdm(testloader, disable=not accelerator.is_local_main_process):
            with torch.no_grad():
                pred = model(**batch)
            accuracy = accuracy_fn(pred["logits"].argmax(dim=1), batch["labels"])
            test_loss.append(torch.mean(accelerator.gather_for_metrics(pred["loss"])).item())
            test_acc.append(torch.mean(accelerator.gather_for_metrics(accuracy)).item())

        metrics = {"training_loss": float(np.mean(train_loss)), "testing_loss": float(np.mean(test_loss)),
                   "training_acc": float(np.mean(train_acc)), "testing_acc": float(np.mean(test_acc)),
                   "epoch": epoch}
        accelerator.print(metrics)
        logger.log(metrics, step=global_step)

        save_checkpoint(accelerator, ckpt_dir, epoch)


    nsight.stop()
    accelerator.wait_for_everyone()
    if accelerator.is_main_process and cfg.use_lora:
        base = accelerator.unwrap_model(model)
        adapter_path = os.path.join(path_to_experiment, "imdb_adapter_checkpoint.safetensors")
        base._save_model(adapter_path, merge_weights=False)
        logger.log_checkpoint(adapter_path, name="bert-lora-adapter")
        base._save_model(os.path.join(path_to_experiment, "imdb_merged_checkpoint.safetensors"),
                         merge_weights=True)        

    logger.finish()
    accelerator.end_training()


if __name__ == "__main__":
    main()