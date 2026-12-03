from __future__ import annotations

import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from bird_drone.data import IMAGE_SIZE, make_dataset, validate_splits
from bird_drone.metrics import classification_metrics
from bird_drone.models import create_model


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def optimizer_parameter_groups(model, model_name: str, learning_rate: float, pretrained: bool) -> list[dict]:
    """Use a smaller update for pretrained features than for the new classifier head."""
    if not pretrained or model_name == "custom_cnn":
        return [{"params": list(model.parameters()), "lr": learning_rate}]

    head_prefix = "fc." if model_name == "resnet50" else "classifier."
    head_parameters = [parameter for name, parameter in model.named_parameters() if name.startswith(head_prefix)]
    backbone_parameters = [parameter for name, parameter in model.named_parameters() if not name.startswith(head_prefix)]
    if not head_parameters or not backbone_parameters:
        raise ValueError(f"Could not separate pretrained features from the classifier head for {model_name}.")
    return [
        {"params": backbone_parameters, "lr": learning_rate * 0.01},
        {"params": head_parameters, "lr": learning_rate},
    ]


def run_epoch(model, loader, loss_fn, device, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    targets: list[int] = []
    predictions: list[int] = []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                logits = model(images)
                loss = loss_fn(logits, labels)
            if training:
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
        total_loss += float(loss.detach()) * labels.size(0)
        predictions.extend(logits.argmax(dim=1).detach().cpu().tolist())
        targets.extend(labels.detach().cpu().tolist())
    return total_loss / max(len(loader.dataset), 1), classification_metrics(targets, predictions)


def train_one(
    model_name: str,
    data_dir: str | Path,
    output_dir: str | Path,
    epochs: int = 20,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    patience: int = 6,
    workers: int = 0,
    pretrained: bool = True,
    seed: int = 42,
) -> dict:
    seed_everything(seed)
    class_names = validate_splits(data_dir)
    train_set = make_dataset(data_dir, "train", training=True)
    valid_set = make_dataset(data_dir, "valid", training=False)
    if [name.casefold() for name in train_set.classes] != class_names or [
        name.casefold() for name in valid_set.classes
    ] != class_names:
        raise ValueError("Train and validation class order must match.")

    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=pin_memory,
    )
    valid_loader = DataLoader(
        valid_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=pin_memory,
    )
    targets = np.asarray(train_set.targets)
    counts = np.bincount(targets, minlength=len(class_names)).astype(np.float32)
    weights = counts.sum() / np.maximum(counts * len(class_names), 1.0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model(model_name, len(class_names), pretrained=pretrained).to(device)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    except (AttributeError, TypeError):  # Compatibility with older supported PyTorch releases.
        scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device))
    optimizer = torch.optim.AdamW(
        optimizer_parameter_groups(model, model_name, learning_rate, pretrained),
        lr=learning_rate,
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    run_dir = Path(output_dir) / model_name
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = run_dir / "best.pt"
    history: list[dict] = []
    best_f1 = -1.0
    best_epoch = 0
    stale_epochs = 0
    started = time.perf_counter()

    for epoch in range(1, epochs + 1):
        train_loss, train_metrics = run_epoch(model, train_loader, loss_fn, device, optimizer, scaler)
        val_loss, val_metrics = run_epoch(model, valid_loader, loss_fn, device)
        scheduler.step(val_metrics["f1_macro"])
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_metrics["accuracy"],
            "train_f1_macro": train_metrics["f1_macro"],
            "val_loss": val_loss,
            "val_accuracy": val_metrics["accuracy"],
            "val_precision_macro": val_metrics["precision_macro"],
            "val_recall_macro": val_metrics["recall_macro"],
            "val_f1_macro": val_metrics["f1_macro"],
            "head_learning_rate": optimizer.param_groups[-1]["lr"],
            "backbone_learning_rate": optimizer.param_groups[1]["lr"] if len(optimizer.param_groups) > 1 else None,
        }
        history.append(row)
        print(
            f"{model_name} | epoch {epoch:02d}/{epochs} | "
            f"train loss {train_loss:.4f} | val loss {val_loss:.4f} | "
            f"val accuracy {val_metrics['accuracy']:.4f} | val macro F1 {val_metrics['f1_macro']:.4f}"
        )
        if val_metrics["f1_macro"] > best_f1:
            best_f1 = val_metrics["f1_macro"]
            best_epoch = epoch
            stale_epochs = 0
            torch.save(
                {
                    "model_name": model_name,
                    "state_dict": model.state_dict(),
                    "class_names": class_names,
                    "display_names": [name.title() for name in class_names],
                    "image_size": IMAGE_SIZE,
                    "pretrained": bool(pretrained and model_name != "custom_cnn"),
                    "best_epoch": epoch,
                    "validation_metrics": val_metrics,
                },
                checkpoint_path,
            )
        else:
            stale_epochs += 1
        if stale_epochs >= patience:
            print(f"Early stopping: validation macro F1 did not improve for {patience} epochs.")
            break

    elapsed = time.perf_counter() - started
    history_path = run_dir / "history.csv"
    with history_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    best_row = next(row for row in history if row["epoch"] == best_epoch)
    summary = {
        "model": model_name,
        "checkpoint": str(checkpoint_path.resolve().relative_to(Path(__file__).resolve().parents[2]))
        if checkpoint_path.resolve().is_relative_to(Path(__file__).resolve().parents[2])
        else str(checkpoint_path.resolve()),
        "best_epoch": best_epoch,
        "train_accuracy": best_row["train_accuracy"],
        "val_accuracy": best_row["val_accuracy"],
        "val_precision_macro": best_row["val_precision_macro"],
        "val_recall_macro": best_row["val_recall_macro"],
        "val_f1_macro": best_row["val_f1_macro"],
        "accuracy_generalization_gap": best_row["train_accuracy"] - best_row["val_accuracy"],
        "training_seconds": elapsed,
        "device": str(device),
        "mixed_precision": device.type == "cuda",
        "head_learning_rate": learning_rate,
        "backbone_learning_rate": learning_rate * 0.01 if pretrained and model_name != "custom_cnn" else learning_rate,
        "train_class_counts": {train_set.classes[i]: int(counts[i]) for i in range(len(counts))},
    }
    (run_dir / "training_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
