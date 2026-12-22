from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader

from src.model.architecture import build_model, pick_device, transfer_backbone
from src.model.dataset import (
    LeafCsvDataset,
    build_transforms,
    class_names_from_config,
    class_to_index,
)
from src.paths import (
    PROJECT_ROOT,
    SPLITS_DIR,
    STAGE4_CHECKPOINT,
    STAGE4_REPORTS_DIR,
    ensure_dirs,
    load_dataset_config,
    load_train_config,
    relative_to_root,
    resolve_data_paths,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def class_weights(train_csv: Path, names: list[str], device: torch.device) -> torch.Tensor:
    counts = pd.read_csv(train_csv)["class_name"].value_counts()
    total = int(counts.sum())
    n_classes = len(names)
    values = [total / (n_classes * int(counts.get(name, 1))) for name in names]
    return torch.tensor(values, dtype=torch.float32, device=device)


def build_optimizer(model: nn.Module, config: dict) -> torch.optim.Optimizer:
    head_lr = float(config["learning_rate"])
    decay = float(config["weight_decay"])
    backbone_lr = config.get("backbone_learning_rate")
    features = getattr(model, "features", None)
    backbone_trainable = features is not None and any(p.requires_grad for p in features.parameters())
    if backbone_lr is None or not backbone_trainable:
        return torch.optim.Adam(
            (p for p in model.parameters() if p.requires_grad),
            lr=head_lr,
            weight_decay=decay,
        )
    head = [p for name, p in model.named_parameters() if p.requires_grad and not name.startswith("features.")]
    backbone = [p for p in features.parameters() if p.requires_grad]
    return torch.optim.Adam(
        [
            {"params": backbone, "lr": float(backbone_lr)},
            {"params": head, "lr": head_lr},
        ],
        weight_decay=decay,
    )


def run_epoch(model, loader, criterion, optimizer, device, n_classes: int) -> tuple[float, float, float]:
    train = optimizer is not None
    model.train(train)
    total_loss = 0.0
    correct = 0
    seen = 0
    true_labels: list[int] = []
    pred_labels: list[int] = []
    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for inputs, labels in loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            if train:
                optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = criterion(logits, labels)
            if train:
                loss.backward()
                optimizer.step()
            total_loss += float(loss.item()) * labels.size(0)
            predicted = logits.argmax(dim=1)
            correct += int((predicted == labels).sum().item())
            seen += labels.size(0)
            true_labels.extend(int(value) for value in labels.detach().cpu().tolist())
            pred_labels.extend(int(value) for value in predicted.detach().cpu().tolist())
    macro_f1 = float(
        f1_score(true_labels, pred_labels, labels=list(range(n_classes)), average="macro", zero_division=0)
    )
    return total_loss / max(seen, 1), correct / max(seen, 1), macro_f1


def save_curves(history: list[dict], path: Path) -> None:
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="train")
    axes[0].plot(epochs, [row["val_loss"] for row in history], label="val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("epoch")
    axes[0].legend()
    axes[1].plot(epochs, [row["train_acc"] for row in history], label="train")
    axes[1].plot(epochs, [row["val_acc"] for row in history], label="val")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("epoch")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Обучить первую модель классификации.")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--dataset-config", type=Path, default=None)
    parser.add_argument("--splits-dir", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--reports-dir", type=Path, default=None)
    parser.add_argument("--init-from", type=Path, default=None)
    args = parser.parse_args(argv)

    ensure_dirs()
    dataset_config = load_dataset_config(args.dataset_config)
    train_config = load_train_config(args.config)
    data_paths = resolve_data_paths(dataset_config)
    splits_dir = args.splits_dir or (data_paths["splits_dir"] if args.dataset_config else SPLITS_DIR)
    checkpoint_value = args.checkpoint or train_config.get("checkpoint")
    checkpoint_path = (
        Path(checkpoint_value)
        if checkpoint_value
        else STAGE4_CHECKPOINT
    )
    if not checkpoint_path.is_absolute():
        checkpoint_path = PROJECT_ROOT / checkpoint_path
    reports_dir = args.reports_dir or (
        data_paths["reports_dir"] if args.dataset_config else STAGE4_REPORTS_DIR
    )
    names = class_names_from_config(dataset_config)
    mapping = class_to_index(names)
    seed = int(train_config["seed"])
    set_seed(seed)

    device = pick_device()
    print(f"Устройство: {device}")
    print(f"Архитектура: {train_config['architecture']}, freeze_backbone={train_config['freeze_backbone']}")
    print(f"Классы: {names}")

    train_set = LeafCsvDataset(
        splits_dir / "train.csv",
        PROJECT_ROOT,
        mapping,
        build_transforms(train_config, train=True),
    )
    val_set = LeafCsvDataset(
        splits_dir / "val.csv",
        PROJECT_ROOT,
        mapping,
        build_transforms(train_config, train=False),
    )
    train_loader = DataLoader(
        train_set,
        batch_size=int(train_config["batch_size"]),
        shuffle=True,
        num_workers=int(train_config["num_workers"]),
    )
    val_loader = DataLoader(
        val_set,
        batch_size=int(train_config["batch_size"]),
        shuffle=False,
        num_workers=int(train_config["num_workers"]),
    )

    model = build_model(
        len(names),
        pretrained=bool(train_config["pretrained"]),
        freeze_backbone=bool(train_config["freeze_backbone"]),
        architecture=str(train_config.get("architecture", "mobilenet_v3_small")),
    ).to(device)
    unfreeze_n = int(train_config.get("unfreeze_last_blocks", 0))
    if unfreeze_n > 0 and getattr(model, "features", None) is not None:
        blocks = list(model.features)
        for block in blocks[-unfreeze_n:]:
            for param in block.parameters():
                param.requires_grad = True
        print(f"Разморожены последние блоки backbone: {unfreeze_n} из {len(blocks)}")
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Параметров: {total}, обучаемых: {trainable}")

    init_from = args.init_from or train_config.get("init_from")
    if init_from:
        init_path = Path(init_from)
        if not init_path.is_absolute():
            init_path = PROJECT_ROOT / init_path
        transferred = transfer_backbone(model, init_path)
        print(f"Перенесён backbone из {relative_to_root(init_path)}: слоёв {transferred}")

    smoothing = float(train_config.get("label_smoothing", 0.0))
    if train_config["use_class_weights"]:
        weights = class_weights(splits_dir / "train.csv", names, device)
        print(f"Веса классов: {dict(zip(names, [round(float(w), 3) for w in weights]))}")
        criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=smoothing)
    else:
        criterion = nn.CrossEntropyLoss(label_smoothing=smoothing)

    optimizer = build_optimizer(model, train_config)
    selection = str(train_config.get("selection_metric", "val_accuracy"))
    print(f"Выбор чекпоинта: {selection}")
    if train_config.get("backbone_learning_rate") is not None:
        print(f"Learning rate головы: {train_config['learning_rate']}, backbone: {train_config['backbone_learning_rate']}")

    history: list[dict] = []
    best_score = -1.0
    best_acc = -1.0
    best_f1 = -1.0
    best_state = None
    best_epoch = 0
    patience = int(train_config["early_stopping_patience"])
    stale = 0
    n_classes = len(names)

    epochs = int(train_config["epochs"])
    for epoch in range(1, epochs + 1):
        train_loss, train_acc, train_f1 = run_epoch(model, train_loader, criterion, optimizer, device, n_classes)
        val_loss, val_acc, val_f1 = run_epoch(model, val_loader, criterion, None, device, n_classes)
        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "train_acc": round(train_acc, 4),
            "train_macro_f1": round(train_f1, 4),
            "val_loss": round(val_loss, 4),
            "val_acc": round(val_acc, 4),
            "val_macro_f1": round(val_f1, 4),
        }
        history.append(row)
        print(
            f"Эпоха {epoch:02d}/{epochs}  "
            f"train loss={train_loss:.3f} acc={train_acc:.3f} f1={train_f1:.3f}  "
            f"val loss={val_loss:.3f} acc={val_acc:.3f} f1={val_f1:.3f}"
        )
        score = val_f1 if selection == "val_macro_f1" else val_acc
        if score > best_score:
            best_score = score
            best_acc = val_acc
            best_f1 = val_f1
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                print(
                    f"Ранняя остановка на эпохе {epoch}, лучшая {selection}={best_score:.3f} (эпоха {best_epoch})"
                )
                break

    if best_state is None:
        print("Обучение не сохранило ни одного чекпоинта.")
        return 1

    checkpoint = {
        "model_state": best_state,
        "class_names": names,
        "labels": dataset_config["classes"],
        "crop": dataset_config.get("crop", "wheat"),
        "config": train_config,
        "best_val_accuracy": best_acc,
        "best_val_macro_f1": best_f1,
        "selection_metric": selection,
        "best_epoch": best_epoch,
        "history": history,
        "architecture": train_config["architecture"],
    }
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, checkpoint_path)

    reports_dir.mkdir(parents=True, exist_ok=True)
    curves = reports_dir / "train_curves.png"
    save_curves(history, curves)
    summary = {
        "architecture": train_config["architecture"],
        "freeze_backbone": train_config["freeze_backbone"],
        "pretrained": train_config["pretrained"],
        "device": str(device),
        "crop": dataset_config.get("crop", "wheat"),
        "classes": names,
        "train_size": len(train_set),
        "val_size": len(val_set),
        "trainable_parameters": trainable,
        "total_parameters": total,
        "best_epoch": best_epoch,
        "selection_metric": selection,
        "best_val_accuracy": round(best_acc, 4),
        "best_val_macro_f1": round(best_f1, 4),
        "epochs_ran": len(history),
        "checkpoint": relative_to_root(checkpoint_path),
        "init_from": str(init_from) if init_from else None,
        "history": history,
    }
    (reports_dir / "train_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"\nЛучшая val accuracy: {best_acc:.3f} (эпоха {best_epoch})")
    print(f"Веса: {relative_to_root(checkpoint_path)}")
    print(f"Сводка: {relative_to_root(reports_dir / 'train_summary.json')}")
    print(f"Графики: {relative_to_root(curves)}")
    print("Тестовая выборка на этом этапе не использовалась.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
