"""Fine-tune ResNet18 to classify tumor vs normal.

Key ideas:
  * Class imbalance: ~4 tumor images per normal one. `pos_weight` in the loss
    makes each normal image count more, so the model can't just say "tumor".
  * Validation set picks the best epoch (by ROC-AUC); the test set is never
    touched here -- it's kept for a single honest final evaluation.

Run:  python -m brainscan.train [--epochs 8]
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader

from brainscan import config
from brainscan.data import load_splits
from brainscan.dataset import BrainScanDataset
from brainscan.model import build_model

CHECKPOINT = config.OUTPUT_DIR / "best_model.pt"
HISTORY = config.OUTPUT_DIR / "history.json"


def make_loader(frame, train: bool) -> DataLoader:
    return DataLoader(
        BrainScanDataset(frame, train=train),
        batch_size=config.BATCH_SIZE,
        shuffle=train,
        num_workers=config.NUM_WORKERS,
        persistent_workers=config.NUM_WORKERS > 0,
    )


def run_epoch(model, loader, loss_fn, optimizer=None) -> tuple[float, np.ndarray, np.ndarray]:
    """One pass over the data. Trains if an optimizer is given, else evaluates."""
    training = optimizer is not None
    model.train(training)
    total_loss, probs, labels = 0.0, [], []
    with torch.set_grad_enabled(training):
        for images, targets in loader:
            logits = model(images).squeeze(1)
            loss = loss_fn(logits, targets)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(targets)
            probs.append(torch.sigmoid(logits).detach().numpy())
            labels.append(targets.numpy())
    return total_loss / len(loader.dataset), np.concatenate(probs), np.concatenate(labels)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    args = parser.parse_args()

    torch.manual_seed(config.SEED)
    splits = load_splits()
    splits = splits[splits["sequence"].isin(config.TRAIN_SEQUENCES)]
    train_df = splits[splits["split"] == "train"]
    val_df = splits[splits["split"] == "val"]
    print(f"Train: {len(train_df)}  Val: {len(val_df)}  "
          f"(sequences {config.TRAIN_SEQUENCES})")

    n_pos = int(train_df["label"].sum())
    n_neg = len(train_df) - n_pos
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(n_neg / n_pos))

    model = build_model(pretrained=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE,
                                  weight_decay=config.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    train_loader, val_loader = make_loader(train_df, True), make_loader(val_df, False)

    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    best_auc, history = 0.0, []
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        train_loss, _, _ = run_epoch(model, train_loader, loss_fn, optimizer)
        val_loss, val_probs, val_labels = run_epoch(model, val_loader, loss_fn)
        scheduler.step()
        val_auc = roc_auc_score(val_labels, val_probs)
        val_acc = float(((val_probs > 0.5) == val_labels).mean())
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                        "val_auc": val_auc, "val_acc": val_acc})
        marker = ""
        if val_auc > best_auc:
            best_auc = val_auc
            torch.save(model.state_dict(), CHECKPOINT)
            marker = "  <- best, saved"
        print(f"Epoch {epoch}/{args.epochs}  train_loss {train_loss:.4f}  "
              f"val_loss {val_loss:.4f}  val_auc {val_auc:.4f}  val_acc {val_acc:.3f}  "
              f"({time.time() - start:.0f}s){marker}", flush=True)

    HISTORY.write_text(json.dumps(history, indent=2))
    print(f"Best val AUC {best_auc:.4f}. Model: {CHECKPOINT}")


if __name__ == "__main__":
    main()
