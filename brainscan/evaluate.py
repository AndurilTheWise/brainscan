"""Final, honest evaluation on the held-out test set.

Medical metrics that matter more than accuracy:
  * Sensitivity (recall on tumors): of real tumors, how many did we catch?
    Missing a tumor (false negative) is the costly error.
  * Specificity: of healthy brains, how many did we correctly clear?
  * ROC-AUC: threshold-independent ranking quality (1.0 = perfect, 0.5 = coin flip).

Also runs a generalization check: T1C+ (contrast) tumor scans were never seen
in training. If the model detected real tumor features, it should still flag them.

Run:  python -m brainscan.evaluate
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    confusion_matrix,
    roc_auc_score,
)
from torch.utils.data import DataLoader  # noqa: E402

from brainscan import config  # noqa: E402
from brainscan.data import load_splits  # noqa: E402
from brainscan.dataset import BrainScanDataset  # noqa: E402
from brainscan.model import load_model  # noqa: E402
from brainscan.train import CHECKPOINT, HISTORY  # noqa: E402

THRESHOLD = 0.5


@torch.no_grad()
def predict(model, frame: pd.DataFrame) -> np.ndarray:
    loader = DataLoader(BrainScanDataset(frame), batch_size=config.BATCH_SIZE,
                        num_workers=config.NUM_WORKERS)
    return np.concatenate([torch.sigmoid(model(x).squeeze(1)).numpy() for x, _ in loader])


def binary_metrics(labels: np.ndarray, probs: np.ndarray) -> dict:
    preds = (probs >= THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    return {
        "n": int(len(labels)),
        "accuracy": float((preds == labels).mean()),
        "sensitivity": float(tp / (tp + fn)) if tp + fn else float("nan"),
        "specificity": float(tn / (tn + fp)) if tn + fp else float("nan"),
        "roc_auc": float(roc_auc_score(labels, probs)) if len(set(labels)) > 1 else float("nan"),
        "false_negatives": int(fn),
        "false_positives": int(fp),
    }


def save_plots(labels, probs, history) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        labels, (probs >= THRESHOLD).astype(int),
        display_labels=["Normal", "Tumor"], cmap="Blues", ax=axes[0], colorbar=False)
    axes[0].set_title("Confusion matrix (test)")
    RocCurveDisplay.from_predictions(labels, probs, ax=axes[1], name="ResNet18")
    axes[1].plot([0, 1], [0, 1], "k--", lw=0.8)
    axes[1].set_title("ROC curve (test)")
    epochs = [h["epoch"] for h in history]
    axes[2].plot(epochs, [h["train_loss"] for h in history], label="train loss")
    axes[2].plot(epochs, [h["val_loss"] for h in history], label="val loss")
    axes[2].set_xlabel("epoch")
    axes[2].set_title("Learning curves")
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(config.OUTPUT_DIR / "evaluation.png", dpi=120)


def main() -> None:
    model = load_model(CHECKPOINT)
    test = load_splits().query("split == 'test'")

    in_dist = test[test["sequence"].isin(config.TRAIN_SEQUENCES)]
    probs = predict(model, in_dist)
    labels = in_dist["label"].to_numpy()
    results = {"test_T1_T2": binary_metrics(labels, probs)}

    by_type = (in_dist.assign(pred=(probs >= THRESHOLD).astype(int))
               .groupby("tumor_type")["pred"].agg(["mean", "size"])
               .rename(columns={"mean": "flagged_as_tumor", "size": "n"}))

    contrast = test[test["sequence"] == "T1C+"]
    contrast_probs = predict(model, contrast)
    results["unseen_T1C+_tumors_detected"] = float((contrast_probs >= THRESHOLD).mean())

    print(json.dumps(results, indent=2))
    print("\nFraction flagged as tumor, per type (Normal row = false-positive rate):")
    print(by_type.round(3).to_string())

    (config.OUTPUT_DIR / "metrics.json").write_text(json.dumps(results, indent=2))
    history = json.loads(HISTORY.read_text()) if HISTORY.exists() else []
    save_plots(labels, probs, history)
    print(f"\nSaved {config.OUTPUT_DIR / 'metrics.json'} and evaluation.png")


if __name__ == "__main__":
    main()
