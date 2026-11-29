# Brain MRI Tumor Detection

A deep learning model that looks at a brain MRI slice and says **tumor** or **normal**.
Built with PyTorch using transfer learning (ResNet18 pretrained on ImageNet), trained on CPU.

> ⚠️ Educational project. Not a medical device and not for clinical use.

## Results

_Filled in after training — see `outputs/metrics.json` and `outputs/evaluation.png`._

## Dataset

[Brain Tumor MRI Images, 44 Classes (Kaggle)](https://www.kaggle.com/datasets/fernando2rad/brain-tumor-mri-images-44c):
4,479 MRI slices, 15 tumor types plus normal, in three MRI sequences:

| Sequence | What it is | Tumor | Normal |
|---|---|---|---|
| T1 | Standard T1-weighted | ✔ | ✔ |
| T1C+ | T1 with contrast agent injected | ✔ | ✘ |
| T2 | T2-weighted | ✔ | ✔ |

The images are not included in this repo. Download the dataset and put the 44 class folders in `data/raw/`.

## Quickstart

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

python -m pytest                  # run unit tests
python -m brainscan.data          # 1. scan folders, dedupe, split  -> data/splits/splits.csv
python -m brainscan.train         # 2. fine-tune ResNet18          -> outputs/best_model.pt
python -m brainscan.evaluate      # 3. test-set metrics + plots    -> outputs/
```

## How it works: the ML workflow, step by step

### 1. Understand the data before touching a model
Counting images per folder showed two things that shape everything else:

- **Class imbalance**: 3,957 tumor vs 522 normal images. A model that always answers "tumor"
  gets ~88% accuracy while being useless, so accuracy alone is a misleading metric.
- **A shortcut trap**: normal brains exist only as T1 and T2. If we trained on T1C+ too, every
  contrast-enhanced image would be a tumor. The model could learn *"contrast agent ⇒ tumor"*
  instead of learning what a tumor looks like. Models love shortcuts like this.

**Decision:** train on T1 and T2 only. Then use T1C+ tumor scans, which the model never saw,
as an out-of-distribution test of whether it learned real tumor features.

### 2. Clean and split the data (`brainscan/data.py`)
- **Deduplication**: 36 images were byte-identical copies. If a copy sits in both train and
  test, the model is graded on an image it memorized (*data leakage*). We hash every file (MD5)
  and keep one copy.
- **Train / validation / test split (70 / 15 / 15)**:
  - *train*: the model learns from these.
  - *validation*: used during training to choose the best epoch.
  - *test*: looked at **once**, at the very end, for an honest score.
- **Stratification** keeps the same tumor/normal and T1/T2/T1C+ mix in every split.
- The split is saved to CSV so every experiment uses identical data.

> **Limitation:** the dataset has no patient IDs, so slices from one patient could end up in
> both train and test. Real medical ML splits *by patient*. Expect scores here to be somewhat
> optimistic.

### 3. Feed images to PyTorch (`brainscan/dataset.py`)
- Resize to 224×224 (the size ResNet was trained on), convert grayscale → 3-channel RGB,
  normalize with ImageNet mean/std.
- **Data augmentation** (training only): random flips, ±10° rotation, brightness/contrast
  jitter. Each epoch the model sees slightly different versions of each scan, which reduces
  overfitting.

### 4. Transfer learning (`brainscan/model.py`)
Training a CNN from scratch needs far more than 3k images. Instead we start from **ResNet18
pretrained on ImageNet**: its layers already detect edges, textures and shapes. We replace the
final 1000-class layer with a single output (the tumor logit) and **fine-tune** all layers.

### 5. Training (`brainscan/train.py`)
- **Loss**: `BCEWithLogitsLoss` (binary cross-entropy) with `pos_weight = n_normal / n_tumor`,
  so the minority normal class matters as much as the majority class.
- **Optimizer**: AdamW with cosine learning-rate decay.
- After each epoch we compute validation ROC-AUC and keep the best checkpoint.
  Watching train loss vs val loss shows overfitting: if train loss keeps falling while val
  loss rises, the model is memorizing.

### 6. Evaluation (`brainscan/evaluate.py`)
In medicine the two kinds of error cost different amounts:

| Metric | Question it answers |
|---|---|
| **Sensitivity** (recall) | Of the real tumors, how many did we catch? Misses are dangerous. |
| **Specificity** | Of the healthy brains, how many did we correctly clear? |
| **ROC-AUC** | How well does the model rank tumors above normals, across all thresholds? |

We also report the detection rate per tumor type and the generalization rate on unseen T1C+ scans.

## Project structure

```
brainscan/
  config.py     paths and hyperparameters
  data.py       folder parsing, deduplication, stratified split
  dataset.py    PyTorch Dataset and augmentations
  model.py      ResNet18 with a binary head
  train.py      training loop
  evaluate.py   test metrics, plots, generalization check
tests/          unit tests for the data pipeline
data/splits/    the fixed train/val/test split (CSV)
outputs/        metrics.json and evaluation.png (model weights are git-ignored)
```

## Ideas for next steps
- **Grad-CAM** heatmaps to check *where* the model looks (is it the tumor, or the skull?).
- **Multi-class**: predict which of the 15 tumor types it is.
- Tune the decision threshold for higher sensitivity.
- Try a bigger backbone (EfficientNet, ConvNeXt) on a GPU (Google Colab is free).
