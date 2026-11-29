"""Central configuration: paths and hyperparameters live here so experiments are reproducible."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

# Folder names look like "Glioblastoma T1C+" or "_NORMAL T2".
NORMAL_PREFIX = "_NORMAL"
SEQUENCES = ("T1", "T1C+", "T2")

# Normal scans only exist for T1 and T2. Training on T1C+ tumors would let the
# model "cheat" by detecting contrast agent instead of tumors, so by default we
# train on T1/T2 only and use T1C+ tumors as an out-of-distribution test.
TRAIN_SEQUENCES = ("T1", "T2")

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")

SEED = 42
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15

IMAGE_SIZE = 224          # ResNet was pretrained on 224x224 images
BATCH_SIZE = 32
EPOCHS = 8
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 4

# ImageNet statistics: pretrained weights expect inputs normalized this way.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
