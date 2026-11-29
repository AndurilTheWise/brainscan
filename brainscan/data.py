"""Turn the folder-of-folders dataset into a clean, split table.

Step 1 of any ML project: know exactly what your data is. This module
  1. parses each folder name into (tumor_type, sequence, label),
  2. removes exact duplicate images (otherwise the same image can land in
     both train and test, which inflates scores -- "data leakage"),
  3. makes a stratified train/val/test split and saves it to CSV so every
     experiment uses the identical split.

Run:  python -m brainscan.data
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from brainscan import config


@dataclass(frozen=True)
class FolderInfo:
    tumor_type: str   # e.g. "Glioblastoma" or "Normal"
    sequence: str     # "T1", "T1C+" or "T2"
    label: int        # 1 = tumor, 0 = normal


def parse_folder_name(name: str) -> FolderInfo:
    """'Glioblastoma T1C+' -> FolderInfo('Glioblastoma', 'T1C+', 1)."""
    parts = name.strip().rsplit(" ", 1)
    if len(parts) != 2 or parts[1] not in config.SEQUENCES:
        raise ValueError(f"Unexpected folder name: {name!r}")
    kind, sequence = parts
    if kind == config.NORMAL_PREFIX:
        return FolderInfo("Normal", sequence, 0)
    return FolderInfo(kind, sequence, 1)


def file_md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def scan_dataset(root: Path = config.RAW_DATA_DIR) -> pd.DataFrame:
    """One row per image file: path, tumor_type, sequence, label, md5."""
    if not root.is_dir():
        raise FileNotFoundError(f"Data folder not found: {root}")
    rows = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        info = parse_folder_name(folder.name)
        for file in sorted(folder.iterdir()):
            if file.suffix.lower() not in config.IMAGE_EXTENSIONS:
                continue
            rows.append({
                "path": file.relative_to(root).as_posix(),
                "tumor_type": info.tumor_type,
                "sequence": info.sequence,
                "label": info.label,
                "md5": file_md5(file),
            })
    return pd.DataFrame(rows)


def drop_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep one copy of each identical image.

    Returns (clean, conflicts). `conflicts` lists hashes that appear under
    *different labels* -- those images are ambiguous and are removed entirely.
    """
    labels_per_hash = df.groupby("md5")["label"].nunique()
    conflict_hashes = labels_per_hash[labels_per_hash > 1].index
    conflicts = df[df["md5"].isin(conflict_hashes)]
    clean = (
        df[~df["md5"].isin(conflict_hashes)]
        .drop_duplicates(subset="md5", keep="first")
        .reset_index(drop=True)
    )
    return clean, conflicts


def stratified_split(
    df: pd.DataFrame,
    val_fraction: float = config.VAL_FRACTION,
    test_fraction: float = config.TEST_FRACTION,
    seed: int = config.SEED,
) -> pd.DataFrame:
    """Add a 'split' column. Stratify on label+sequence so every split has the
    same mix of tumor/normal and T1/T2/T1C+."""
    strata = df["label"].astype(str) + "_" + df["sequence"]
    train_val, test = train_test_split(
        df, test_size=test_fraction, stratify=strata, random_state=seed
    )
    relative_val = val_fraction / (1 - test_fraction)
    train, val = train_test_split(
        train_val,
        test_size=relative_val,
        stratify=strata.loc[train_val.index],
        random_state=seed,
    )
    return pd.concat([
        train.assign(split="train"),
        val.assign(split="val"),
        test.assign(split="test"),
    ]).sort_index()


def build_splits(root: Path = config.RAW_DATA_DIR) -> pd.DataFrame:
    df = scan_dataset(root)
    clean, conflicts = drop_duplicates(df)
    print(f"Scanned {len(df)} images, {len(df) - len(clean)} removed as duplicates "
          f"({conflicts['md5'].nunique()} hashes had conflicting labels).")
    return stratified_split(clean)


def load_splits() -> pd.DataFrame:
    path = config.SPLITS_DIR / "splits.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing. Run: python -m brainscan.data")
    return pd.read_csv(path)


def main() -> None:
    splits = build_splits()
    config.SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    out = config.SPLITS_DIR / "splits.csv"
    splits.to_csv(out, index=False)
    print(f"Saved {out}\n")
    print(pd.crosstab([splits["sequence"], splits["label"]], splits["split"],
                      margins=True))


if __name__ == "__main__":
    main()
