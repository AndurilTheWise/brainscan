import pandas as pd
import pytest
from PIL import Image

from brainscan.data import (
    drop_duplicates,
    parse_folder_name,
    scan_dataset,
    stratified_split,
)


@pytest.mark.parametrize("name, expected", [
    ("Glioblastoma T1C+", ("Glioblastoma", "T1C+", 1)),
    ("Meningioma T2", ("Meningioma", "T2", 1)),
    ("_NORMAL T1", ("Normal", "T1", 0)),
])
def test_parse_folder_name_extracts_type_sequence_label(name, expected):
    info = parse_folder_name(name)
    assert (info.tumor_type, info.sequence, info.label) == expected


def test_parse_folder_name_rejects_unknown_sequence():
    with pytest.raises(ValueError):
        parse_folder_name("Glioblastoma FLAIR")


def test_drop_duplicates_keeps_one_copy_and_removes_label_conflicts():
    df = pd.DataFrame({
        "path": ["a", "b", "c", "d", "e"],
        "md5": ["x", "x", "y", "y", "z"],
        "label": [1, 1, 1, 0, 0],
    })
    clean, conflicts = drop_duplicates(df)
    assert sorted(clean["path"]) == ["a", "e"]       # one 'x', no 'y', 'z'
    assert sorted(conflicts["path"]) == ["c", "d"]
    assert len(df) == 5                               # input not mutated


def test_stratified_split_is_disjoint_and_preserves_class_ratio():
    df = pd.DataFrame({
        "path": [f"img{i}" for i in range(200)],
        "label": [1] * 160 + [0] * 40,
        "sequence": ["T1", "T2"] * 100,
    })
    out = stratified_split(df, val_fraction=0.15, test_fraction=0.15, seed=0)
    assert len(out) == 200
    assert out["path"].is_unique
    for split in ("train", "val", "test"):
        ratio = out.loc[out["split"] == split, "label"].mean()
        assert ratio == pytest.approx(0.8, abs=0.05)


def test_stratified_split_is_reproducible():
    df = pd.DataFrame({
        "path": [f"img{i}" for i in range(100)],
        "label": [1, 0] * 50,
        "sequence": ["T1"] * 100,
    })
    a = stratified_split(df, seed=7)["split"].tolist()
    b = stratified_split(df, seed=7)["split"].tolist()
    assert a == b


def test_scan_dataset_reads_folders_and_skips_non_images(tmp_path):
    for folder in ("Glioblastoma T1", "_NORMAL T1"):
        (tmp_path / folder).mkdir()
    Image.new("RGB", (8, 8), "white").save(tmp_path / "Glioblastoma T1" / "a.jpg")
    Image.new("RGB", (8, 8), "black").save(tmp_path / "_NORMAL T1" / "b.JPG")
    (tmp_path / "_NORMAL T1" / "notes.txt").write_text("ignore me")

    df = scan_dataset(tmp_path)

    assert len(df) == 2
    assert set(df["label"]) == {0, 1}
    assert df["md5"].is_unique
