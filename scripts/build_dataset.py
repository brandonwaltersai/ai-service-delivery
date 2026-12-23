"""Rebuild data/complaints_2026.csv.xz from CFPB's narratives archive.

Every archive must match its recorded SHA-256. The output keeps only what
training needs (complaint ID, label and narrative) and masks leftover numbers.
Usage: python -m scripts.build_dataset FOLDER [--out data/complaints_2026.csv.xz]
"""
import argparse
import hashlib
import lzma
import re
from pathlib import Path

import pandas as pd

from scripts.evaluate_archive import read_archive, select_unseen
from src.train import ROOT

SOURCE = "https://files.consumerfinance.gov/f/documents/"
ARCHIVES = {
    "CCDB_Export_15_January_2026_through_February_2026.zip":
        "437eee7adcc3e4342d1eafd8d716c4ef149e29c6a68c5ce3c379d1dc82c14b22",
    "CCDB_Export_16_March_2026.zip": "0d337dac973d1fdf874c1d9cd5909502bb29a71334543572f0b1aedcd5a58d24",
    "CCDB_Export_17_April_2026.zip": "6f2ef5624c1bd76abcf2d39f693a0571c91fc8c08edf4dd7338516a3f913b30c",
    "CCDB_Export_18_May_2026.zip": "311fe537afac63230d52f41529bb91361ce5a9844d7450866538bb0456bceade",
}
# Numbers and addresses CFPB's own redaction missed: email, phone, card, long account numbers.
RESIDUAL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+|(?<!\d)(?:\(\d{3}\)\s?|\d{3}[-. ])\d{3}[-. ]\d{4}(?!\d)"
                      r"|(?<!\d)(?:\d{4}[ -]?){3}\d{4}(?!\d)|(?<!\d)\d{9,}(?!\d)")
ORIGINAL_PATH = ROOT / "data" / "complaints_clean.csv"


def verify(path, expected):
    """Refuse an archive that differs from the one the model was tested with."""
    actual = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"{path} has SHA-256 {actual}, expected {expected}")


def build(paths, original):
    """Combine archives, excluding complaints and text in the original dataset."""
    rows = pd.concat([select_unseen(read_archive(path), original)[0] for path in paths])
    rows = rows.drop_duplicates("key")[["complaint_id", "label", "narrative"]]
    return rows.assign(narrative=rows["narrative"].str.replace(RESIDUAL, "XXXX", regex=True))


def write(frame, path):
    """Write the same bytes for the same rows."""
    Path(path).write_bytes(lzma.compress(frame.to_csv(index=False, lineterminator="\n").encode(), preset=9))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help=f"archives downloaded from {SOURCE}")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "complaints_2026.csv.xz")
    args = parser.parse_args()
    for name, digest in ARCHIVES.items():
        verify(args.folder / name, digest)
    dataset = build([args.folder / name for name in ARCHIVES], pd.read_csv(ORIGINAL_PATH))
    write(dataset, args.out)
    print(f"Wrote {len(dataset):,} rows -> {args.out}")
    print(f"SHA-256: {hashlib.sha256(args.out.read_bytes()).hexdigest()}")
