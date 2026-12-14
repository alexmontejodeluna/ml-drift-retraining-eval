"""Download, verify, and chronologically batch the UCI Bank Marketing dataset."""

from __future__ import annotations

import hashlib
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

UCI_BANK_URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
EXPECTED_ZIP_SHA256 = "e0bf5f5de5b846e2f18e9d90606637267d46dfa260e0f17bb12e605db5efbeb4"
EXPECTED_CSV_SHA256 = "74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8"

LEAKAGE_COLUMNS = ("duration",)
CATEGORICAL_FEATURES = (
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "day_of_week",
    "poutcome",
)
NUMERIC_FEATURES = (
    "age",
    "campaign",
    "pdays",
    "previous",
    "emp.var.rate",
    "cons.price.idx",
    "cons.conf.idx",
    "euribor3m",
    "nr.employed",
)
ALL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES

_MONTH_NUM = {
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}


@dataclass(frozen=True)
class TimeBatch:
    index: int
    label: str
    frame: pd.DataFrame


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def default_data_dir() -> Path:
    return Path.cwd() / "data"


def csv_path_in(data_dir: Path | None = None) -> Path:
    base = data_dir or default_data_dir()
    return base / "bank-additional-full.csv"


def download_bank_marketing(data_dir: Path | None = None, force: bool = False) -> Path:
    """Download UCI Bank Marketing archive, verify SHA-256, and extract bank-additional-full.csv."""
    base = Path(data_dir) if data_dir is not None else default_data_dir()
    base.mkdir(parents=True, exist_ok=True)
    target_csv = base / "bank-additional-full.csv"

    if target_csv.exists() and not force:
        digest = sha256_file(target_csv)
        if digest == EXPECTED_CSV_SHA256:
            return target_csv
        raise ValueError(
            f"Existing {target_csv} failed SHA-256 verification: got {digest}, expected {EXPECTED_CSV_SHA256}"
        )

    zip_path = base / "bank+marketing.zip"
    if not zip_path.exists() or force:
        urllib.request.urlretrieve(UCI_BANK_URL, zip_path)

    zip_sha = sha256_file(zip_path)
    if zip_sha != EXPECTED_ZIP_SHA256:
        raise ValueError(
            f"Downloaded archive failed SHA-256 verification: got {zip_sha}, expected {EXPECTED_ZIP_SHA256}"
        )

    with zipfile.ZipFile(zip_path, "r") as outer:
        nested_bytes = outer.read("bank-additional.zip")

    nested_zip = base / "bank-additional.zip"
    nested_zip.write_bytes(nested_bytes)
    with zipfile.ZipFile(nested_zip, "r") as inner:
        csv_bytes = inner.read("bank-additional/bank-additional-full.csv")
    target_csv.write_bytes(csv_bytes)

    csv_sha = sha256_file(target_csv)
    if csv_sha != EXPECTED_CSV_SHA256:
        raise ValueError(
            f"Extracted CSV failed SHA-256 verification: got {csv_sha}, expected {EXPECTED_CSV_SHA256}"
        )
    return target_csv


def load_bank_marketing(csv_path: Path | None = None) -> pd.DataFrame:
    """Load bank-additional-full.csv, drop post-call leakage (`duration`), and reconstruct year-month."""
    path = Path(csv_path) if csv_path is not None else csv_path_in()
    if not path.exists():
        # Also check nested extraction path if present from earlier step
        alt = path.parent / "raw_additional" / "bank-additional" / "bank-additional-full.csv"
        if alt.exists():
            path = alt
        else:
            raise FileNotFoundError(f"Dataset not found at {path}. Run `driftmon download` first.")

    df = pd.read_csv(path, sep=";")
    # Drop `duration` explicitly: UCI notes it is only known after a call finishes.
    for col in LEAKAGE_COLUMNS:
        if col in df.columns:
            df = df.drop(columns=[col])

    months = df["month"].map(_MONTH_NUM).to_numpy(dtype=int)
    years = np.empty(len(df), dtype=int)
    year = 2008
    prev_m = int(months[0])
    for i, m in enumerate(months):
        if m < prev_m:
            year += 1
        years[i] = year
        prev_m = int(m)

    df["year"] = years
    df["ym"] = [f"{y}-{m:02d}" for y, m in zip(years, months)]
    df["target"] = (df["y"] == "yes").astype(int)
    return df


def build_chronological_batches(df: pd.DataFrame, min_rows: int = 250) -> list[TimeBatch]:
    """Group chronologically ordered rows into calendar batches of at least `min_rows`."""
    raw_batches: list[tuple[str, pd.DataFrame]] = []
    cur_frames: list[pd.DataFrame] = []
    cur_labels: list[str] = []

    for ym, grp in df.groupby("ym", sort=True):
        cur_frames.append(grp)
        cur_labels.append(str(ym))
        if sum(len(x) for x in cur_frames) >= min_rows:
            label = f"{cur_labels[0]}..{cur_labels[-1]}" if len(cur_labels) > 1 else cur_labels[0]
            raw_batches.append((label, pd.concat(cur_frames, ignore_index=True)))
            cur_frames, cur_labels = [], []

    if cur_frames:
        prev_label, prev_df = raw_batches[-1]
        start_lbl = prev_label.split("..")[0]
        raw_batches[-1] = (
            f"{start_lbl}..{cur_labels[-1]}",
            pd.concat([prev_df, *cur_frames], ignore_index=True),
        )

    return [TimeBatch(index=i, label=lbl, frame=frame) for i, (lbl, frame) in enumerate(raw_batches)]
