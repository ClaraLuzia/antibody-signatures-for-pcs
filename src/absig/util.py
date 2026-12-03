import sys
from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl

data_dir = Path("data")
results_dir = Path("results")


def ensure_dir(path: Path) -> Path:
    """Create directory if it doesn't exist and return the path."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def set_rc_params():
    plt.rcParams["svg.fonttype"] = "none"
    if sys.platform == "darwin":
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = ["Helvetica Neue", "Arial"]

    if sys.platform == "win32":
        plt.rcParams["font.family"] = "Calibri"
        plt.rcParams["font.sans-serif"] = ["Calibri"]

    if sys.platform == "linux":
        plt.rcParams["font.family"] = "DejaVu Sans"
        plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]


def get_peptides(df):
    meta_cols = ["is_vaccinated", "PCS"]
    peptides = [col for col in df.columns if col not in meta_cols]
    return peptides


def without_edge_peptides(df):
    edge_peptides = {
        "TRTQLPPAYTNSFTR",
        "KKSAAEASKKPRQKR",
        "QNGERSGARSKQRRP",
        "SSPDDQIGYYRRATR",
        "ASSRSSSRSRNSSRN",
    }
    new_cols = [col for col in df.columns if col not in edge_peptides]
    return df.select(new_cols)


def ensure_results() -> Path:
    """Ensure the results directory exists."""
    return ensure_dir(results_dir)


def filter_peptides_by_variance(df, top_n=50):
    meta_cols = ["is_vaccinated", "PCS"]
    peptides = [col for col in df.columns if col not in meta_cols]

    variances = df.select(
        [pl.col(peptide).var().alias(peptide) for peptide in peptides]
    )

    top_peptides = (
        variances.unpivot()
        .sort("value", descending=True)
        .head(top_n)["variable"]
        .to_list()
    )
    print(f"Top {top_n} peptides by variance: {top_peptides}")
    return df.select(meta_cols + top_peptides)
