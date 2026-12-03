from pathlib import Path

import polars as pl


def load_pcs_data():
    file_path = Path("data") / "pcs.csv"

    if not file_path.exists():
        print(f"File {file_path} does not exist. Using synthetic data instead.")
        file_path = Path("data") / "pcs_synthetic.csv"

    pcs_data = pl.read_csv(file_path)
    return pcs_data


def load_peptide_data():
    file_path = Path("data") / "peptides.csv"

    if not file_path.exists():
        print(f"File {file_path} does not exist. Using synthetic data instead.")
        file_path = Path("data") / "peptides_synthetic.csv"

    peptide_data = pl.read_csv(file_path)
    return peptide_data


def load_sequence():
    file_path = Path("data") / "spike_sequence.fasta"
    with open(file_path, "r") as f:
        lines = f.readlines()
    sequence = "".join(line.strip() for line in lines if not line.startswith(">"))
    return sequence
