# Epitope-Specific Antibody Signatures Distinguish Post-COVID Syndrome and Reflect Functional Impairment

A Python analysis package for studying antibody signatures in patients with post-COVID syndrome (PCS), built on synthetic data with real-world biological context.

## Setup

This project uses [`uv`](https://github.com/astral-sh/uv) for dependency management and script execution.

### Prerequisites

- Python 3.11+
- [`uv`](https://docs.astral.sh/uv/getting-started/installation/)

### Tested on

- macOS 14+ (Python 3.11–3.12)
- Linux (Python 3.11+)
- Windows 11 (Python 3.11+)
- No special hardware required

### Install dependencies (~30 seconds)

```bash
uv sync
```

### Generate synthetic data

The package includes tools to generate synthetic datasets that model the antibody and peptide data. Run:

```bash
uv run generate_data
```

This creates:

- `src/data/pcs_synthetic.csv` — clinical & serological data (patient IDs, antibody titers, 6MWT, Borg scale, etc.)
- `src/data/peptides_synthetic.csv` — peptide reactivity data across hundreds of synthetic samples

### Request real data

To use real patient data instead of synthetic data, place the following files in `src/data/`:

| File                   | Description                         |
| ---------------------- | ----------------------------------- |
| `pcs.csv`              | Clinical & serological patient data |
| `peptides.csv`         | Peptide reactivity data             |
| `spike_sequence.fasta` | SARS-CoV-2 spike protein sequence   |

The scripts will automatically fall back to the synthetic data if the real files are not found.

## Analysis Scripts

All scripts are executed via `uv run`. Outputs (figures and CSVs) are saved to the `results/` directory.

| Command                | Description                                                                                                                                                |
| ---------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `uv run main`          | Generates boxplots, ROC curves, forest plots, radar plots, and antibody effect-size comparisons for clinical data                                          |
| `uv run heatmaps`      | Produces correlation heatmaps of peptide reactivity (separated by vaccination status)                                                                      |
| `uv run roc`           | Trains ML classifiers (LogReg, Elastic Net, RF, SVM) to predict PCS status and generates ROC curves, surrogate decision trees, and epitope landscape plots |
| `uv run peptides`      | Analyzes peptide-level differences between PCS and convalescent groups with Mann-Whitney tests and FDR correction                                          |
| `uv run generate_data` | Generates synthetic PCS and peptide datasets                                                                                                               |

## Demo

Quickly run the full analysis pipeline on the built-in synthetic dataset:

```bash
uv run main && uv run heatmaps && uv run roc && uv run peptides
```

**Expected output:**

- `results/` directory filled with publication-quality figures (boxplots, ROC curves, forest plots, heatmaps, epitope landscapes)
- Summary CSVs with statistical results

**Run time:** ~1–2 minutes on a typical desktop laptop.

To analyse your own data, place `pcs.csv`, `peptides.csv`, and `spike_sequence.fasta` in `src/data/` and run the same commands.

## Project Structure

```
.
├── src/
│   ├── data/                        # Input CSV / FASTA data files
│   │   ├── pcs.csv                  #   real (place here) or pcs_synthetic.csv
│   │   ├── peptides.csv             #   real (place here) or peptides_synthetic.csv
│   │   └── spike_sequence.fasta     #   SARS-CoV-2 spike sequence
│   └── absig/
│       ├── main.py                  # Clinical boxplots, ROC, forest & radar plots
│       ├── heatmaps.py              # Peptide correlation heatmaps
│       ├── roc_overlap.py           # ML classifiers, epitope landscapes, trees
│       ├── peptides.py              # Peptide-level stats & visualization
│       ├── generate_data.py         # Synthetic data generator
│       ├── data.py                  # Data loading utilities
│       └── util.py                  # Shared helpers
├── results/                         # Output figures and CSVs
├── pyproject.toml
└── uv.lock
```

## License

MIT License — see `LICENSE` for details.

## Reproducibility

All quantitative results in the manuscript can be reproduced by generating the synthetic dataset and running the four analysis scripts in sequence (see Demo section above). Results are saved deterministically in the `results/` directory.

## Authors

- Michael Huttner
- Clara Magnus
