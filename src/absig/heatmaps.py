import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

from absig.data import load_peptide_data
from absig.util import ensure_results, get_peptides, results_dir, without_edge_peptides


def plot_control_heatmaps(df):
    peptides = get_peptides(df)

    df_vacc = df.filter(pl.col("is_vaccinated"))
    df_naive = df.filter(~pl.col("is_vaccinated"))

    heatmaps = {
        "Naive controls": df_naive,
        "Vaccinated-only controls": df_vacc,
    }

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(10, 7),
        constrained_layout=True,
    )

    axes = axes.flatten()

    for i, (ax, (title, df_hm)) in enumerate(zip(axes, heatmaps.items())):
        # Keep peptides with more than one unique value
        # separately for each group
        keep = [
            peptide
            for peptide in peptides
            if df_hm.select(pl.col(peptide).n_unique()).item() > 1
        ]

        # Ordered numeric matrix
        X = df_hm.select(keep).to_numpy()

        # Correlation matrix
        corr = np.corrcoef(X, rowvar=False)

        # Mask weak correlations
        corr[np.abs(corr) < 0.5] = np.nan

        # Heatmap
        ax.imshow(
            corr,
            cmap="viridis",
            vmin=-1,
            vmax=1,
        )

        ax.set_title(
            title,
            fontweight="bold",
            fontsize=14,
        )

        if i % 2 == 1:
            ax.tick_params(labelleft=False)

        ticks = range(0, len(keep), 2)
        labels = [keep[index] for index in ticks]

        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels(
            labels,
            rotation=90,
            fontsize=6.75,
        )
        ax.set_yticklabels(
            labels,
            fontsize=6.75,
        )

    sm = ScalarMappable(
        cmap="viridis",
        norm=Normalize(vmin=-1, vmax=1),
    )
    sm.set_array([])

    cbar = fig.colorbar(
        sm,
        ax=axes,
        shrink=0.3,
        location="bottom",
        pad=0.05,
    )
    cbar.set_label("Correlation")

    plt.savefig(
        results_dir / "heatmaps_naive_vaccinated.png",
        dpi=600,
    )

    print(f"Heatmaps saved to {results_dir / 'heatmaps_naive_vaccinated.png'}")


def plot_heatmaps(df):
    df_vacc = df.filter(pl.col("is_vaccinated"))
    df_unvacc = df.filter(~pl.col("is_vaccinated"))

    meta_cols = ["is_vaccinated", "PCS"]
    peptides = [col for col in df.columns if col not in meta_cols]

    heatmaps = {
        "Convalescent $unvaccinated$": df_unvacc.filter(~pl.col("PCS")),
        "PCS $unvaccinated$": df_unvacc.filter(pl.col("PCS")),
        "Convalescent $vaccinated$": df_vacc.filter(~pl.col("PCS")),
        "PCS $vaccinated$": df_vacc.filter(pl.col("PCS")),
    }

    fig, axes = plt.subplots(2, 2, figsize=(10, 12), constrained_layout=True)

    axes = axes.flatten()

    for i, (ax, (title, df_hm)) in enumerate(zip(axes, heatmaps.items())):
        keep = [c for c in peptides if df_hm.select(pl.col(c).n_unique()).item() > 1]

        # ordered numeric matrix
        X = df_hm.select(keep).to_numpy()

        # correlation matrix
        corr = np.corrcoef(X, rowvar=False)

        corr[np.abs(corr) < 0.5] = np.nan  # mask low correlations

        # heatmap
        ax.imshow(
            corr,
            cmap="viridis",
            vmin=-1,
            vmax=1,
        )

        ax.set_title(title, fontweight="bold", fontsize=14)

        row, col = divmod(i, 2)
        if row == 0:
            ax.tick_params(labelbottom=False)

        if col == 1:
            ax.tick_params(labelleft=False)

        ticks = range(0, len(keep), 2)
        labels = [keep[i] for i in ticks]

        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels(labels, rotation=90, fontsize=6.75)
        ax.set_yticklabels(labels, fontsize=6.75)

    sm = ScalarMappable(cmap="viridis", norm=Normalize(vmin=-1, vmax=1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes, shrink=0.4, location="bottom", pad=0.05)
    cbar.set_label("Correlation")

    plt.savefig(results_dir / "heatmaps.png", dpi=600)
    print(f"Heatmaps saved to {results_dir / 'heatmaps.png'}")


def main():
    ensure_results()
    df = load_peptide_data()
    df = without_edge_peptides(df)

    df_ctrl = df.filter(pl.col("is_control") == True).drop("is_control")
    plot_control_heatmaps(df_ctrl)

    df = df.filter(pl.col("is_control") == False).drop("is_control")
    plot_heatmaps(df)


if __name__ == "__main__":
    main()
