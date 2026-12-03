import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from scipy.stats import chi2_contingency, mannwhitneyu
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

from absig.data import load_pcs_data
from absig.util import ensure_results, results_dir


def boxplots(df, clusters):
    features = {
        "walk_6min_pct": "6MWT",
        "Borg": "Borg Scale",
        "PCS_symptom_count": "Number of PCS symptoms",
        "DLCo": "DLCo",
        "pCO2": "pCO2",
    }

    cluster = df["6min_walk_cluster"].to_numpy()

    plt.figure(figsize=(15, 10))

    for i, feature in enumerate(features):
        data = df[feature].to_numpy()
        not_na = ~np.isnan(data)
        x0 = data[(cluster == 0) & not_na]
        x1 = data[(cluster == 1) & not_na]

        res = mannwhitneyu(x0, x1)
        p = float(res.pvalue)

        ax = plt.subplot(2, 3, i + 1)
        colors = [c["color"] for c in clusters]

        # Boxplot
        ax.boxplot(
            [x0, x1],
            positions=[0, 1],
            patch_artist=True,
            boxprops={"fill": None},
            medianprops={"color": "black", "linewidth": 3},
            showfliers=False,
        )

        # Punkte
        ax.scatter(
            np.random.normal(0, 0.08, len(x0)), x0, color=colors[0], alpha=0.9, s=25
        )

        ax.scatter(
            np.random.normal(1, 0.08, len(x1)), x1, color=colors[1], alpha=0.9, s=25
        )

        ax.set_xticks([0, 1])
        ax.set_xticklabels([c["label"] for c in clusters])

        ax.tick_params(axis="x", labelsize=12)
        ax.tick_params(axis="y", labelsize=12)

        ax.set_title(features[feature], fontweight="bold", pad=20)

        if p < 0.0001:
            p_text = "p < 0.0001"
        else:
            p_text = f"p = {p:.4f}"

        ax.text(
            0.5,
            1.01,
            p_text,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
        )

        ax.set_ylabel(features[feature], fontsize=12)
    filename = results_dir / "boxplots.png"
    plt.tight_layout()
    plt.savefig(filename, dpi=600)
    print(f"Saved boxplots to {filename}")


def vaccination_status_by_cluster(df, clusters):
    col = "6min_walk_cluster"
    cross = (
        df.filter(pl.col(col).is_not_null())
        .group_by([col, "is_vaccinated"])
        .len()
        .pivot(values="len", index=col, on="is_vaccinated")
        .rename(
            {
                "1": "vaccinated",
                "0": "unvaccinated",
            }
        )
        .with_columns(pl.col(col).cast(pl.Utf8).replace({0: "Low", 1: "High"}))
    )
    table = cross.select(["vaccinated", "unvaccinated"]).to_numpy()
    chi2, p, _, _ = chi2_contingency(table)
    print("Chi2 test for vaccination status vs. 6min walk cluster")
    print(f"Chi2 test value: {chi2:.3f} p-value: {p:.3f}")

    _, axes = plt.subplots(1, 2, figsize=(8, 4))
    labels = [c["label"] for c in clusters]
    colors = [c["color"] for c in clusters]
    for i in [0, 1]:
        axes[i].pie(
            [cross["vaccinated"][i], cross["unvaccinated"][i]],
            labels=["Unvaccinated", "Vaccinated"],
            autopct="%1.1f%%",
            startangle=90,
            colors=[colors[0], colors[1]],
            wedgeprops={"edgecolor": "black"},
        )

        n = cross["vaccinated"][i] + cross["unvaccinated"][i]
        axes[i].set_title(f"{labels[i]} (n={n})")

    plt.suptitle(
        "Vaccination status by 6MWT cluster", fontsize=13, fontweight="bold", y=0.99
    )

    plt.figtext(0.5, 0.91, f"χ² = {chi2:.3f}, p = {p:.3f}", ha="center", fontsize=11)

    file_name = results_dir / "vaccination_status_by_cluster.png"

    plt.tight_layout()
    plt.savefig(file_name, dpi=600)
    print(f"Saved vaccination status by cluster plot to {file_name}")


def normalize_columns(df, antibodies):
    cols = list(antibodies.keys())
    scaler = StandardScaler()
    df = df.with_columns([pl.col(c).log(10).alias(f"{c}_z") for c in cols])
    z_cols = [c for c in df.columns if c.endswith("_z")]

    scaled = scaler.fit_transform(df.select(z_cols).to_numpy())
    df = df.with_columns([pl.Series(col, scaled[:, i]) for i, col in enumerate(z_cols)])
    return df


def process_antibody_data(df, antibodies):
    rows = []
    antibody_cols = list(antibodies.keys())
    antibody_labels = list(antibodies.values())
    z_cols = [f"{c}_z" for c in antibody_cols]
    rng = np.random.default_rng(seed=42)

    cluster = df["6min_walk_cluster"].to_numpy()

    for i, feature in enumerate(z_cols):
        data = df[feature].to_numpy()
        not_na = ~np.isnan(data)
        x0 = data[(cluster == 0) & not_na]
        x1 = data[(cluster == 1) & not_na]

        bootstrap = []

        for _ in range(4000):
            b1 = rng.choice(x1, size=len(x1), replace=True)
            b0 = rng.choice(x0, size=len(x0), replace=True)
            bootstrap.append(np.median(b1) - np.median(b0))

        lo = np.percentile(bootstrap, 2.5)
        hi = np.percentile(bootstrap, 97.5)

        med0 = np.median(x0)
        med1 = np.median(x1)
        stat, p = mannwhitneyu(x0, x1)
        rows.append(
            {
                "col": feature,
                "peptide": antibody_cols[i],
                "label": antibody_labels[i],
                "median_0": med0,
                "median_1": med1,
                "ci_lo": lo,
                "ci_hi": hi,
                "delta": med0 - med1,
                "u_stat": stat,
                "p_value": p,
            }
        )

    peptides = pl.DataFrame(rows)

    q_values = multipletests(peptides["p_value"].to_numpy(), method="fdr_bh")[1]
    peptides = peptides.with_columns(
        pl.Series("q_value", q_values),
    )
    return peptides


def boxplot_peptides(df, peptides, clusters):

    z_cols = peptides["col"].to_list()
    labels = peptides["label"].to_list()

    cluster = df["6min_walk_cluster"].to_numpy()

    fig_size = 4
    plt.figure(figsize=(len(z_cols) * fig_size, fig_size))

    colors = [c["color"] for c in clusters]

    for i, feature in enumerate(z_cols):
        data = df[feature].to_numpy()
        not_na = ~np.isnan(data)
        x0 = data[(cluster == 0) & not_na]
        x1 = data[(cluster == 1) & not_na]

        p = peptides["p_value"][i]
        q = peptides["q_value"][i]

        ax = plt.subplot(1, len(z_cols), i + 1)

        ax.boxplot(
            [x0, x1],
            positions=[0, 1],
            patch_artist=True,
            boxprops={"fill": None},
            medianprops={"color": "black", "linewidth": 3},
            showfliers=False,
        )

        ax.scatter(
            np.random.normal(0, 0.08, len(x0)), x0, color=colors[0], alpha=0.9, s=25
        )

        ax.scatter(
            np.random.normal(1, 0.08, len(x1)), x1, color=colors[1], alpha=0.9, s=25
        )

        ax.set_xticks([0, 1])
        ax.set_xticklabels([c["label"] for c in clusters])

        ax.set_title(f"{labels[i]}\n p={p:.3f} \n q={q:.3f}")
        ax.set_ylabel(labels[i])

    filename = results_dir / "boxplots_peptides.png"
    plt.tight_layout()
    plt.savefig(filename, dpi=600)
    print(f"Saved peptide plot boxplots to {filename}")


def radar_plots(peptides, clusters):
    colors = [c["color"] for c in clusters]

    medians_0 = peptides["median_0"].to_numpy()
    medians_1 = peptides["median_1"].to_numpy()

    m_0 = (medians_0 - medians_1) / 2
    m_1 = (medians_1 - medians_0) / 2

    m_0 = np.append(m_0, m_0[0])
    m_1 = np.append(m_1, m_1[0])

    angles = np.linspace(0, 2 * np.pi, len(medians_0) + 1)

    _ = plt.figure(figsize=(8, 8))
    ax = plt.subplot(111, polar=True)

    # low 6MWT
    ax.plot(angles, m_0, color=colors[0], linewidth=2.5, label="Low 6MWT")

    ax.fill(angles, m_0, color=colors[0], alpha=0.15)

    # high 6MWT
    ax.plot(angles, m_1, color=colors[1], linewidth=2.5, label="High 6MWT")

    ax.fill(angles, m_1, color=colors[1], alpha=0.15)

    # Null-Linie (jetzt = Mittelpunkt zwischen Gruppen!)
    theta = np.linspace(0, 2 * np.pi, 300)
    ax.plot(theta, np.zeros_like(theta), linestyle="--", color="black")

    # Labels
    ax.set_xticks(angles[:-1], labels=peptides["label"].to_list())
    for xtick, angle in zip(ax.get_xticklabels(), angles[:-1]):
        angle_deg = np.degrees(angle)

        if 90 < angle_deg < 270:
            # left half of circle
            xtick.set_horizontalalignment("right")
        else:
            # right half of circle
            xtick.set_horizontalalignment("left")

    ax.set_title("Centered antibody profiles (relative difference)", fontweight="bold")

    ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.05))

    plt.tight_layout()
    filename = results_dir / "radar_plot.png"
    plt.savefig(filename, dpi=600)
    print(f"Saved radar plot to {filename}")
    m_0 = peptides["median_0"].to_numpy()
    m_1 = peptides["median_1"].to_numpy()

    m_0 = np.append(m_0, m_0[0])
    m_1 = np.append(m_1, m_1[0])

    angles = np.linspace(0, 2 * np.pi, len(m_0))

    plt.figure(figsize=(8, 8))
    ax = plt.subplot(111, polar=True)

    # low 6MWT
    ax.plot(angles, m_0, color=colors[0], linewidth=2.5, label="Low 6MWT")

    ax.fill(angles, m_0, color=colors[0], alpha=0.15)

    # high 6MWT
    ax.plot(angles, m_1, color=colors[1], linewidth=2.5, label="High 6MWT")

    ax.fill(angles, m_1, color=colors[1], alpha=0.15)

    # Null-Linie (jetzt = Mittelpunkt zwischen Gruppen!)

    # Labels
    # rotate labels so that they are centered on the axes

    ax.set_xticks(angles[:-1], labels=peptides["label"].to_list())
    for xtick, angle in zip(ax.get_xticklabels(), angles[:-1]):
        angle_deg = np.degrees(angle)

        if 90 < angle_deg < 270:
            # left half of circle
            xtick.set_horizontalalignment("right")
        else:
            # right half of circle
            xtick.set_horizontalalignment("left")

    ax.set_title("Antibody profiles (Medians)", fontweight="bold")

    ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.1))

    plt.tight_layout()
    filename = results_dir / "radar_plot_medians.png"
    plt.savefig(filename, dpi=600)
    print(f"Saved radar plot with medians to {filename}")


def forest_plot(peptides):

    plt.figure(figsize=(6, 0.4 * len(peptides) + 2))
    plt.axvline(
        0,
        color=(200 / 255, 200 / 255, 200 / 255),
        linewidth=1.0,
    )

    color_pos = "black"  # high > low
    color_neg = (90 / 255, 90 / 255, 90 / 255)  # dunkles Grau

    peptides = peptides.sort("delta", descending=True)

    max_x = max(peptides["ci_hi"].to_numpy())
    # points
    for idx, row in enumerate(peptides.iter_rows(named=True)):
        delta = row["delta"]
        q = row["q_value"]
        p = row["p_value"]
        ci_lo = row["ci_lo"]
        ci_hi = row["ci_hi"]

        color = color_neg
        if delta > 0:
            color = color_pos

        plt.scatter(delta, idx, color=color, s=70, zorder=3)
        plt.plot([ci_lo, ci_hi], [idx, idx], color="gray", linewidth=2, zorder=2)
        plt.text(
            max_x * 1.02,
            idx,
            f"p={p:.3f}, q={q:.3f}",
            va="center",
            fontsize=9,
            ha="left",
        )

    plt.yticks(range(len(peptides)), peptides["label"].to_list(), fontsize=11)

    plt.xlabel("Δ Median (high − low 6MWT) on robust Z-score", fontsize=12)

    plt.title("Antibody effect sizes between groups", fontsize=14, fontweight="bold")

    ax = plt.gca()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    file_name = results_dir / "forest_plot.png"
    plt.savefig(file_name, dpi=600)
    print(f"Saved forest plot to {file_name}")


def roc_curves(df, peptides):
    cluster_col = "6min_walk_cluster"

    df_r = df.filter(pl.col(cluster_col).is_not_null())
    z_cols = peptides["col"].to_list()
    X = df_r[z_cols].to_numpy()

    y = df_r[cluster_col].to_numpy()

    imputer = SimpleImputer(strategy="median")  # robust to outliers
    X = imputer.fit_transform(X)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    lr = LogisticRegression()
    auc_lr = cross_val_score(lr, X, y, cv=cv, scoring="roc_auc")

    mean_auc_lr = np.mean(auc_lr)
    std_auc_lr = np.std(auc_lr)

    print("\nLogistic Regression AUC per fold:", auc_lr)
    print("Mean AUC (LR):", np.mean(auc_lr))

    rf = RandomForestClassifier(n_estimators=500, max_depth=None, random_state=42)

    auc_rf = cross_val_score(rf, X, y, cv=cv, scoring="roc_auc")

    mean_auc_rf = np.mean(auc_rf)
    std_auc_rf = np.std(auc_rf)

    print("\nRandom Forest AUC per fold:", auc_rf)
    print("Mean AUC (RF):", np.mean(auc_rf))

    y_lr = np.asarray(cross_val_predict(lr, X, y, cv=cv, method="predict_proba"))[:, 1]
    y_rf = np.asarray(cross_val_predict(rf, X, y, cv=cv, method="predict_proba"))[:, 1]

    fpr_lr, tpr_lr, _ = roc_curve(y, y_lr)
    fpr_rf, tpr_rf, _ = roc_curve(y, y_rf)

    plt.figure(figsize=(5, 5))

    plt.plot(
        fpr_lr,
        tpr_lr,
        label=f"LogReg (AUC={mean_auc_lr:.2f}±{std_auc_lr:.2f})",
        color="#CCCCCC",
    )

    plt.plot(
        fpr_rf,
        tpr_rf,
        label=f"RF (AUC={mean_auc_rf:.2f}±{std_auc_rf:.2f})",
        color="black",
    )

    plt.plot([0, 1], [0, 1], linestyle="--", color="black")

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC: 6MWT high vs low", fontweight="bold")

    plt.legend()
    plt.tight_layout()
    filename = results_dir / "roc_curves.png"
    plt.savefig(filename, dpi=600)
    print(f"Saved ROC curves to {filename}")


def main():
    ensure_results()
    df = load_pcs_data()
    clusters = [
        {"id": "low_6MWT", "label": "Low 6MWT", "color": "#9DD6BF"},
        {
            "id": "high_6MWT",
            "label": "High 6MWT",
            "color": "#1F8A80",
        },
    ]
    boxplots(df, clusters)
    vaccination_status_by_cluster(df, clusters)

    antibodies = {
        "S1_01": "S1-02",
        "S2_01": "S2-01",
        "S2_02": "S2-02",
        "equi_01": "RBD-01",
        "equi_02": "RBD-02",
        "PV_01": "S1-01",
        "S1_01_03": "S1-02-sh-linear",
        "S1_01_03_circular": "S1-02-sh-circular",
    }

    df_c = df.filter(pl.col("is_seropositive") == 1)
    df_c = normalize_columns(df_c, antibodies)
    peptides = process_antibody_data(df_c, antibodies)

    forest_plot(peptides)
    boxplot_peptides(df_c, peptides, clusters)
    radar_plots(peptides, clusters)
    roc_curves(df_c, peptides)
