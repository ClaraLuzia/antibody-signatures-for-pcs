import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from scipy.stats import mannwhitneyu
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, auc, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, plot_tree
from statsmodels.stats.multitest import multipletests

from absig.data import load_peptide_data, load_sequence
from absig.util import (
    ensure_results,
    filter_peptides_by_variance,
    get_peptides,
    results_dir,
    set_rc_params,
    without_edge_peptides,
)


def process_peptides(df, spike_sequence):
    peptides = get_peptides(df)
    rows = []
    last_idx = 0
    for peptide in peptides:
        # get index of p in spike sequence
        idx = spike_sequence.find(peptide)
        if idx == -1:
            print(f"Peptide {peptide} not found in spike sequence")

        pcs = df.filter(pl.col("PCS")).select(pl.col(peptide)).to_numpy().flatten()
        mean_pcs = np.mean(pcs)
        sd_pcs = np.std(pcs, ddof=1)

        cov = df.filter(~pl.col("PCS")).select(pl.col(peptide)).to_numpy().flatten()
        mean_cov = np.mean(cov)
        sd_cov = np.std(cov, ddof=1)

        _, p = mannwhitneyu(pcs, cov, alternative="two-sided")

        rows.append(
            {
                "peptide": peptide,
                "start": idx,
                "end": idx + len(peptide),
                "mid": idx + len(peptide) // 2,
                "mean_pcs": mean_pcs,
                "mean_cov": mean_cov,
                "sd_pcs": sd_pcs,
                "sd_cov": sd_cov,
                "p_value": p,
                "gap": idx - last_idx,
            }
        )
        last_idx = idx + len(peptide)
    peptide_df = pl.DataFrame(rows)
    pvals = peptide_df["p_value"].to_numpy()
    _, qvals, _, _ = multipletests(pvals, method="fdr_bh")

    peptide_df = peptide_df.with_columns(
        pl.Series("q_value", qvals),
    )
    return peptide_df


def plot_epitope_overlap(df, use_vaccinated, gaps=False):
    colors = {
        "pcs": "#8f8eef",
        "cov": "#a0a0a0",
    }
    if use_vaccinated:
        colors = {
            "pcs": "#0204AC",
            "cov": "#5C606D",
        }

    pdf = df.sort("start")

    x_raw = pdf["mid"].to_numpy()
    if gaps:
        min_gap = 10
        x = [x_raw[0]]
        for xi in x_raw[1:]:
            if np.isnan(xi):
                x.append(np.nan)
            else:
                x.append(max(xi, x[-1] + min_gap))

        x = np.array(x)
    else:
        x = np.array(range(len(pdf)))

    x_min, x_max = x.min(), x.max()
    seqs = pdf["peptide"].to_list()
    mean_pcs = pdf["mean_pcs"].to_numpy()
    mean_cov = pdf["mean_cov"].to_numpy()
    sd_pcs = pdf["sd_pcs"].to_numpy()
    sd_cov = pdf["sd_cov"].to_numpy()
    q_values = pdf["q_value"].to_numpy()
    p_values = pdf["p_value"].to_numpy()
    is_significant_p = p_values < 0.05
    is_significant_q = q_values < 0.05
    dotted = pdf["gap"] > 10

    _, ax = plt.subplots(figsize=(14, 5))
    ax.set_ylim(
        -0.1, max(mean_pcs.max() + sd_pcs.max(), mean_cov.max() + sd_cov.max()) * 1.2
    )

    for i in range(1, len(x)):
        ls = ":" if dotted[i] else "-"

        alpha = 0.35
        ax.plot(
            x[i - 1 : i + 1],
            mean_pcs[i - 1 : i + 1],
            color=colors["pcs"],
            linestyle=ls,
            marker=".",
        )

        ax.plot(
            x[i - 1 : i + 1],
            mean_cov[i - 1 : i + 1],
            color=colors["cov"],
            linestyle=ls,
            marker=".",
        )
        if dotted[i] and gaps:
            ax.bar(
                x[i],
                height=2 * sd_pcs[i],
                bottom=mean_pcs[i] - sd_pcs[i],
                width=3,
                color=colors["pcs"],
                alpha=alpha,
                linewidth=0,
            )
            ax.bar(
                x[i],
                height=2 * sd_cov[i],
                bottom=mean_cov[i] - sd_cov[i],
                width=3,
                color=colors["cov"],
                alpha=alpha,
                linewidth=0,
            )
        else:
            ax.fill_between(
                x[i - 1 : i + 1],
                np.clip(mean_pcs[i - 1 : i + 1] - sd_pcs[i - 1 : i + 1], 0, None),
                mean_pcs[i - 1 : i + 1] + sd_pcs[i - 1 : i + 1],
                color=colors["pcs"],
                alpha=alpha,
                linewidth=0,
            )
            ax.fill_between(
                x[i - 1 : i + 1],
                np.clip(mean_cov[i - 1 : i + 1] - sd_cov[i - 1 : i + 1], 0, None),
                mean_cov[i - 1 : i + 1] + sd_cov[i - 1 : i + 1],
                color=colors["cov"],
                alpha=alpha,
                linewidth=0,
            )

    label = f"{'vaccinated' if use_vaccinated else 'unvaccinated'}"
    ax.plot([], [], color=colors["pcs"], label=f"PCS ${label}$")
    ax.plot([], [], color=colors["cov"], label=f"Convalescent ${label}$")

    # --- SD shading ---

    width = 1 if gaps else 0.1
    offset = 5 if gaps else 0.5
    ax.set_ylim(0, 6)

    step = 10
    ax.set_xticks(x[::step])
    ax.set_xticklabels(x_raw[::step], fontsize=6)

    ax.bar(
        x[is_significant_q],
        height=ax.get_ylim()[1] - ax.get_ylim()[0],
        bottom=ax.get_ylim()[0],
        width=width,
        color="black",
        alpha=0.8,
    )
    ax.bar(
        x[is_significant_p & ~is_significant_q],
        height=ax.get_ylim()[1] - ax.get_ylim()[0],
        bottom=ax.get_ylim()[0],
        width=width,
        color="black",
        alpha=0.6,
    )
    # plot the q-values
    for xi, q in zip(x, q_values):
        if q < 0.05:
            ax.text(
                xi - offset,  # push right of bar
                ax.get_ylim()[1],
                f"q={q:.3f}",
                rotation=90,
                fontsize=6.5,
                ha="center",
                va="top",
                color="black",
                clip_on=False,
            )
    for xi, p in zip(x, p_values):
        if p < 0.05:
            ax.text(
                xi - offset,  # push right of bar
                ax.get_ylim()[1] * 0.85,
                f"p={p:.3f}",
                rotation=90,
                fontsize=6.5,
                ha="center",
                va="top",
                color="black",
                clip_on=False,
            )

    # --- peptide sequence annotation ---
    for xi, seq in zip(x, seqs):
        ax.text(
            xi,
            ax.get_ylim()[0] - 0.5,  # push below axis
            seq,
            rotation=90,
            fontsize=8,
            fontweight="normal",
            ha="center",
            va="top",
            clip_on=False,
        )

    ax.set_xlabel("")
    ax.set_xlim(x_min - 2 * offset, x_max + 2 * offset)
    ax.set_ylabel("Mean Peptide Reactivity (log$_{10}$)")
    ax.legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    gaps_label = "gaps" if gaps else "no_gaps"
    file_base = results_dir / f"epitome_overlap_{label}_{gaps_label}"
    # High-resolution raster image
    plt.savefig(f"{file_base}.png", dpi=600, bbox_inches="tight")
    # Vector graphic
    plt.savefig(f"{file_base}.svg", bbox_inches="tight")
    print(f"Plots saved to {file_base}.png and {file_base}.svg")


def roc_models(df, is_vaccinated=False):
    meta_cols = ["is_vaccinated", "PCS"]
    peptides = [col for col in df.columns if col not in meta_cols]

    edge_peptides = {
        "TRTQLPPAYTNSFTR",
        "KKSAAEASKKPRQKR",
        # N protein region
        "QNGERSGARSKQRRP",
        "SSPDDQIGYYRRATR",
        "ASSRSSSRSRNSSRN",
    }

    c_peptides = [p for p in peptides if p not in edge_peptides]

    print(f"Removed edge peptides: {edge_peptides}")
    X = df.select(pl.col(c_peptides)).to_numpy()

    y = df["PCS"].to_numpy().astype(int)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # included models
    models = {
        "Support Vector Machine (RBF) C=1 gamma=scale": (
            CalibratedClassifierCV(
                SVC(kernel="rbf", class_weight="balanced", C=1, gamma="scale"),
                ensemble=False,
            ),
            {"color": "#000000", "lw": 2.2, "ls": "-"},
        ),
        "Random Forest": (
            RandomForestClassifier(
                n_estimators=500, class_weight="balanced", random_state=42
            ),
            {"color": "#4D4D4D", "lw": 2.2, "ls": "--"},
        ),
        "Elastic Net Logistic Regression C=0.1 L1=0.8": (
            LogisticRegression(
                solver="saga",
                l1_ratio=0.8,
                C=0.1,
                max_iter=8000,
                class_weight="balanced",
            ),
            {"color": "#808080", "lw": 2.2, "ls": "-"},
        ),
        "Logistic Regression C=10": (
            LogisticRegression(C=10, max_iter=5000, class_weight="balanced"),
            {"color": "#B8B8B8", "lw": 2.2, "ls": "--"},
        ),
    }

    scaler = StandardScaler()

    plt.figure(figsize=(8, 8))

    importances = []

    for name, (model, style) in models.items():
        print(f"Running model: {name}")
        mean_fpr = np.linspace(0, 1, 100)
        tprs = []
        aucs = []
        for train_idx, test_idx in cv.split(X, y):
            X_train, X_test = X[train_idx], X[test_idx]
            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)
            y_train, y_test = y[train_idx], y[test_idx]
            model.fit(X_train, y_train)

            if name == "Random Forest":
                importances.append(model.feature_importances_)  # type: ignore

            if hasattr(model, "predict_proba"):
                y_score = model.predict_proba(X_test)[:, 1]
            else:
                y_score = model.decision_function(X_test)

            fpr, tpr, _ = roc_curve(y_test, y_score)
            roc_auc = auc(fpr, tpr)

            aucs.append(roc_auc)

            interp_tpr = np.interp(mean_fpr, fpr, tpr)
            interp_tpr[0] = 0
            tprs.append(interp_tpr)

        mean_tpr = np.mean(tprs, axis=0)
        mean_tpr[-1] = 1

        mean_auc = auc(mean_fpr, mean_tpr)
        std_auc = np.std(aucs)

        plt.plot(
            mean_fpr,
            mean_tpr,
            label=f"{name} (AUC={mean_auc:.2f}±{std_auc:.2f})",
            color=style["color"],
            lw=style["lw"],
            ls=style["ls"],
        )

    plt.plot([0, 1], [0, 1], "--", color="grey")
    plt.xlabel("False Positive Rate", fontsize=14)
    plt.ylabel("True Positive Rate", fontsize=14)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.legend(frameon=False, fontsize=11)
    title = f"{'$Vaccinated$' if is_vaccinated else '$Unvaccinated$'} Cohorts"
    plt.title(title, fontsize=16, fontweight="bold")
    plt.tight_layout()
    img_path = results_dir / f"roc_curves_{'vaccinated' if is_vaccinated else 'unvaccinated'}.png"
    plt.savefig(img_path, dpi=600)
    print(f"ROC curves saved to {img_path}")

    mean_importance = np.mean(importances, axis=0)

    feat_imp = pl.DataFrame(
        {
            "feature": c_peptides,
            "importance": mean_importance,
        }
    )
    # Plot top features
    plt.figure(figsize=(6, 5))

    label = "vaccinated" if is_vaccinated else "unvaccinated"
    top_n = 25
    top_features = feat_imp.sort("importance", descending=True).head(top_n)

    plt.barh(top_features["feature"], top_features["importance"], color="dimgray")
    plt.gca().invert_yaxis()
    plt.xlabel("Mean feature importance")
    plt.title(f"Top {top_n} RF features ${label}$", fontweight="bold")
    plt.tight_layout()
    plt.savefig(results_dir / f"rf_feature_importance_{label}.png", dpi=600)
    print(
        f"RF feature importance plot saved to {results_dir / f'rf_feature_importance_{label}.png'}"
    )


def plot_surrogate_tree(df, is_vaccinated=False):
    meta_cols = ["is_vaccinated", "PCS"]
    peptides = [col for col in df.columns if col not in meta_cols]
    edge_peptides = {
        "TRTQLPPAYTNSFTR",
        "KKSAAEASKKPRQKR",
        "QNGERSGARSKQRRP",
        "SSPDDQIGYYRRATR",
        "ASSRSSSRSRNSSRN",
    }

    c_peptides = [p for p in peptides if p not in edge_peptides]

    print(f"Removed edge peptides: {edge_peptides}")
    X = df.select(pl.col(c_peptides)).to_numpy()
    y = df["PCS"].to_numpy().astype(int)
    # --------------------------------
    # Train Random Forest
    # --------------------------------
    rf = RandomForestClassifier(
        n_estimators=500,
        max_depth=6,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

    rf.fit(X, y)
    y_rf_pred = rf.predict(X)

    surrogate = DecisionTreeClassifier(
        max_depth=5, class_weight="balanced", random_state=42
    )

    surrogate.fit(X, y_rf_pred)

    # --------------------------------
    # Agreement RF vs surrogate
    # --------------------------------
    y_surrogate_pred = surrogate.predict(X)

    agreement = accuracy_score(y_rf_pred, y_surrogate_pred)

    print(f"Agreement RF vs surrogate tree: {agreement:.2f}")
    print(f"Tree depth: {surrogate.get_depth()}")
    print(f"Number of leaves: {surrogate.get_n_leaves()}")

    label = "vaccinated" if is_vaccinated else "unvaccinated"
    colors = {
        "pcs": "#8baeea",
        "conv": "#d7d7d7",
    }
    if is_vaccinated:
        colors = {
            "pcs": "#234baa",
            "conv": "#808080",
        }

    # --------------------------------
    # Plot surrogate tree
    # --------------------------------
    _, ax = plt.subplots(figsize=(22, 10))

    fontcolor = "white" if is_vaccinated else "black"

    artists = plot_tree(
        surrogate,
        feature_names=c_peptides,
        class_names=["Convalescent", "PCS"],
        filled=True,
        rounded=True,
        impurity=False,
        proportion=True,
        fontsize=12,
        precision=2,
        ax=ax,
    )

    # --------------------------------
    # Apply custom colors
    # --------------------------------
    for artist in artists:
        artist.set_color(fontcolor)

        bbox = artist.get_bbox_patch()

        if bbox is None:
            continue

        txt = artist.get_text()

        if "class = Convalescent" in txt:
            bbox.set_facecolor(colors["conv"])

        elif "class = PCS" in txt:
            bbox.set_facecolor(colors["pcs"])

        bbox.set_edgecolor("dimgray")
        bbox.set_linewidth(1.5)

    plt.title(f"Surrogate Tree ${label}$", fontsize=18, fontweight="bold", pad=20)

    # Prevent overlapping boxes
    plt.subplots_adjust(left=0.02, right=0.98, top=0.92, bottom=0.02)

    file_path = results_dir / f"surrogate_tree_{label}.png"
    plt.savefig(file_path, dpi=600)


def main():
    set_rc_params()
    ensure_results()

    df_full = load_peptide_data()
    df_full = df_full.filter(pl.col("is_control") == False).drop("is_control")
    df_full = without_edge_peptides(df_full)
    df = filter_peptides_by_variance(df_full, top_n=50)

    selected_peptides = get_peptides(df)

    pl.DataFrame({"peptide": selected_peptides}).write_csv(
        results_dir / "top50_variance_peptides.csv"
    )

    print("Saved top50 variance peptides")

    spike_sequence = load_sequence()
    df_vacc = df.filter(pl.col("is_vaccinated"))
    df_unvacc = df.filter(~pl.col("is_vaccinated"))

    roc_models(df_unvacc, is_vaccinated=False)
    roc_models(df_vacc, is_vaccinated=True)
    plot_surrogate_tree(df_unvacc, is_vaccinated=False)
    plot_surrogate_tree(df_vacc, is_vaccinated=True)

    df_vacc = df_full.filter(pl.col("is_vaccinated"))
    df_unvacc = df_full.filter(~pl.col("is_vaccinated"))
    df_p_vacc = process_peptides(df_vacc, spike_sequence)
    df_p_unvacc = process_peptides(df_unvacc, spike_sequence)
    plot_epitope_overlap(df_p_unvacc, use_vaccinated=False, gaps=True)
    plot_epitope_overlap(df_p_vacc, use_vaccinated=True, gaps=True)
    plot_epitope_overlap(df_p_vacc, use_vaccinated=True, gaps=False)
    plot_epitope_overlap(df_p_unvacc, use_vaccinated=False, gaps=False)


if __name__ == "__main__":
    main()
