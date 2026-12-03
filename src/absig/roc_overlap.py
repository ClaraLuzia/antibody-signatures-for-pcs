import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import auc, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from absig.data import load_peptide_data, load_sequence
from absig.util import (
    ensure_results,
    filter_peptides_by_variance,
    get_peptides,
    results_dir,
    set_rc_params,
    without_edge_peptides,
)


def get_peptide_positions(peptides, spike_sequence):
    rows = []

    for peptide in peptides:
        idx = spike_sequence.find(peptide)

        if idx == -1:
            print(f"Peptide {peptide} not found in spike sequence")
            continue

        rows.append(
            {
                "feature": peptide,
                "start": idx,
                "end": idx + len(peptide),
                "mid": idx + len(peptide) // 2,
            }
        )

    return pl.DataFrame(rows).sort("start")


def expand_model_features_to_all_peptides(feature_df, position_df):
    model_order = [
        "SVM RBF",
        "Random Forest",
        "Elastic Net",
        "Logistic Regression",
    ]

    rows = []

    for model in model_order:
        for peptide in position_df["feature"].to_list():
            rows.append(
                {
                    "model": model,
                    "feature": peptide,
                }
            )

    full_grid = pl.DataFrame(rows)

    return full_grid.join(feature_df, on=["model", "feature"], how="left").join(
        position_df, on="feature", how="left"
    )


def merge_model_features_with_positions(feature_df, position_df):
    return feature_df.join(
        position_df,
        on="feature",
        how="inner",
    )


def plot_epitope_landscape_peptide_axis(df_model, use_vaccinated):
    label = "vaccinated" if use_vaccinated else "unvaccinated"

    model_order = [
        "SVM RBF",
        "Random Forest",
        "Elastic Net",
        "Logistic Regression",
    ]

    position_df = df_model.select(["feature", "start", "mid"]).unique().sort("start")

    peptides = position_df["feature"].to_list()
    x = np.arange(len(peptides))

    selected_peptides = set(
        df_model.filter(pl.col("value").is_not_null())["feature"].unique().to_list()
    )

    _, axes = plt.subplots(
        len(model_order),
        1,
        figsize=(26, 10),
        sharex=True,
    )

    colors = {
        "SVM RBF": "#000000",
        "Random Forest": "#4D4D4D",
        "Elastic Net": "#808080",
        "Logistic Regression": "#B8B8B8",
    }

    for ax, model in zip(axes, model_order):
        model_df = df_model.filter(pl.col("model") == model).select(
            ["feature", "value"]
        )

        value_map = {
            row["feature"]: row["value"] for row in model_df.iter_rows(named=True)
        }

        y = np.array(
            [
                (
                    value_map.get(peptide, None)
                    if value_map.get(peptide, None) is not None
                    else 0
                )
                for peptide in peptides
            ],
            dtype=float,
        )

        if y.max() > 0:
            y = y / y.max()

        ax.plot(
            x,
            y,
            color=colors[model],
            lw=1.8,
        )

        ax.set_xlim(x[0] - 1, x[-1] + 1)
        ax.margins(x=0)

        ax.fill_between(
            x,
            y,
            color=colors[model],
            alpha=0.30,
        )

        ax.set_ylim(0, 1.05)

        ax.set_ylabel(
            "Feature importance",
            fontsize=10,
            fontweight="bold",
            labelpad=10,
        )

        ax.text(
            -0.08,
            0.5,
            model,
            transform=ax.transAxes,
            fontsize=14,
            fontweight="bold",
            va="center",
            ha="right",
            clip_on=False,
        )

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels(
        peptides,
        rotation=90,
        fontsize=10,
        ha="center",
        va="top",
    )

    for tick in axes[-1].get_xticklabels():
        peptide = tick.get_text()

        if peptide in selected_peptides:
            tick.set_color("black")
            tick.set_fontweight("bold")
        else:
            tick.set_color("#8C8C8C")
            tick.set_fontweight("normal")

    plt.suptitle(
        f"Peptide-indexed epitope landscape (${label}$)",
        fontsize=18,
        fontweight="bold",
    )

    plt.subplots_adjust(
        left=0.15,
        right=0.995,
        bottom=0.22,
        top=0.92,
        hspace=0.18,
    )

    file_path = results_dir / f"epitope_landscape_peptide_axis_{label}.png"
    plt.savefig(file_path, dpi=600)
    print(f"Saved peptide-axis epitope landscape to {file_path}")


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
        "Logistic Regression C=10": (
            LogisticRegression(C=10, max_iter=5000, class_weight="balanced"),
            {"color": "0.75", "lw": 1.7, "ls": "-"},
        ),
        "Elastic Net Logistic Regression C=0.1 L1=0.8": (
            LogisticRegression(
                solver="saga",
                l1_ratio=0.8,
                C=0.1,
                max_iter=8000,
                class_weight="balanced",
            ),
            {"color": "0.55", "lw": 1.7, "ls": "--"},
        ),
        "Random Forest": (
            RandomForestClassifier(
                n_estimators=500, class_weight="balanced", random_state=42
            ),
            {"color": "0.0", "lw": 2.8, "ls": "-"},
        ),
        "Support Vector Machine (RBF) C=1 gamma=scale": (
            CalibratedClassifierCV(
                SVC(kernel="rbf", class_weight="balanced", C=1, gamma="scale"),
                ensemble=False,
            ),
            {"color": "0.35", "lw": 1.7, "ls": ":"},
        ),
    }

    scaler = StandardScaler()

    plt.figure(figsize=(8, 8))

    feature_values = {
        "Logistic Regression": [],
        "Elastic Net": [],
        "Random Forest": [],
        "SVM RBF": [],
    }

    feature_value_type = {
        "Logistic Regression": "abs(coefficient)",
        "Elastic Net": "abs(coefficient)",
        "Random Forest": "feature_importance",
        "SVM RBF": "permutation_importance",
    }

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

            # --- collect feature values per fold ---
            if isinstance(model, LogisticRegression) and name.startswith(
                "Logistic Regression"
            ):
                feature_values["Logistic Regression"].append(np.abs(model.coef_[0]))

            elif isinstance(model, LogisticRegression) and name.startswith(
                "Elastic Net"
            ):
                feature_values["Elastic Net"].append(np.abs(model.coef_[0]))

            elif isinstance(model, RandomForestClassifier) and name == "Random Forest":
                feature_values["Random Forest"].append(model.feature_importances_)

            elif name.startswith("Support Vector Machine"):
                perm = permutation_importance(
                    model,
                    X_test,
                    y_test,
                    scoring="roc_auc",
                    n_repeats=50,
                    random_state=42,
                )
                feature_values["SVM RBF"].append(perm.importances_mean)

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

    label = "vaccinated" if is_vaccinated else "unvaccinated"

    importance_rows = []

    for model_name, values in feature_values.items():
        if len(values) == 0:
            continue

        mean_values = np.mean(values, axis=0)
        std_values = np.std(values, axis=0)

        for peptide, mean_value, std_value in zip(c_peptides, mean_values, std_values):
            importance_rows.append(
                {
                    "model": model_name,
                    "value_type": feature_value_type[model_name],
                    "feature": peptide,
                    "value": mean_value,
                    "std": std_value,
                }
            )

    feat_values = pl.DataFrame(importance_rows)

    position_df = get_peptide_positions(c_peptides, load_sequence())

    feat_table = (
        feat_values.join(position_df.select(["feature", "start"]), on="feature")
        .pivot(
            values="value",
            index=["feature", "start"],
            on="model",
        )
        .sort("start")
        .drop("start")
    )

    out_csv = results_dir / f"model_feature_values_{label}.csv"

    feat_table.write_csv(out_csv)

    print(f"Model feature values saved to {out_csv}")

    return feat_values


def main():
    set_rc_params()
    ensure_results()
    df_full = load_peptide_data()
    df_full = df_full.filter(pl.col("is_control") == False).drop("is_control")
    df_full = without_edge_peptides(df_full)

    all_peptides = get_peptides(df_full)

    df = filter_peptides_by_variance(df_full, top_n=50)

    selected_peptides = get_peptides(df)

    pl.DataFrame({"peptide": selected_peptides}).write_csv(
        results_dir / "top50_variance_peptides.csv"
    )

    print("Saved top50 variance peptides")

    spike_sequence = load_sequence()
    df_vacc = df.filter(pl.col("is_vaccinated"))
    df_unvacc = df.filter(~pl.col("is_vaccinated"))

    feat_unvacc = roc_models(df_unvacc, is_vaccinated=False)
    feat_vacc = roc_models(df_vacc, is_vaccinated=True)
    pos_all = get_peptide_positions(all_peptides, spike_sequence)

    df_model_unvacc = expand_model_features_to_all_peptides(feat_unvacc, pos_all)
    df_model_vacc = expand_model_features_to_all_peptides(feat_vacc, pos_all)

    df_model_unvacc.write_csv(results_dir / "model_feature_positions_unvaccinated.csv")
    df_model_vacc.write_csv(results_dir / "model_feature_positions_vaccinated.csv")

    plot_epitope_landscape_peptide_axis(
        df_model_unvacc,
        use_vaccinated=False,
    )

    plot_epitope_landscape_peptide_axis(
        df_model_vacc,
        use_vaccinated=True,
    )

    print("Saved model feature positions")


if __name__ == "__main__":
    main()
