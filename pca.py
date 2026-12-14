"""Principal Component Analysis (PCA) on census tracts (SC2022_RMSPO_CEM_V1.xlsx).

Reads the main data sheet and variable dictionary, cleans non-numeric tokens
(comma decimals and statistical confidentiality markers 'X'), imputes missing
values with the median after filtering tracts lacking information, standardizes
variables, fits PCA, and saves explained-variance plots, PC1-PC2 projections,
and summary tables into `output/`.
"""

from __future__ import annotations

from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


INPUT_XLSX = Path("SC2022_RMSPO_CEM_V1.xlsx")
DATA_SHEET = "SC2022_RMSPO_CEM_V1"
DICT_SHEET = "Dicionário"
OUTPUT_DIR = Path("output")

# Administrative/categorical columns preceding the census variables (v0001..V06004),
# except AREA_KM2 which is a continuous numeric variable.
META_COL_COUNT = 30
MAX_ROW_MISSING_FRAC = 0.50
TOP_BAR_COMPONENTS = 25


def load_workbook_sheets(
    xlsx_path: Path,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Load the data sheet and variable descriptions using openpyxl in read-only mode."""
    t0 = time.time()
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)

    ws_dict = wb[DICT_SHEET]
    var_descriptions: dict[str, str] = {}
    for row in ws_dict.iter_rows(values_only=True):
        if row and row[0] is not None and row[1] is not None:
            var_name = str(row[0]).strip()
            if var_name != "Variável":
                var_descriptions[var_name] = str(row[1]).strip()

    ws_data = wb[DATA_SHEET]
    rows_iter = ws_data.iter_rows(values_only=True)
    headers = [str(h).strip() if h is not None else f"col_{i}" for i, h in enumerate(next(rows_iter))]
    data = list(rows_iter)
    wb.close()

    df = pd.DataFrame(data, columns=headers)
    print(f"[1/5] Data loaded in {time.time() - t0:.2f}s: {df.shape[0]:,} rows x {df.shape[1]} columns")
    return df, var_descriptions


def prepare_numeric_matrix(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select numeric variables, parse local number formats, and filter empty tracts."""
    feature_cols = ["AREA_KM2"] + list(df.columns[META_COL_COUNT:])

    parsed_cols: dict[str, pd.Series] = {}
    for col in feature_cols:
        series = df[col]
        if series.dtype == object:
            s_clean = (
                series.astype(str)
                .str.strip()
                .replace({"None": np.nan, "nan": np.nan, "": np.nan})
                .str.replace(",", ".", regex=False)
            )
            parsed_cols[col] = pd.to_numeric(s_clean, errors="coerce")
        else:
            parsed_cols[col] = pd.to_numeric(series, errors="coerce")

    num_df = pd.DataFrame(parsed_cols, index=df.index)

    # Filter census tracts that are mostly empty or suppressed due to confidentiality ('X')
    row_missing_frac = num_df.isna().mean(axis=1)
    valid_mask = row_missing_frac <= MAX_ROW_MISSING_FRAC
    dropped_rows = int((~valid_mask).sum())
    num_df = num_df.loc[valid_mask].copy()
    meta_df = df.loc[valid_mask, df.columns[:META_COL_COUNT]].copy()

    # Drop all-null or zero-variance columns
    stds = num_df.std(skipna=True)
    keep_cols = stds[stds > 0].index.tolist()
    dropped_cols = [c for c in num_df.columns if c not in keep_cols]
    num_df = num_df[keep_cols]

    print(
        f"[2/5] Cleaning complete: {num_df.shape[0]:,} valid tracts "
        f"({dropped_rows:,} dropped for >{int(MAX_ROW_MISSING_FRAC*100)}% missing), "
        f"{num_df.shape[1]} active variables (dropped zero-variance: {dropped_cols})"
    )
    return num_df, meta_df


def run_pca_pipeline(
    num_df: pd.DataFrame,
) -> tuple[PCA, np.ndarray, np.ndarray, pd.DataFrame]:
    """Impute missing values (median), standardize (z-score), and fit full PCA."""
    imputer = SimpleImputer(strategy="median")
    X_imputed = imputer.fit_transform(num_df.to_numpy(dtype=np.float64))

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imputed)

    pca = PCA()
    scores = pca.fit_transform(X_scaled)

    n_comp = pca.n_components_
    variance_df = pd.DataFrame(
        {
            "component": [f"PC{i}" for i in range(1, n_comp + 1)],
            "component_number": np.arange(1, n_comp + 1),
            "eigenvalue_variance": pca.explained_variance_,
            "variance_ratio": pca.explained_variance_ratio_,
            "variance_pct": pca.explained_variance_ratio_ * 100.0,
            "cumulative_ratio": np.cumsum(pca.explained_variance_ratio_),
            "cumulative_pct": np.cumsum(pca.explained_variance_ratio_) * 100.0,
        }
    )

    k80 = int(np.searchsorted(variance_df["cumulative_ratio"], 0.80) + 1)
    k90 = int(np.searchsorted(variance_df["cumulative_ratio"], 0.90) + 1)
    k95 = int(np.searchsorted(variance_df["cumulative_ratio"], 0.95) + 1)
    kaiser = int((pca.explained_variance_ >= 1.0).sum())
    print(
        f"[3/5] PCA fitted ({n_comp} components). "
        f"PC1={variance_df.loc[0, 'variance_pct']:.2f}%, "
        f"PC2={variance_df.loc[1, 'variance_pct']:.2f}%, "
        f"PC3={variance_df.loc[2, 'variance_pct']:.2f}% | "
        f"80%={k80} PCs, 90%={k90} PCs, 95%={k95} PCs, Kaiser(λ≥1)={kaiser} PCs"
    )
    return pca, X_scaled, scores, variance_df


def plot_explained_variance(variance_df: pd.DataFrame, out_path: Path) -> None:
    """Generate the main explained-variance plot (top components + full spectrum)."""
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.2), dpi=200)
    fig.patch.set_facecolor("white")

    # Panel A: Top N components (individual bars + cumulative curve)
    top_n = min(TOP_BAR_COMPONENTS, len(variance_df))
    sub = variance_df.iloc[:top_n]
    x = sub["component_number"].to_numpy()
    ind_pct = sub["variance_pct"].to_numpy()
    cum_pct = sub["cumulative_pct"].to_numpy()

    bars = ax1.bar(
        x,
        ind_pct,
        color="#2B6CB0",
        alpha=0.88,
        edgecolor="#1A365D",
        linewidth=0.6,
        label="Individual variance (%)",
    )
    ax1.set_xlabel("Principal Component")
    ax1.set_ylabel("Individual explained variance (%)", color="#1A365D")
    ax1.tick_params(axis="y", labelcolor="#1A365D")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"PC{i}" for i in x], rotation=55, ha="right", fontsize=8)
    ax1.set_ylim(0, max(ind_pct) * 1.18)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    for i in range(min(6, top_n)):
        ax1.text(
            bars[i].get_x() + bars[i].get_width() / 2,
            bars[i].get_height() + max(ind_pct) * 0.015,
            f"{ind_pct[i]:.1f}%",
            ha="left" if i >= 2 else "center",
            va="bottom",
            rotation=35 if i >= 2 else 0,
            fontsize=7.5,
            color="#1A365D",
            fontweight="semibold",
        )

    ax1_twin = ax1.twinx()
    ax1_twin.spines["top"].set_visible(False)
    ax1_twin.plot(
        x,
        cum_pct,
        color="#DD6B20",
        marker="o",
        markersize=4,
        linewidth=2.0,
        label="Cumulative variance (%)",
    )
    ax1_twin.set_ylabel("Cumulative explained variance (%)", color="#9C4221")
    ax1_twin.tick_params(axis="y", labelcolor="#9C4221")
    ax1_twin.set_ylim(0, 105)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_twin.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="center right", frameon=True, facecolor="white", framealpha=0.9)
    ax1.set_title(f"First {top_n} Principal Components")

    # Panel B: Full spectrum (all components) and 80/90/95% thresholds
    x_all = variance_df["component_number"].to_numpy()
    cum_all = variance_df["cumulative_pct"].to_numpy()
    ind_all = variance_df["variance_pct"].to_numpy()

    ax2.plot(x_all, cum_all, color="#DD6B20", linewidth=2.2, label="Cumulative variance (%)")
    ax2.fill_between(x_all, cum_all, color="#FBD38D", alpha=0.25)

    ax2_twin = ax2.twinx()
    ax2_twin.spines["top"].set_visible(False)
    ax2_twin.plot(x_all, ind_all, color="#2B6CB0", linewidth=1.4, alpha=0.85, label="Individual scree (%)")
    ax2_twin.set_ylabel("Individual variance (%)", color="#1A365D")
    ax2_twin.tick_params(axis="y", labelcolor="#1A365D")
    ax2_twin.set_ylim(0, max(ind_all) * 1.15)

    thresh_cfg = [
        (80, "#2F855A", (16, -7)),
        (90, "#2B6CB0", (20, -6)),
        (95, "#805AD5", (22, 3.5)),
    ]
    for thresh, color, (dx, dy) in thresh_cfg:
        k = int(np.searchsorted(cum_all, thresh) + 1)
        ax2.axhline(thresh, color=color, linestyle="--", linewidth=1.0, alpha=0.8)
        ax2.scatter([k], [cum_all[k - 1]], color=color, zorder=5, s=36)
        ax2.annotate(
            f"{thresh}% → {k} PCs",
            xy=(k, cum_all[k - 1]),
            xytext=(min(k + dx, len(x_all) - 48), thresh + dy),
            fontsize=8.5,
            fontweight="semibold",
            color=color,
            arrowprops={"arrowstyle": "->", "color": color, "lw": 0.9},
        )

    ax2.set_xlabel(f"Principal Component Number (1 to {len(x_all)})")
    ax2.set_ylabel("Cumulative variance (%)", color="#9C4221")
    ax2.tick_params(axis="y", labelcolor="#9C4221")
    ax2.set_ylim(0, 108)
    ax2.set_xlim(1, len(x_all))
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.set_title("Cumulative Curve and Full Spectrum")

    h3, l3 = ax2.get_legend_handles_labels()
    h4, l4 = ax2_twin.get_legend_handles_labels()
    ax2.legend(h3 + h4, l3 + l4, loc="center right", frameon=True, facecolor="white", framealpha=0.9)

    fig.suptitle(
        "PCA — Proportion of Explained Variance by Principal Component (SC2022 RMSPO)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"[4/5] Variance plot saved to: {out_path}")


def plot_pc1_pc2_projection(
    scores: np.ndarray,
    meta_df: pd.DataFrame,
    variance_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Generate a PC1 vs PC2 scatter plot distinguishing urban and rural tracts."""
    fig, ax = plt.subplots(figsize=(9.5, 6.8), dpi=200)
    fig.patch.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    situacao = meta_df["SITUACAO"].fillna("Missing").astype(str).to_numpy()
    label_map = {"Urbana": "Urban", "Rural": "Rural"}
    palette = {"Urbana": "#2B6CB0", "Rural": "#38A169"}

    for raw_label in np.unique(situacao):
        mask = situacao == raw_label
        disp_label = label_map.get(raw_label, raw_label)
        ax.scatter(
            scores[mask, 0],
            scores[mask, 1],
            s=6,
            alpha=0.35 if raw_label == "Urbana" else 0.65,
            color=palette.get(raw_label, "#718096"),
            label=f"{disp_label} (n={mask.sum():,})",
            edgecolors="none",
        )

    pc1_pct = variance_df.loc[0, "variance_pct"]
    pc2_pct = variance_df.loc[1, "variance_pct"]
    ax.axhline(0, color="#CBD5E0", linewidth=0.8, linestyle="--")
    ax.axvline(0, color="#CBD5E0", linewidth=0.8, linestyle="--")
    ax.set_xlabel(f"PC1 ({pc1_pct:.2f}% variance)")
    ax.set_ylabel(f"PC2 ({pc2_pct:.2f}% variance)")
    ax.set_title("Projection of Census Tracts on PC1 vs PC2")
    ax.legend(markerscale=2.5, frameon=True, facecolor="white")
    ax.grid(True, linestyle="--", alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def save_tables_and_summary(
    pca: PCA,
    feature_names: list[str],
    var_descriptions: dict[str, str],
    variance_df: pd.DataFrame,
    n_rows: int,
    output_dir: Path,
) -> None:
    """Export variance and loadings CSVs, plus a plain-text summary."""
    variance_csv = output_dir / "pca_varianza_componentes.csv"
    variance_df.to_csv(variance_csv, index=False, encoding="utf-8-sig")

    n_top_loadings = min(10, pca.n_components_)
    loadings_df = pd.DataFrame(
        pca.components_[:n_top_loadings].T,
        columns=[f"PC{i}" for i in range(1, n_top_loadings + 1)],
    )
    loadings_df.insert(0, "variable", feature_names)
    loadings_df.insert(
        1,
        "description",
        [var_descriptions.get(v, "") for v in feature_names],
    )
    loadings_csv = output_dir / "pca_cargas_componentes.csv"
    loadings_df.to_csv(loadings_csv, index=False, encoding="utf-8-sig")

    # Identify top contributing variables in PC1, PC2, and PC3
    summary_lines = [
        "=== PCA Analysis Summary — SC2022_RMSPO_CEM_V1 ===",
        f"Census tracts analyzed: {n_rows:,}",
        f"Active numeric variables: {len(feature_names)}",
        f"Components computed: {pca.n_components_}",
        "",
        "Explained variance (Top 10 components):",
    ]
    for _, row in variance_df.head(10).iterrows():
        summary_lines.append(
            f"  {row['component']:>4s}: {row['variance_pct']:6.2f}% "
            f"(cumulative: {row['cumulative_pct']:6.2f}%, λ={row['eigenvalue_variance']:.3f})"
        )

    for thresh in (80, 90, 95):
        k = int(np.searchsorted(variance_df["cumulative_pct"], thresh) + 1)
        summary_lines.append(f"Components needed for {thresh}% variance: {k}")

    summary_lines.append("")
    for pc_idx in range(min(3, n_top_loadings)):
        pc_name = f"PC{pc_idx + 1}"
        top_vars = loadings_df.reindex(
            loadings_df[pc_name].abs().sort_values(ascending=False).index
        ).head(8)
        summary_lines.append(f"Top 8 variables by loading magnitude in {pc_name}:")
        for _, vrow in top_vars.iterrows():
            summary_lines.append(
                f"  {vrow['variable']:>8s} ({vrow[pc_name]:+.4f}): {vrow['description']}"
            )
        summary_lines.append("")

    summary_path = output_dir / "pca_resumen.txt"
    summary_path.write_text("\n".join(summary_lines), encoding="utf-8")
    print(f"[5/6] Tables and summary exported to: {output_dir.resolve()}")


def compute_pca80_index(
    pca: PCA,
    X_scaled: np.ndarray,
    scores: np.ndarray,
    feature_names: list[str],
    var_descriptions: dict[str, str],
    meta_df: pd.DataFrame,
    variance_df: pd.DataFrame,
    output_dir: Path,
    variance_tol: float = 0.80,
    top_m: int = 20,
) -> tuple[pd.DataFrame, pd.DataFrame, int, float]:
    """Build a composite index from the variables driving variability in the 80%-variance PCs."""
    k80 = int(np.searchsorted(variance_df["cumulative_ratio"], variance_tol) + 1)
    var_80_pct = float(variance_df.loc[k80 - 1, "cumulative_pct"])

    # W_k: (p, k80) loadings of the first k80 principal components; lam_k: eigenvalues
    W_k = pca.components_[:k80].T
    lam_k = pca.explained_variance_[:k80]

    # Communality h_j^2 in the k80-PC subspace: sum_{m=1}^{k80} lambda_m * w_{jm}^2 in [0, 1]
    communality_k80 = (W_k ** 2) @ lam_k
    # Variance-weighted importance V_j = sum_{m=1}^{k80} lambda_m^2 * w_{jm}^2
    var_importance_k80 = (W_k ** 2) @ (lam_k ** 2)
    importance_share_pct = 100.0 * var_importance_k80 / np.sum(var_importance_k80)

    # Dominant sign aligned with PC1 (or dominant component if needed)
    pc1_loadings = pca.components_[0]
    pc2_loadings = pca.components_[1]
    sign_orient = np.where(pc1_loadings >= 0, 1.0, -1.0)

    var_rank_df = pd.DataFrame(
        {
            "variable": feature_names,
            "description": [var_descriptions.get(v, "") for v in feature_names],
            "communality_37pcs": communality_k80,
            "variance_importance_37pcs": var_importance_k80,
            "importance_share_pct": importance_share_pct,
            "PC1_loading": pc1_loadings,
            "PC2_loading": pc2_loadings,
            "orientation_sign": sign_orient,
        }
    ).sort_values("variance_importance_37pcs", ascending=False).reset_index(drop=True)

    var_rank_df.insert(0, "rank", np.arange(1, len(var_rank_df) + 1))
    var_rank_df["cumulative_share_pct"] = var_rank_df["importance_share_pct"].cumsum()
    var_rank_df["selected_top20"] = var_rank_df["rank"] <= top_m

    # Normalized weights across the selected top_m variables
    top_mask = var_rank_df["selected_top20"].to_numpy()
    raw_weights = np.where(top_mask, var_rank_df["variance_importance_37pcs"].to_numpy(), 0.0)
    norm_weights = raw_weights / raw_weights.sum()
    var_rank_df["index_weight"] = norm_weights

    # Map weights back to original column order to compute tract-level index
    weight_map = dict(zip(var_rank_df["variable"], var_rank_df["index_weight"]))
    orient_map = dict(zip(var_rank_df["variable"], var_rank_df["orientation_sign"]))
    w_vec = np.array([weight_map[v] * orient_map[v] for v in feature_names], dtype=np.float64)

    index_raw = X_scaled @ w_vec
    index_z = (index_raw - index_raw.mean()) / index_raw.std(ddof=0)
    index_0_100 = 100.0 * (index_raw - index_raw.min()) / (index_raw.max() - index_raw.min())

    tract_index_df = pd.DataFrame(
        {
            "CD_SETOR": meta_df["CD_SETOR"].astype(str).to_numpy(),
            "NM_MUN": meta_df["NM_MUN"].astype(str).to_numpy(),
            "SITUACAO": meta_df["SITUACAO"].fillna("Missing").astype(str).to_numpy(),
            "PC1": scores[:, 0],
            "PC2": scores[:, 1],
            "pca80_index_raw": index_raw,
            "pca80_index_z": index_z,
            "pca80_index_0_100": index_0_100,
        }
    )

    var_rank_df.to_csv(output_dir / "pca_indice_variables_top.csv", index=False, encoding="utf-8-sig")
    tract_index_df.to_csv(output_dir / "pca_indice_sectores.csv", index=False, encoding="utf-8-sig")

    corr_pc1 = float(np.corrcoef(index_z, scores[:, 0])[0, 1])
    urb_mask = tract_index_df["SITUACAO"] == "Urbana"
    rur_mask = tract_index_df["SITUACAO"] == "Rural"

    summary_extra = [
        "",
        f"=== Proposed PCA-80 Structural Index (First {k80} PCs, {var_80_pct:.2f}% Variance) ===",
        f"Selected top variables: {top_m}",
        f"Cumulative importance share of top {top_m} variables: {var_rank_df.loc[top_m - 1, 'cumulative_share_pct']:.2f}%",
        f"Mean communality (h^2) of top {top_m} variables: {var_rank_df.loc[:top_m - 1, 'communality_37pcs'].mean():.4f}",
        f"Correlation between PCA-80 Index and PC1: {corr_pc1:.4f}",
        f"Urban tracts (n={urb_mask.sum():,}) median z-index: {tract_index_df.loc[urb_mask, 'pca80_index_z'].median():+.3f}",
        f"Rural tracts (n={rur_mask.sum():,}) median z-index: {tract_index_df.loc[rur_mask, 'pca80_index_z'].median():+.3f}",
        "",
        f"Top {top_m} variables and normalized index weights:",
    ]
    for _, row in var_rank_df.head(top_m).iterrows():
        summary_extra.append(
            f"  {int(row['rank']):>2d}. {row['variable']:>7s} | w={row['index_weight']:.4f} | "
            f"h2_37={row['communality_37pcs']:.4f} | share={row['importance_share_pct']:.2f}% | {row['description']}"
        )

    summary_path = output_dir / "pca_resumen.txt"
    existing_txt = summary_path.read_text(encoding="utf-8")
    summary_path.write_text(existing_txt + "\n".join(summary_extra) + "\n", encoding="utf-8")

    print(
        f"[6/6] PCA-80 Index computed (K={k80} PCs, {var_80_pct:.2f}% var, "
        f"r(Index, PC1)={corr_pc1:.4f}) and exported."
    )
    return var_rank_df, tract_index_df, k80, var_80_pct


def plot_pca80_index(
    var_rank_df: pd.DataFrame,
    tract_index_df: pd.DataFrame,
    variance_df: pd.DataFrame,
    k80: int,
    var_80_pct: float,
    out_path: Path,
) -> None:
    """Plot variable importance, communality, and tract distribution of the PCA-80 Index."""
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(16, 10.5), dpi=200)
    fig.patch.set_facecolor("white")
    ax1, ax2, ax3, ax4 = axes.ravel()

    # Panel A: Top 20 variables driving 80%-variance subspace
    top20 = var_rank_df.head(20).iloc[::-1]
    y_pos = np.arange(len(top20))
    labels = [
        f"{v} — {d[:36]}..." if len(d) > 36 else f"{v} — {d}"
        for v, d in zip(top20["variable"], top20["description"])
    ]
    bars = ax1.barh(
        y_pos,
        top20["index_weight"].to_numpy() * 100.0,
        color="#2B6CB0",
        alpha=0.88,
        edgecolor="#1A365D",
        linewidth=0.5,
    )
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=7.5)
    ax1.set_xlabel("Normalized Index Weight (%)")
    ax1.set_title(f"A. Top 20 Variables Explaining {var_80_pct:.1f}% PCA Variance (K = {k80} PCs)")
    ax1.set_xlim(0, max(top20["index_weight"] * 100.0) * 1.24)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)

    for bar, h2_val in zip(bars, top20["communality_37pcs"]):
        ax1.text(
            bar.get_width() + 0.08,
            bar.get_y() + bar.get_height() / 2,
            f"h²={h2_val:.3f}",
            va="center",
            ha="left",
            fontsize=7,
            color="#1A365D",
        )

    # Panel B: Distribution of 37-PC Communalities across all 233 variables
    h2_all = var_rank_df["communality_37pcs"].to_numpy()
    h2_top = var_rank_df.loc[var_rank_df["selected_top20"], "communality_37pcs"].to_numpy()
    bins_h2 = np.linspace(0, 1.0, 26)
    ax2.hist(h2_all, bins=bins_h2, color="#A0AEC0", alpha=0.8, edgecolor="white", label="All 233 variables")
    ax2.hist(h2_top, bins=bins_h2, color="#2B6CB0", alpha=0.9, edgecolor="white", label="Selected Top 20")
    ax2.axvline(h2_all.mean(), color="#DD6B20", linestyle="--", linewidth=1.8,
                label=f"Mean h² = {h2_all.mean():.3f} ({var_80_pct:.1f}%)")
    ax2.set_xlabel(f"Communality in First {k80} PCs (h²)")
    ax2.set_ylabel("Number of Variables")
    ax2.set_title("B. Variable Variance Captured by the 80% Subspace")
    ax2.legend(frameon=True, facecolor="white", loc="upper left")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel C: Distribution of PCA-80 Index (z-score) by Urban vs Rural
    urb = tract_index_df.loc[tract_index_df["SITUACAO"] == "Urbana", "pca80_index_z"].to_numpy()
    rur = tract_index_df.loc[tract_index_df["SITUACAO"] == "Rural", "pca80_index_z"].to_numpy()
    q_low, q_high = np.quantile(tract_index_df["pca80_index_z"], [0.005, 0.995])
    bins_idx = np.linspace(q_low, q_high, 45)
    ax3.hist(np.clip(urb, q_low, q_high), bins=bins_idx, density=True,
             color="#2B6CB0", alpha=0.55, edgecolor="none",
             label=f"Urban (n={len(urb):,}, med={np.median(urb):+.2f})")
    ax3.hist(np.clip(rur, q_low, q_high), bins=bins_idx, density=True,
             color="#38A169", alpha=0.60, edgecolor="none",
             label=f"Rural (n={len(rur):,}, med={np.median(rur):+.2f})")
    ax3.axvline(np.median(urb), color="#1A365D", linestyle="--", linewidth=1.5)
    ax3.axvline(np.median(rur), color="#22543D", linestyle="--", linewidth=1.5)
    ax3.set_xlabel("PCA-80 Structural Index (standardized z-score)")
    ax3.set_ylabel("Density")
    ax3.set_title("C. Distribution of the Proposed PCA-80 Index (Urban vs. Rural)")
    ax3.legend(frameon=True, facecolor="white", loc="upper right")
    ax3.grid(True, linestyle="--", alpha=0.3)

    # Panel D: PC1 vs PC2 colored by PCA-80 Index
    z_vals = tract_index_df["pca80_index_z"].to_numpy()
    v_min, v_max = np.quantile(z_vals, [0.02, 0.98])
    sc = ax4.scatter(
        tract_index_df["PC1"].to_numpy(),
        tract_index_df["PC2"].to_numpy(),
        c=np.clip(z_vals, v_min, v_max),
        cmap="viridis",
        s=5,
        alpha=0.45,
        edgecolors="none",
    )
    cbar = fig.colorbar(sc, ax=ax4, pad=0.02)
    cbar.set_label("PCA-80 Index (z-score, 2%–98% scale)")
    pc1_pct = variance_df.loc[0, "variance_pct"]
    pc2_pct = variance_df.loc[1, "variance_pct"]
    corr_pc1 = float(np.corrcoef(z_vals, tract_index_df["PC1"].to_numpy())[0, 1])
    ax4.axhline(0, color="#CBD5E0", linewidth=0.8, linestyle="--")
    ax4.axvline(0, color="#CBD5E0", linewidth=0.8, linestyle="--")
    ax4.set_xlabel(f"PC1 ({pc1_pct:.2f}% variance)")
    ax4.set_ylabel(f"PC2 ({pc2_pct:.2f}% variance)")
    ax4.set_title(f"D. Census Tracts in PC1–PC2 Colored by PCA-80 Index (r = {corr_pc1:.3f})")
    ax4.grid(True, linestyle="--", alpha=0.3)

    fig.suptitle(
        f"Proposed PCA-80 Structural Index — Top 20 Variables from First {k80} PCs ({var_80_pct:.2f}% Variance)",
        fontsize=14,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"[6/6] PCA-80 Index plot saved to: {out_path}")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df, var_descriptions = load_workbook_sheets(INPUT_XLSX)
    num_df, meta_df = prepare_numeric_matrix(df)
    pca, X_scaled, scores, variance_df = run_pca_pipeline(num_df)

    plot_explained_variance(variance_df, OUTPUT_DIR / "pca_varianza_explicada.png")
    plot_pc1_pc2_projection(scores, meta_df, variance_df, OUTPUT_DIR / "pca_pc1_pc2_proyeccion.png")
    save_tables_and_summary(
        pca=pca,
        feature_names=list(num_df.columns),
        var_descriptions=var_descriptions,
        variance_df=variance_df,
        n_rows=num_df.shape[0],
        output_dir=OUTPUT_DIR,
    )
    var_rank_df, tract_index_df, k80, var_80_pct = compute_pca80_index(
        pca=pca,
        X_scaled=X_scaled,
        scores=scores,
        feature_names=list(num_df.columns),
        var_descriptions=var_descriptions,
        meta_df=meta_df,
        variance_df=variance_df,
        output_dir=OUTPUT_DIR,
        variance_tol=0.80,
        top_m=20,
    )
    plot_pca80_index(
        var_rank_df=var_rank_df,
        tract_index_df=tract_index_df,
        variance_df=variance_df,
        k80=k80,
        var_80_pct=var_80_pct,
        out_path=OUTPUT_DIR / "pca_indice_80pct.png",
    )


if __name__ == "__main__":
    main()
