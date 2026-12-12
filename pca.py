"""Análisis de Componentes Principales (PCA) sobre sectores censales (SC2022_RMSPO_CEM_V1.xlsx).

Lee la hoja principal y el diccionario de variables, limpia tokens no numéricos
(decimales con coma y marcadores de sigilo estadístico 'X'), imputa faltantes
por la mediana tras filtrar sectores sin información, estandariza variables,
ejecuta PCA y guarda la gráfica de proporciones de varianza y tablas resumen
en la carpeta `output/`.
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

# Columnas administrativas/categóricas previas a las variables censales (v0001..V06004),
# exceptuando AREA_KM2 que sí es numérica continua.
META_COL_COUNT = 30
MAX_ROW_MISSING_FRAC = 0.50
TOP_BAR_COMPONENTS = 25


def load_workbook_sheets(
    xlsx_path: Path,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Carga la hoja de datos y el diccionario de descripciones usando openpyxl en modo solo lectura."""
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
    print(f"[1/5] Datos cargados en {time.time() - t0:.2f}s: {df.shape[0]:,} filas x {df.shape[1]} columnas")
    return df, var_descriptions


def prepare_numeric_matrix(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Selecciona variables numéricas, convierte formatos locales y filtra sectores vacíos."""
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

    # Filtrar sectores censales casi vacíos o completamente suprimidos por sigilo ('X')
    row_missing_frac = num_df.isna().mean(axis=1)
    valid_mask = row_missing_frac <= MAX_ROW_MISSING_FRAC
    dropped_rows = int((~valid_mask).sum())
    num_df = num_df.loc[valid_mask].copy()
    meta_df = df.loc[valid_mask, df.columns[:META_COL_COUNT]].copy()

    # Eliminar columnas totalmente nulas o con varianza cero
    stds = num_df.std(skipna=True)
    keep_cols = stds[stds > 0].index.tolist()
    dropped_cols = [c for c in num_df.columns if c not in keep_cols]
    num_df = num_df[keep_cols]

    print(
        f"[2/5] Limpieza completada: {num_df.shape[0]:,} sectores válidos "
        f"({dropped_rows:,} descartados por >{int(MAX_ROW_MISSING_FRAC*100)}% faltantes), "
        f"{num_df.shape[1]} variables activas (eliminadas sin varianza: {dropped_cols})"
    )
    return num_df, meta_df


def run_pca_pipeline(
    num_df: pd.DataFrame,
) -> tuple[PCA, np.ndarray, pd.DataFrame]:
    """Imputa faltantes (mediana), estandariza (z-score) y ajusta PCA completo."""
    imputer = SimpleImputer(strategy="median")
    X_imputed = imputer.fit_transform(num_df.to_numpy(dtype=np.float64))

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imputed)

    pca = PCA()
    scores = pca.fit_transform(X_scaled)

    n_comp = pca.n_components_
    variance_df = pd.DataFrame(
        {
            "componente": [f"PC{i}" for i in range(1, n_comp + 1)],
            "numero_componente": np.arange(1, n_comp + 1),
            "autovalor_varianza": pca.explained_variance_,
            "proporcion_varianza": pca.explained_variance_ratio_,
            "porcentaje_varianza": pca.explained_variance_ratio_ * 100.0,
            "proporcion_acumulada": np.cumsum(pca.explained_variance_ratio_),
            "porcentaje_acumulado": np.cumsum(pca.explained_variance_ratio_) * 100.0,
        }
    )

    k80 = int(np.searchsorted(variance_df["proporcion_acumulada"], 0.80) + 1)
    k90 = int(np.searchsorted(variance_df["proporcion_acumulada"], 0.90) + 1)
    k95 = int(np.searchsorted(variance_df["proporcion_acumulada"], 0.95) + 1)
    kaiser = int((pca.explained_variance_ >= 1.0).sum())
    print(
        f"[3/5] PCA ajustado ({n_comp} componentes). "
        f"PC1={variance_df.loc[0, 'porcentaje_varianza']:.2f}%, "
        f"PC2={variance_df.loc[1, 'porcentaje_varianza']:.2f}%, "
        f"PC3={variance_df.loc[2, 'porcentaje_varianza']:.2f}% | "
        f"80%={k80} PCs, 90%={k90} PCs, 95%={k95} PCs, Kaiser(λ≥1)={kaiser} PCs"
    )
    return pca, scores, variance_df


def plot_explained_variance(variance_df: pd.DataFrame, out_path: Path) -> None:
    """Genera la gráfica principal de proporciones de varianza explicada (detalle + espectro completo)."""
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

    # Panel A: Primeros N componentes (barras individuales + curva acumulada)
    top_n = min(TOP_BAR_COMPONENTS, len(variance_df))
    sub = variance_df.iloc[:top_n]
    x = sub["numero_componente"].to_numpy()
    ind_pct = sub["porcentaje_varianza"].to_numpy()
    cum_pct = sub["porcentaje_acumulado"].to_numpy()

    bars = ax1.bar(
        x,
        ind_pct,
        color="#2B6CB0",
        alpha=0.88,
        edgecolor="#1A365D",
        linewidth=0.6,
        label="Varianza individual (%)",
    )
    ax1.set_xlabel("Componente Principal")
    ax1.set_ylabel("Varianza explicada individual (%)", color="#1A365D")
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
        label="Varianza acumulada (%)",
    )
    ax1_twin.set_ylabel("Varianza explicada acumulada (%)", color="#9C4221")
    ax1_twin.tick_params(axis="y", labelcolor="#9C4221")
    ax1_twin.set_ylim(0, 105)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_twin.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="center right", frameon=True, facecolor="white", framealpha=0.9)
    ax1.set_title(f"Primeros {top_n} Componentes Principales")

    # Panel B: Espectro completo (todos los componentes) y umbrales 80/90/95%
    x_all = variance_df["numero_componente"].to_numpy()
    cum_all = variance_df["porcentaje_acumulado"].to_numpy()
    ind_all = variance_df["porcentaje_varianza"].to_numpy()

    ax2.plot(x_all, cum_all, color="#DD6B20", linewidth=2.2, label="Varianza acumulada (%)")
    ax2.fill_between(x_all, cum_all, color="#FBD38D", alpha=0.25)

    ax2_twin = ax2.twinx()
    ax2_twin.spines["top"].set_visible(False)
    ax2_twin.plot(x_all, ind_all, color="#2B6CB0", linewidth=1.4, alpha=0.85, label="Scree individual (%)")
    ax2_twin.set_ylabel("Varianza individual (%)", color="#1A365D")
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

    ax2.set_xlabel(f"Número de Componente Principal (1 a {len(x_all)})")
    ax2.set_ylabel("Varianza acumulada (%)", color="#9C4221")
    ax2.tick_params(axis="y", labelcolor="#9C4221")
    ax2.set_ylim(0, 108)
    ax2.set_xlim(1, len(x_all))
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.set_title("Curva Acumulada y Espectro Completo")

    h3, l3 = ax2.get_legend_handles_labels()
    h4, l4 = ax2_twin.get_legend_handles_labels()
    ax2.legend(h3 + h4, l3 + l4, loc="center right", frameon=True, facecolor="white", framealpha=0.9)

    fig.suptitle(
        "PCA — Proporción de Varianza Explicada por Componente Principal (SC2022 RMSPO)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"[4/5] Gráfica de varianza guardada en: {out_path}")


def plot_pc1_pc2_projection(
    scores: np.ndarray,
    meta_df: pd.DataFrame,
    variance_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Genera una gráfica de dispersión PC1 vs PC2 diferenciando sectores urbanos y rurales."""
    fig, ax = plt.subplots(figsize=(9.5, 6.8), dpi=200)
    fig.patch.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    situacao = meta_df["SITUACAO"].fillna("Sin dato").astype(str).to_numpy()
    palette = {"Urbana": "#2B6CB0", "Rural": "#38A169"}

    for label in np.unique(situacao):
        mask = situacao == label
        ax.scatter(
            scores[mask, 0],
            scores[mask, 1],
            s=6,
            alpha=0.35 if label == "Urbana" else 0.65,
            color=palette.get(label, "#718096"),
            label=f"{label} (n={mask.sum():,})",
            edgecolors="none",
        )

    pc1_pct = variance_df.loc[0, "porcentaje_varianza"]
    pc2_pct = variance_df.loc[1, "porcentaje_varianza"]
    ax.axhline(0, color="#CBD5E0", linewidth=0.8, linestyle="--")
    ax.axvline(0, color="#CBD5E0", linewidth=0.8, linestyle="--")
    ax.set_xlabel(f"PC1 ({pc1_pct:.2f}% de varianza)")
    ax.set_ylabel(f"PC2 ({pc2_pct:.2f}% de varianza)")
    ax.set_title("Proyección de Sectores Censales en PC1 vs PC2")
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
    """Exporta CSVs de varianza y cargas (loadings), además de un resumen en texto."""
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
        "descripcion",
        [var_descriptions.get(v, "") for v in feature_names],
    )
    loadings_csv = output_dir / "pca_cargas_componentes.csv"
    loadings_df.to_csv(loadings_csv, index=False, encoding="utf-8-sig")

    # Identificar variables más influyentes en PC1, PC2 y PC3
    summary_lines = [
        "=== Resumen Análisis PCA — SC2022_RMSPO_CEM_V1 ===",
        f"Sectores censales analizados: {n_rows:,}",
        f"Variables numéricas activas: {len(feature_names)}",
        f"Componentes calculados: {pca.n_components_}",
        "",
        "Varianza explicada (Primeros 10 componentes):",
    ]
    for _, row in variance_df.head(10).iterrows():
        summary_lines.append(
            f"  {row['componente']:>4s}: {row['porcentaje_varianza']:6.2f}% "
            f"(acumulado: {row['porcentaje_acumulado']:6.2f}%, λ={row['autovalor_varianza']:.3f})"
        )

    for thresh in (80, 90, 95):
        k = int(np.searchsorted(variance_df["porcentaje_acumulado"], thresh) + 1)
        summary_lines.append(f"Componentes necesarios para {thresh}% de varianza: {k}")

    summary_lines.append("")
    for pc_idx in range(min(3, n_top_loadings)):
        pc_name = f"PC{pc_idx + 1}"
        top_vars = loadings_df.reindex(
            loadings_df[pc_name].abs().sort_values(ascending=False).index
        ).head(8)
        summary_lines.append(f"Top 8 variables por magnitud de carga en {pc_name}:")
        for _, vrow in top_vars.iterrows():
            summary_lines.append(
                f"  {vrow['variable']:>8s} ({vrow[pc_name]:+.4f}): {vrow['descripcion']}"
            )
        summary_lines.append("")

    summary_path = output_dir / "pca_resumen.txt"
    summary_path.write_text("\n".join(summary_lines), encoding="utf-8")
    print(f"[5/5] Tablas y resumen exportados en: {output_dir.resolve()}")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df, var_descriptions = load_workbook_sheets(INPUT_XLSX)
    num_df, meta_df = prepare_numeric_matrix(df)
    pca, scores, variance_df = run_pca_pipeline(num_df)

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


if __name__ == "__main__":
    main()
