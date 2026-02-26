"""
analysis.py
Statistische Analyse: Korrelation, OLS, VIF, PCA, Cook's Distance, Slopegraph.
Ausfuehren: python analysis.py
"""
from __future__ import annotations
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
from sklearn.decomposition import PCA

from happiness_data_prep import load_data, validate, RELEVANT_COLS


# ── Hilfsfunktionen ──────────────────────────────────────────
def _save_ols_summary(ols_model, path: str = "ols_summary.txt") -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(ols_model.summary().as_text())


def _plot_corr_heatmap(corr: pd.DataFrame, out_path: str = "korrelationsmatrix.png") -> None:
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(corr, interpolation="nearest", vmin=-1, vmax=1, cmap="RdBu_r")
    plt.colorbar(im, ax=ax)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr.index)))
    ax.set_yticklabels(corr.index)
    ax.set_title("Korrelationsmatrix (2018-2019)")
    for i in range(corr.shape[0]):
        for j in range(corr.shape[1]):
            ax.text(j, i, f"{corr.values[i, j]:.2f}",
                    ha="center", va="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()
    print(f"Heatmap gespeichert: {out_path}")


def _slopegraph_changes(df: pd.DataFrame, out_path: str = "slopegraph_changes.png") -> None:
    piv = df.pivot_table(index="Country", columns="Year", values="Score", aggfunc="mean")
    if not {2018, 2019}.issubset(piv.columns):
        print("Slopegraph: Beide Jahre benoetigt.")
        return
    piv = piv.dropna(subset=[2018, 2019]).sort_values(2019)
    if piv.empty:
        return
    plt.figure(figsize=(8, max(6, len(piv) * 0.08)))
    for _, row in piv.iterrows():
        plt.plot([2018, 2019], [row[2018], row[2019]], marker="o", linewidth=0.7, alpha=0.7)
    plt.xticks([2018, 2019])
    plt.xlabel("Jahr")
    plt.ylabel("Happiness-Score")
    plt.title("Aenderung des Happiness-Score 2018 → 2019 (je Land)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()
    print(f"Slopegraph gespeichert: {out_path}")


# ── Hauptanalyse ─────────────────────────────────────────────
def main() -> None:
    # 1) Daten laden & validieren
    df = load_data()
    issues = validate(df)
    if issues:
        print("Datenwarnungen:")
        for w in issues:
            print(" -", w)
        print()

    num_cols = [c for c in RELEVANT_COLS if c in df.columns and c not in ("Country", "Year")]

    # 2) Korrelationsmatrix
    corr = df[num_cols].corr().round(3)
    print("Korrelationsmatrix:")
    print(corr)
    _plot_corr_heatmap(corr)

    # 3) OLS mit robusten Standardfehlern (HC3)
    y = df["Score"]
    X_cols = [c for c in num_cols if c != "Score"]
    X = sm.add_constant(df[X_cols].copy())
    ols = sm.OLS(y, X, missing="drop").fit(cov_type="HC3")
    print("\nOLS-Zusammenfassung:")
    print(ols.summary())
    _save_ols_summary(ols)
    print("OLS-Report gespeichert: ols_summary.txt")

    # 4) VIF (Multikollinearitaet)
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    X_vif = sm.add_constant(df[X_cols].dropna())
    vifs = [
        (col, variance_inflation_factor(X_vif.values, i))
        for i, col in enumerate(X_vif.columns)
        if col != "const"
    ]
    vif_df = (pd.DataFrame(vifs, columns=["Variable", "VIF"])
                .sort_values("VIF", ascending=False))
    print("\nVIF (Multikollinearitaet):")
    print(vif_df.to_string(index=False))
    vif_df.to_csv("vif.csv", index=False)
    print("VIF gespeichert: vif.csv")

    # 5) PCA auf Haupttreiber
    drivers = [c for c in ["GDP per capita", "Social support", "Healthy life expectancy"]
               if c in df.columns]
    if len(drivers) >= 2:
        X_drv = df[drivers].dropna()
        X_drv_std = (X_drv - X_drv.mean()) / X_drv.std()
        pca = PCA(n_components=1, random_state=42)
        pca.fit(X_drv_std)
        print(f"\nPCA PC1 erklaerte Varianz (Treiber): "
              f"{pca.explained_variance_ratio_[0]:.3f}")

        df_pca = df.dropna(subset=["Score"] + drivers)
        X_pca_std = (df_pca[drivers] - X_drv.mean()) / X_drv.std()
        pc1 = pca.transform(X_pca_std)[:, 0]
        rest = [c for c in X_cols if c not in drivers]
        X2 = pd.DataFrame({"PC1": pc1}, index=df_pca.index)
        for r in rest:
            X2[r] = df_pca[r].values
        X2 = sm.add_constant(X2)
        ols_pca = sm.OLS(df_pca["Score"], X2, missing="drop").fit(cov_type="HC3")
        print("\nOLS mit PC1 statt einzelner Treiber:")
        print(ols_pca.summary())

    # 6) Slopegraph
    _slopegraph_changes(df)

    # 7) Cook's Distance
    try:
        infl = ols.get_influence()
        cooks = infl.cooks_distance[0]
        pd.Series(cooks, name="cooks_d").to_csv("cooks_distance.csv", index=False)
        print("Cook's Distance gespeichert: cooks_distance.csv")

        # Ausreisser ausgeben
        threshold = 4 / len(df)
        outlier_idx = np.where(cooks > threshold)[0]
        if len(outlier_idx):
            print(f"\nMoegliche Ausreisser (Cook's D > {threshold:.4f}):")
            print(df.iloc[outlier_idx][["Country", "Year", "Score"]].to_string(index=False))
    except Exception as e:
        print(f"Cook's Distance nicht berechnet: {e}")


if __name__ == "__main__":
    main()
