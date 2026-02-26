"""
data_prep.py
Laedt, standardisiert und validiert die Happiness-Datensaetze.
Wird von analysis.py und app.py gemeinsam genutzt.
"""
from __future__ import annotations
import pandas as pd
from typing import List

# ── Zielschema ───────────────────────────────────────────────
RELEVANT_COLS = [
    "Country", "Year", "Score",
    "GDP per capita", "Social support", "Healthy life expectancy",
    "Freedom to make life choices", "Generosity", "Perceptions of corruption",
]

# Originalspalten -> Zielspalten
RENAME_MAP = {
    "Country or region":              "Country",
    "Happiness Score":                "Score",
    "Overall rank":                   "Rank",
}

# Laendernamen vereinheitlichen (fuer plotly choropleth)
NAME_FIX = {
    "Congo (Brazzaville)":    "Congo",
    "Congo (Kinshasa)":       "Democratic Republic of the Congo",
    "Cote d'Ivoire":          "Cote d'Ivoire",
    "Ivory Coast":            "Cote d'Ivoire",
    "Russian Federation":     "Russia",
    "United States":          "United States of America",
    "Iran":                   "Iran, Islamic Republic of",
    "Bolivia":                "Bolivia (Plurinational State of)",
    "Tanzania":               "United Republic of Tanzania",
    "Syria":                  "Syrian Arab Republic",
}


# ── Interne Hilfsfunktionen ──────────────────────────────────
def _read_csv_safely(path: str) -> pd.DataFrame:
    """Robustes Einlesen mit Encoding-Fallback."""
    try:
        return pd.read_csv(path)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin-1")
    except FileNotFoundError:
        return pd.DataFrame()


def _standardize_columns(df: pd.DataFrame, year: int | None = None) -> pd.DataFrame:
    """Bringt Spaltennamen und Typen in ein konsistentes Format."""
    if df.empty:
        return df

    df = df.rename(columns=RENAME_MAP)

    if "Year" not in df.columns:
        df["Year"] = year if year is not None else pd.NA

    keep = [c for c in RELEVANT_COLS if c in df.columns]
    df = df[keep].copy()

    df["Year"] = pd.to_numeric(df["Year"], errors="coerce").astype("Int64")

    num_cols = [c for c in RELEVANT_COLS if c not in ("Country", "Year")]
    for c in num_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    if "Country" in df.columns:
        df["Country"] = df["Country"].astype(str).str.strip()
        df["Country"] = df["Country"].replace(NAME_FIX)

    return df


# ── Oeffentliche API ─────────────────────────────────────────
def load_data(
    path_combined: str = "Datensatz_Glueck_2018-2019.csv",
    path_2018:     str = "Datensatz_Glueck_2018.csv",
    path_2019:     str = "Datensatz_Glueck_2019.csv",
) -> pd.DataFrame:
    """
    Laedt bevorzugt die kombinierte Datei.
    Fallback: 2018 + 2019 einzeln einlesen und zusammenfuehren.
    """
    df_comb = _read_csv_safely(path_combined)
    if not df_comb.empty:
        df_comb = _standardize_columns(df_comb)

    df18 = _read_csv_safely(path_2018)
    if not df18.empty:
        df18 = _standardize_columns(df18, year=2018)

    df19 = _read_csv_safely(path_2019)
    if not df19.empty:
        df19 = _standardize_columns(df19, year=2019)

    # Entscheidungslogik
    if not df_comb.empty and {"Country", "Score"}.issubset(df_comb.columns):
        df = df_comb.copy()
    else:
        frames = [x for x in [df18, df19] if not x.empty]
        if not frames:
            raise FileNotFoundError(
                "Keine CSV geladen. Pruefe Dateinamen/Pfade."
            )
        df = pd.concat(frames, ignore_index=True)

    missing = [c for c in ("Country", "Year", "Score") if c not in df.columns]
    if missing:
        raise ValueError(f"Fehlende Pflichtspalten: {missing}")

    # Deduplikation
    df = (df.sort_values(["Country", "Year"])
            .drop_duplicates(["Country", "Year"], keep="last"))

    return df.reset_index(drop=True)


def validate(df: pd.DataFrame) -> List[str]:
    """Einfache Qualitaetspruefungen."""
    issues: List[str] = []

    na_counts = df.isna().sum()
    na_problem = na_counts[na_counts > 0]
    if not na_problem.empty:
        issues.append(
            f"Fehlende Werte in: {', '.join(na_problem.index.tolist())}"
        )

    if "Score" in df.columns:
        if df["Score"].min() < 0 or df["Score"].max() > 10:
            issues.append("Score liegt ausserhalb des erwarteten Bereichs [0, 10].")

    return issues


def get_numeric_cols(df: pd.DataFrame) -> List[str]:
    """Numerische Spalten laut Zielschema (ohne Country/Year)."""
    return [c for c in RELEVANT_COLS if c in df.columns and c not in ("Country", "Year")]
