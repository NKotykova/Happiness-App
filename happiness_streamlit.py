import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import numpy as np
from scipy.stats import gaussian_kde
import warnings
warnings.filterwarnings("ignore")

# --------------------------
# Seiteneinstellungen
# --------------------------
st.set_page_config(
    page_title="World Happiness Dashboard",    
    layout="wide",
)
st.markdown("""
<style>
.stTabs [data-baseweb="tab-list"] {
    gap: 0px;
}
.stTabs [data-baseweb="tab"] {
    flex: 1;
    justify-content: center;
    font-size: 20px;
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)

# --------------------------
# Daten laden
# --------------------------
@st.cache_data
def load():
    try:
        from happiness_data_prep import load_data, RELEVANT_COLS
        df = load_data()
        return df[RELEVANT_COLS].dropna()
    except ModuleNotFoundError:
        df = pd.read_csv("Datensatz_Glueck_2018-2019.csv")
        df = df.rename(columns={"Country or region": "Country"})
        cols = ["Country", "Year", "Score", "GDP per capita", "Social support",
                "Healthy life expectancy", "Freedom to make life choices",
                "Generosity", "Perceptions of corruption"]
        return df[cols].dropna()

df = load()
NUM_COLS = [c for c in df.columns if c not in ("Country", "Year")]
DRIVER_CHOICES = [c for c in NUM_COLS if c != "Score"]

# --------------------------
# Plotly Template
# --------------------------
pio.templates["hm"] = pio.templates["plotly_white"]
pio.templates["hm"].layout.update(
    font=dict(family="sans-serif", size=14, color="#2c3e50"),
    hoverlabel=dict(bgcolor="white", font_size=13),
)
pio.templates.default = "hm"

VIRIDIS = ["#440154", "#31688e", "#35b779", "#fde725"]

# --------------------------
# Hilfsfunktionen
# --------------------------
def _delta_df(src):
    deltas = {}
    idx = None
    for col in NUM_COLS:
        piv = src.pivot_table(index="Country", columns="Year", values=col, aggfunc="mean")
        piv = piv[[2018, 2019]].dropna()
        idx = piv.index if idx is None else idx.intersection(piv.index)
        deltas[col] = piv[2019] - piv[2018]
    dfx = pd.DataFrame({"Country": idx})
    for col in NUM_COLS:
        dfx[col] = deltas[col].reindex(idx).values
    return dfx.reset_index(drop=True)

def filter_year(src, choice):
    if choice == "Δ 2018-2019":
        return _delta_df(src)
    if choice.startswith("ø"):
        return src.groupby("Country", as_index=False).mean(numeric_only=True)
    return src[src["Year"] == int(choice)].copy()

def analysis_text(dfx, col, is_delta):
    if col not in dfx.columns:
        return ""
    corr = dfx[[col, "Score"]].corr().iloc[0, 1]
    staerke = ("ein deutlicher" if abs(corr) > 0.5 else
               "ein merklicher" if abs(corr) > 0.25 else
               "ein leichter" if abs(corr) > 0.1 else "kaum ein")
    richtung = "positiver" if corr > 0 else "negativer" if corr < 0 else "kein klarer"
    if is_delta:
        bsp = (f"Wenn sich **{col}** erhöht, nimmt der Score meist zu." if corr > 0 else
               f"Wenn sich **{col}** erhöht, sinkt der Score eher." if corr < 0 else
               f"Änderungen in **{col}** hängen kaum mit dem Score zusammen.")
        return f"Zwischen **Δ {col}** und **Δ Score** besteht {staerke} {richtung} Zusammenhang. {bsp}"
    bsp = (f"Länder mit höherem **{col}** haben tendenziell einen höheren Score." if corr > 0 else
           f"Länder mit höherem **{col}** haben tendenziell einen niedrigeren Score." if corr < 0 else
           f"**{col}** zeigt kaum Zusammenhang mit dem Score.")
    return f"Zwischen **{col}** und dem Score besteht {staerke} {richtung} Zusammenhang. {bsp}"

# --------------------------
# Sidebar
# --------------------------
with st.sidebar:
    st.title(" World Happiness")
    st.markdown("---")
    year_choice = st.radio(
        "Ansicht",
        ["ø 2018-2019", "2018", "2019", "Δ 2018-2019"],
        index=0,
    )
    # intern mapping
    yc = "ø Jahr 2018-2019" if year_choice == "ø 2018-2019" else year_choice
    is_delta = yc == "Δ 2018-2019"

    st.markdown("---")
    st.markdown("**Einflussfaktor** *(für Tab Einflussfaktoren)*")
    x_col = st.selectbox("", DRIVER_CHOICES, index=0, label_visibility="collapsed")
    log_x = st.radio("x-Achse", ["Linear", "Logarithmisch"], horizontal=True)

    st.markdown("---")
    st.caption("World Happiness Report 2018/2019")

dfx = filter_year(df, yc)

# --------------------------
# Header + KPI
# --------------------------
st.markdown(f"<h1 style='text-align:center;color:#ffffff;font-size:32px;margin-bottom:4px'>World Happiness Dashboard</h1>", unsafe_allow_html=True)
st.markdown(
    "<p style='text-align:center;font-size:14px;font-weight:700;color:#2c3e50;"
    "background:linear-gradient(135deg,#f5f7fa,#eaeef2);padding:12px;border-radius:10px'>"
    "Wie verändern sich die Zusammenhänge zwischen Glück und seinen Einflussfaktoren weltweit "
    "in 2018 und 2019 – und welche Rolle spielen Wohlstand, soziale Unterstützung und Gesundheit?"
    "</p>", unsafe_allow_html=True
)
st.markdown("")

# KPI
avg  = round(dfx["Score"].mean(), 3 if is_delta else 2)
tc   = dfx.loc[dfx["Score"].idxmax(), "Country"]
ts   = round(dfx["Score"].max(), 2)
bc   = dfx.loc[dfx["Score"].idxmin(), "Country"]
bs   = round(dfx["Score"].min(), 2)
n    = dfx["Country"].nunique()

k1, k2, k3, k4 = st.columns(4)
lbl = year_choice
if is_delta:
    k1.metric("Mittlere Änderung", avg)
    k2.metric("Größter Anstieg", f"{tc}", f"+{ts}")
    k3.metric("Größter Rückgang", f"{bc}", f"{bs}")
    k4.metric("Länder mit Daten", n)
else:
    k1.metric(f"Ø Score ({lbl})", avg)
    k2.metric(f"Glücklichstes Land ({lbl})", tc, ts)
    k3.metric(f"Unglücklichstes Land ({lbl})", bc, bs)
    k4.metric("Länder im Datensatz", n)

st.markdown("---")

# --------------------------
# Tabs
# --------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "Weltkarte",
    "Verteilung & Korrelation",
    "Einflussfaktoren",
    "Ranking & Veränderungen",
])

# ── TAB 1: Weltkarte ─────────────────────────────────────────
with tab1:
    if year_choice == "ø 2018-2019":
        st.info("Durchschnittliche Weltsicht: Nordeuropa und Ozeanien führen, Sub-Sahara-Afrika bildet das Schlusslicht.")
    elif year_choice == "2018":
        st.info("2018: Finnland debütiert als Nummer 1.")
    elif year_choice == "2019":
        st.info("2019: Finnland verteidigt den Spitzenplatz. Afghanistan rutscht auf den letzten Platz.")
    else:
        st.info("Veränderungskarte: Rot = Score gestiegen, Blau = Score gesunken.")

    if is_delta:
        fig = px.choropleth(dfx, locations="Country", locationmode="country names",
                            color="Score", hover_name="Country",
                            color_continuous_scale="RdBu_r",
                            title="Δ Happiness-Score (2019-2018)")
        fig.update_coloraxes(cmid=0)
    else:
        fig = px.choropleth(dfx, locations="Country", locationmode="country names",
                            color="Score", hover_name="Country",
                            color_continuous_scale="Viridis",
                            title="Happiness-Score weltweit")
    st.plotly_chart(fig, use_container_width=True)

# ── TAB 2: Verteilung & Korrelation ──────────────────────────
with tab2:
    if is_delta:
        st.info("Die meisten Länder verändern sich kaum (Δ nahe 0). Starke Ausreißer sind selten.")
    else:
        st.info("Die Verteilung ist rechtsschief – die meisten Länder liegen im mittleren Bereich (4–6).")

    col_h, col_c = st.columns(2)
    with col_h:
        fig_h = go.Figure()
        fig_h.add_trace(go.Histogram(x=dfx["Score"], nbinsx=20, name="Verteilung",
                                     marker_color="#31688e", opacity=0.65, histnorm="probability density"))
        kde   = gaussian_kde(dfx["Score"])
        kde_x = np.linspace(dfx["Score"].min(), dfx["Score"].max(), 200)
        fig_h.add_trace(go.Scatter(x=kde_x, y=kde(kde_x), mode="lines",
                                   name="Dichtekurve", line=dict(color="#35b779", width=2)))
        fig_h.update_layout(
            title="Score-Verteilung" if not is_delta else "Verteilung der Änderungen (Δ)",
            xaxis_title="Δ Score" if is_delta else "Happiness Score",
            yaxis_title="Dichte", bargap=0.1, barmode="overlay",
            legend=dict(orientation="h", y=-0.25, x=0.5, xanchor="center"),
        )
        st.plotly_chart(fig_h, use_container_width=True)
        st.markdown("- Zuwachs bei Wohlstand und sozialer Unterstützung bringt Zuwachs im Score")
        st.markdown("- Glück ist weltweit ungleich verteilt")

    with col_c:
        corr  = dfx[NUM_COLS].corr().round(2)
        title = "Korrelationsmatrix (Δ)" if is_delta else "Korrelationsmatrix"
        fig_c = px.imshow(corr, text_auto=True, zmin=-1, zmax=1,
                          color_continuous_scale="RdBu_r", aspect="auto", title=title)
        st.plotly_chart(fig_c, use_container_width=True)

# ── TAB 3: Einflussfaktoren ───────────────────────────────────
with tab3:
    if is_delta:
        st.info("Bei Veränderungen zeigen fast alle Faktoren schwache Korrelationen – kurzfristige Score-Änderungen sind schwer vorherzusagen.")
    else:
        st.info("GDP und Social Support zeigen die stärkste positive Korrelation mit dem Score.")

    st.markdown("**Logarithmische Skala:** sinnvoll bei stark unterschiedlichen Werten (z.B. GDP) – komprimiert große Unterschiede. Linear: gleichmäßige Abstände.")

    cs = "RdBu_r" if is_delta else "Viridis"
    title_s = f"Δ Score vs. Δ {x_col}" if is_delta else f"Score vs. {x_col}"
    fig_s = px.scatter(dfx, x=x_col, y="Score", color="Score", trendline="ols",
                       color_continuous_scale=cs, title=title_s, hover_name="Country")
    if is_delta:
        fig_s.update_coloraxes(cmid=0)
    if log_x == "Logarithmisch":
        fig_s.update_xaxes(type="log")
    fig_s.update_traces(marker=dict(size=10, opacity=0.85, line=dict(width=0.5, color="white")))
    st.plotly_chart(fig_s, use_container_width=True)
    st.markdown(analysis_text(dfx, x_col, is_delta))

    st.markdown("---")
    st.markdown("**Bubble Charts** – Farbe = Happiness Score")

    bc1, bc2, bc3 = st.columns(3)
    with bc1:
        bx1 = st.selectbox("X", DRIVER_CHOICES, index=0, key="b1x")
        by1 = st.selectbox("Y", DRIVER_CHOICES, index=1, key="b1y")
        fb1 = px.scatter(dfx, x=bx1, y=by1, color="Score",
                         color_continuous_scale=cs, hover_name="Country", title=f"{bx1} vs {by1}")
        if is_delta: fb1.update_coloraxes(cmid=0)
        fb1.update_traces(marker=dict(size=9, opacity=0.8))
        st.plotly_chart(fb1, use_container_width=True)
    with bc2:
        bx2 = st.selectbox("X", DRIVER_CHOICES, index=2, key="b2x")
        by2 = st.selectbox("Y", DRIVER_CHOICES, index=3, key="b2y")
        fb2 = px.scatter(dfx, x=bx2, y=by2, color="Score",
                         color_continuous_scale=cs, hover_name="Country", title=f"{bx2} vs {by2}")
        if is_delta: fb2.update_coloraxes(cmid=0)
        fb2.update_traces(marker=dict(size=9, opacity=0.8))
        st.plotly_chart(fb2, use_container_width=True)
    with bc3:
        bx3 = st.selectbox("X", DRIVER_CHOICES, index=4, key="b3x")
        by3 = st.selectbox("Y", DRIVER_CHOICES, index=5, key="b3y")
        fb3 = px.scatter(dfx, x=bx3, y=by3, color="Score",
                         color_continuous_scale=cs, hover_name="Country", title=f"{bx3} vs {by3}")
        if is_delta: fb3.update_coloraxes(cmid=0)
        fb3.update_traces(marker=dict(size=9, opacity=0.8))
        st.plotly_chart(fb3, use_container_width=True)

# ── TAB 4: Ranking ────────────────────────────────────────────
with tab4:
    if is_delta:
        piv = df.pivot_table(index="Country", columns="Year", values="Score", aggfunc="mean")
        piv = piv[[2018, 2019]].dropna()
        piv["delta"] = (piv[2019] - piv[2018]).round(3)
        piv["abs_delta"] = piv["delta"].abs()
        top10 = piv.nlargest(10, "abs_delta").sort_values("delta")

        best  = piv["delta"].idxmax()
        worst = piv["delta"].idxmin()
        avg_d = round(piv["delta"].mean(), 3)

        st.info(f"Größter Anstieg: **{best}** (+{round(piv.loc[best,'delta'],3)})  |  "
                f"Größter Rückgang: **{worst}** ({round(piv.loc[worst,'delta'],3)})  |  "
                f"Mittlere globale Änderung: **{avg_d:+.3f}**")

        # Dumbbell
        fig_db = go.Figure()
        for _, row in top10.iterrows():
            color = "#35b779" if row["delta"] > 0 else "#e74c3c"
            fig_db.add_trace(go.Scatter(
                x=[row[2018], row[2019]], y=[row.name, row.name],
                mode="lines+markers+text",
                line=dict(color=color, width=2),
                marker=dict(size=10, color=["#31688e", "#90d743"]),
                text=[f"{row[2018]:.2f}", f"{row[2019]:.2f}"],
                textposition=["middle left", "middle right"],
                textfont=dict(size=10),
                showlegend=False,
                hovertemplate=f"<b>{row.name}</b><br>2018: {row[2018]:.2f}<br>2019: {row[2019]:.2f}<br>Δ: {row['delta']:+.3f}<extra></extra>",
            ))
        fig_db.update_layout(title="Top 10 Länder nach größter Veränderung (2018 vs 2019)",
                             xaxis_title="Happiness Score", height=420,
                             margin=dict(l=140, r=60, t=50, b=40))

        col_db, col_r = st.columns([3, 2])
        with col_db:
            st.plotly_chart(fig_db, use_container_width=True)
        with col_r:
            radar_country = st.selectbox("Land für Radar:", sorted(df["Country"].unique()),
                                         index=sorted(df["Country"].unique()).index(best))
            rows_r = df[df["Country"] == radar_country]
            r18 = rows_r[rows_r["Year"] == 2018][DRIVER_CHOICES].mean()
            r19 = rows_r[rows_r["Year"] == 2019][DRIVER_CHOICES].mean()
            fig_r = go.Figure()
            if not r18.isna().all():
                fig_r.add_trace(go.Scatterpolar(
                    r=r18.values.tolist() + [r18.values[0]],
                    theta=DRIVER_CHOICES + [DRIVER_CHOICES[0]],
                    fill="toself", name="2018",
                    line=dict(color="#31688e", width=2),
                    fillcolor="rgba(49,104,142,0.25)",
                ))
            if not r19.isna().all():
                fig_r.add_trace(go.Scatterpolar(
                    r=r19.values.tolist() + [r19.values[0]],
                    theta=DRIVER_CHOICES + [DRIVER_CHOICES[0]],
                    fill="toself", name="2019",
                    line=dict(color="#fde725", width=2),
                    fillcolor="rgba(253,231,37,0.25)",
                ))
            fig_r.update_layout(title=f"Faktorenprofil: {radar_country}",
                                polar=dict(radialaxis=dict(visible=True)),
                                height=380,
                                legend=dict(orientation="h", y=-0.15, x=0.5, xanchor="center"))
            st.plotly_chart(fig_r, use_container_width=True)

        # Faktor-Vergleich
        st.markdown("---")
        st.markdown("**Was unterscheidet Länder mit starkem Anstieg von Ländern mit starkem Rückgang?**")
        top5  = piv.nlargest(5,  "delta").index.tolist()
        flop5 = piv.nsmallest(5, "delta").index.tolist()
        rows_cmp = []
        for col in DRIVER_CHOICES:
            t_v = df[df["Country"].isin(top5)][col].mean()
            f_v = df[df["Country"].isin(flop5)][col].mean()
            diff = round(t_v - f_v, 3)
            rows_cmp.append({"Faktor": col, "Anstieg-Länder": round(t_v,3),
                              "Rückgang-Länder": round(f_v,3), "Differenz": diff})
        cmp_df = pd.DataFrame(rows_cmp)
        st.dataframe(cmp_df, use_container_width=True, hide_index=True)

    else:
        lbl = year_choice
        if year_choice == "ø 2018-2019":
            st.info("Stabile Hierarchie: Die Top-10 sind fast ausschließlich nordeuropäische Länder.")
        elif year_choice == "2018":
            st.info("2018: Finnland übernimmt erstmals Platz 1 von Norwegen.")
        else:
            st.info("2019: Die Top-5 bleiben unverändert. In der Mitte mehr Bewegung.")

        dfx2 = dfx.copy()
        dfx2["Score"] = dfx2["Score"].round(2)
        top10_r  = dfx2.nlargest(10,  "Score")[["Country","Score"]].reset_index(drop=True)
        flop10_r = dfx2.nsmallest(10, "Score")[["Country","Score"]].reset_index(drop=True)
        top10_r.index  += 1
        flop10_r.index += 1

        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"**Top 10 – {lbl}**")
            st.dataframe(top10_r, use_container_width=True)
        with c2:
            st.markdown(f"**Flop 10 – {lbl}**")
            st.dataframe(flop10_r, use_container_width=True)
