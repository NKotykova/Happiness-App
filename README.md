# World Happiness Dashboard

Interaktives Dashboard zur Analyse des World Happiness Reports 2018 und 2019.

Dieses Projekt wurde im Rahmen des Kurses **Datenvisualisierung** erstellt.

---

## Leitfrage

Wie verändern sich die Zusammenhänge zwischen Glück und seinen Einflussfaktoren weltweit in den Jahren 2018 und 2019 – und welche Rolle spielen Wohlstand, soziale Unterstützung und Gesundheit?

---

## Was das Dashboard zeigt

- **Weltkarte** – Happiness-Score je Land, nach Jahr filterbar
- **Verteilung & Korrelation** – Score-Verteilung mit Dichtekurve und Korrelationsmatrix
- **Einflussfaktoren** – Scatter- und Bubble-Charts für alle Faktoren mit Trendlinie
- **Ranking & Veränderungen** – Top/Flop Länder, Dumbbell-Chart und Radar-Chart für Faktorenprofile

---

## Ansichten

| Ansicht | Beschreibung |
|---|---|
| ø 2018-2019 | Durchschnitt beider Jahre |
| 2018 | Nur Daten aus 2018 |
| 2019 | Nur Daten aus 2019 |
| Δ 2018-2019 | Veränderung zwischen den Jahren |

---

## Projektstruktur

```
├── happiness_streamlit.py          # Streamlit-App (interaktives Dashboard)
├── happiness_analysis.py           # Statistische Analyse (OLS, VIF, PCA, Cook's Distance)
├── happiness_data_prep.py          # Daten laden & standardisieren
├── Datensatz_Glueck_2018-2019.csv  # Hauptdatensatz
├── happiness_requirements.txt      # Abhängigkeiten
└── happiness_gitignore             # Git-Konfiguration
```

---

## Technologien

- Python 3
- Streamlit
- Plotly
- Pandas
- NumPy
- SciPy

---

## Starten

```bash
pip install -r requirements.txt
streamlit run happiness_streamlit.py
```

---

## Datenquelle

World Happiness Report 2018 und 2019  
[https://worldhappiness.report](https://worldhappiness.report)

---

*Lernprojekt – Kurs Datenvisualisierung*
