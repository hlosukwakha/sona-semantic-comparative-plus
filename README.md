# SONA 2025 vs 2026 — Comparative Semantic Analysis 

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Make](https://img.shields.io/badge/Make-automation-6D00CC?logo=gnu&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-notebooks-F37626?logo=jupyter&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-data%20frames-150458?logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-arrays-013243?logo=numpy&logoColor=white)
![scikit--learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![matplotlib](https://img.shields.io/badge/matplotlib-plots-11557C?logo=python&logoColor=white)
![NetworkX](https://img.shields.io/badge/NetworkX-graphs-2C2C2C)
![ReportLab](https://img.shields.io/badge/ReportLab-PDF-0A66C2)
![WordCloud](https://img.shields.io/badge/wordcloud-visualisation-8A2BE2)
![VADER](https://img.shields.io/badge/VADER-sentiment-222222)

### Blog:
https://thecloudsupportengineer.com/reading-the-state-of-the-nation-with-large-small-models-sona-2025-vs-2026/

A GitHub-ready pipeline to run the **same semantic analyses** on:

- `SONA_2025_Speech.pdf`
- `SONA_2026_Speech.pdf`

…and produce **comparative outputs** with a consistent plotting rule:

- **Bar charts** → **grouped bars** (2025 vs 2026 side-by-side *within* each category)
- **Non-bar charts** → **two panels side-by-side** (2025 left, 2026 right)

---

## What you get

### Comparative visuals (PNG)
- **Top terms / Top bigrams** *(grouped bars)*
- **Word clouds** *(side-by-side)*
- **Sentiment trajectories** *(side-by-side; VADER when available, fallback otherwise)*
- **Policy-area emphasis**
  - totals *(grouped bars)*
  - trajectories *(side-by-side)*
- **Topic drift (LDA)** *(side-by-side)*
- **Concept “mind map” networks** *(side-by-side)*
- **Named-entity frequency** *(grouped bars)* for **PERSON / ORG / PLACE** (fast heuristic extractor)

### Tables (CSV)
Generated alongside the figures for auditability and reuse.

### A PDF report
A snapshot PDF that embeds all key figures:
`outputs/reports/SONA_2025_2026_semantic_comparison_report.pdf`

---

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
make report
```

That’s it. The pipeline will:
1. Extract both PDFs → `data/processed/sona_2025.txt`, `data/processed/sona_2026.txt`
2. Run comparative analysis → `outputs/figures/*`, `outputs/tables/*`
3. Build the PDF report → `outputs/reports/*`

---

## Commands

### One-command report build
```bash
make report
```

### Run steps manually
```bash
make extract
make analyze
make report
```

### Run notebooks (optional)
```bash
jupyter lab
```

---

## Outputs

- Figures: `outputs/figures/`
- Tables: `outputs/tables/`
- Report: `outputs/reports/SONA_2025_2026_semantic_comparison_report.pdf`

---

## Project tree

```text
sona-semantic-comparative-plus/
├── data/
│   ├── processed/
│       ├── sona_2025.txt
│       └── sona_2026.txt
│   └── raw/
│       ├── SONA_2025_Speech.pdf
│       └── SONA_2026_Speech.pdf
├── notebooks/
│   ├── 01_extract_both.ipynb
│   ├── 02_compare_corpus_stats.ipynb
│   ├── 03_compare_topics_network.ipynb
│   └── 04_sentiment_ner_policy.ipynb
├── outputs/
│   ├── figures/
│       ├── concept_mindmap_2025_2026.png
│       ├── entities_ORG_2025_vs_2026.png
│       ├── entities_PERSON_2025_vs_2026.png
│       ├── entities_PLACE_2025_vs_2026.png
│       ├── lexical_diversity_ttr_2025_vs_2026.png
│       ├── policy_area_totals_2025_vs_2026.png
│       ├── policy_area_trajectories_2025_2026.png
│       ├── sentiment_trajectory_2025_2026.png
│       ├── top_bigrams_2025_vs_2026.png
│       ├── top_terms_2025_vs_2026.png
│       ├── topic_drift_2025_2026.png
│       └── wordcloud_2025_2026.png
│   ├── reports/
│       └── SONA_2025_2026_semantic_comparison_report.pdf
│   └── tables/
│       ├── entities_2025.csv
│       ├── entities_2026.csv
│       ├── entities_ORG_2025_2026.csv
│       ├── entities_PERSON_2025_2026.csv
│       ├── entities_PLACE_2025_2026.csv
│       ├── policy_area_totals_2025_2026.csv
│       ├── section_stats_2025_2026.csv
│       ├── sentiment_trajectory_2025_2026.csv
│       ├── top_bigrams_2025_vs_2026.csv
│       ├── top_terms_2025_vs_2026.csv
│       ├── topics_2025.csv
│       └── topics_2026.csv
├── src/
│   └── sona_sa/
│       ├── __pycache__/
│       ├── __init__.py
│       ├── analysis.py
│       ├── cli.py
│       ├── extract.py
│       └── report.py
├── tests/
│   └── test_imports.py
├── Makefile
├── requirements.txt
├── pyproject.toml
├── LICENSE
└── README.md
```

---

## Method notes (high level)

- **Token stats & n-grams**: `CountVectorizer` with stopword filtering
- **Topics**: LDA over paragraph “documents”
- **Mind map / concept network**: co-occurrence edges across sentences (thresholded)
- **Sentiment**: VADER compound score per paragraph (smoothed)
- **Policy areas**: keyword-based classifier per paragraph (totals + trajectories)
- **Named entities**: lightweight heuristic extractor of capitalized phrases, classified into PERSON/ORG/PLACE

---

## License
MIT
