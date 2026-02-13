# SONA 2025 vs 2026 — Comparative Semantic Analysis (Extended)

Runs the same analysis on **SONA 2025** and **SONA 2026** PDFs, then produces comparative visuals.

## Plot rule
- **Bar charts**: grouped bars (2025 vs 2026)
- **Other charts**: two plots side-by-side (2025 left, 2026 right)

## One-command build
```bash
make report
```

## Setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
make report
```

## Outputs
- Figures: `outputs/figures/`
- Tables: `outputs/tables/`
- Report: `outputs/reports/SONA_2025_2026_semantic_comparison_report.pdf`

## Notes
- **Sentiment** uses VADER when installed; otherwise a small fallback lexicon is used.
- **Named entities** are extracted via a lightweight heuristic (PERSON/ORG/PLACE) so the build stays fast and dependency-light.
