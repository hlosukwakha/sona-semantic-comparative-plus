from __future__ import annotations
from pathlib import Path
import textwrap

from reportlab.lib.pagesizes import A4, landscape
from reportlab.pdfgen import canvas
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader

from .analysis import run_comparative_analysis

FIGS = [
    ("Top terms (grouped bars)", "figures/top_terms_2025_vs_2026.png"),
    ("Top bigrams (grouped bars)", "figures/top_bigrams_2025_vs_2026.png"),
    ("Word clouds (side-by-side)", "figures/wordcloud_2025_2026.png"),
    ("Sentiment trajectory (side-by-side)", "figures/sentiment_trajectory_2025_2026.png"),
    ("Policy-area totals (grouped bars)", "figures/policy_area_totals_2025_vs_2026.png"),
    ("Policy-area trajectories (side-by-side)", "figures/policy_area_trajectories_2025_2026.png"),
    ("Topic drift (side-by-side)", "figures/topic_drift_2025_2026.png"),
    ("Concept networks (side-by-side)", "figures/concept_mindmap_2025_2026.png"),
    ("Lexical diversity (grouped bars)", "figures/lexical_diversity_ttr_2025_vs_2026.png"),
    ("Named entities — PERSON (grouped bars)", "figures/entities_PERSON_2025_vs_2026.png"),
    ("Named entities — ORG (grouped bars)", "figures/entities_ORG_2025_vs_2026.png"),
    ("Named entities — PLACE (grouped bars)", "figures/entities_PLACE_2025_vs_2026.png"),
]

def build_comparison_report(text_2025: str, text_2026: str, out_dir: Path) -> Path:
    run_comparative_analysis(text_2025=text_2025, text_2026=text_2026, out_dir=out_dir)

    report_dir = out_dir / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / "SONA_2025_2026_semantic_comparison_report.pdf"

    c = canvas.Canvas(str(report_path), pagesize=landscape(A4))
    width, height = landscape(A4)

    def add_title(title: str) -> None:
        c.setFont("Helvetica-Bold", 16)
        c.drawString(2*cm, height-2*cm, title)

    def add_para(t: str, y: float) -> float:
        c.setFont("Helvetica", 10)
        for line in textwrap.wrap(t, width=140):
            c.drawString(2*cm, y, line)
            y -= 12
        return y

    def add_image(path: Path, y: float, max_h: float = 14*cm) -> float:
        img = ImageReader(str(path))
        iw, ih = img.getSize()
        scale = min((width-4*cm)/iw, max_h/ih)
        w = iw*scale
        h = ih*scale
        x = (width-w)/2
        c.drawImage(img, x, y-h, w, h)
        return y-h-1*cm

    add_title("SONA 2025 vs 2026 — Comparative Semantic Snapshot (Extended)")
    y = height-3*cm
    y = add_para(
        "Plot rule: bar charts use grouped bars (2025 vs 2026), all other plots are side-by-side (2025 left, 2026 right). "
        "Sentiment uses VADER if installed. Entities are extracted via a lightweight heuristic (PERSON/ORG/PLACE).",
        y-10,
    )
    c.showPage()

    for title, rel in FIGS:
        add_title(title)
        y = height-3*cm
        p = out_dir / rel
        if p.exists():
            y = add_image(p, y)
        else:
            y = add_para(f"[missing plot] {p}", y)
        c.showPage()

    c.save()
    return report_path
