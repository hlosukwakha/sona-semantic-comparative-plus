import argparse
from pathlib import Path

from .extract import extract_text_from_pdf, normalize_text
from .analysis import run_comparative_analysis
from .report import build_comparison_report

def _p(path: str) -> Path:
    return Path(path).expanduser().resolve()

def cmd_extract_all(args: argparse.Namespace) -> None:
    outdir = _p(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    pdf2025 = _p(args.pdf2025)
    pdf2026 = _p(args.pdf2026)

    txt2025 = outdir / "sona_2025.txt"
    txt2026 = outdir / "sona_2026.txt"

    raw_2025 = extract_text_from_pdf(pdf2025)
    raw_2026 = extract_text_from_pdf(pdf2026)

    txt2025.write_text(normalize_text(raw_2025, keep_newlines=True), encoding="utf-8")
    txt2026.write_text(normalize_text(raw_2026, keep_newlines=True), encoding="utf-8")

    print(f"[extract] wrote: {txt2025}")
    print(f"[extract] wrote: {txt2026}")

def cmd_analyze(args: argparse.Namespace) -> None:
    t25 = _p(args.text2025).read_text(encoding="utf-8")
    t26 = _p(args.text2026).read_text(encoding="utf-8")
    out = _p(args.out)
    out.mkdir(parents=True, exist_ok=True)
    run_comparative_analysis(text_2025=t25, text_2026=t26, out_dir=out)
    print(f"[analyze] outputs in: {out}")

def cmd_report(args: argparse.Namespace) -> None:
    t25 = _p(args.text2025).read_text(encoding="utf-8")
    t26 = _p(args.text2026).read_text(encoding="utf-8")
    out = _p(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rp = build_comparison_report(text_2025=t25, text_2026=t26, out_dir=out)
    print(f"[report] wrote: {rp}")

def main() -> None:
    parser = argparse.ArgumentParser(prog="sona-sa")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p0 = sub.add_parser("extract-all", help="Extract + clean text from both PDFs")
    p0.add_argument("--pdf2025", required=True)
    p0.add_argument("--pdf2026", required=True)
    p0.add_argument("--outdir", required=True)
    p0.set_defaults(func=cmd_extract_all)

    p1 = sub.add_parser("analyze", help="Run comparative analysis and generate figures/tables")
    p1.add_argument("--text2025", required=True)
    p1.add_argument("--text2026", required=True)
    p1.add_argument("--out", required=True)
    p1.set_defaults(func=cmd_analyze)

    p2 = sub.add_parser("report", help="Build comparison PDF report")
    p2.add_argument("--text2025", required=True)
    p2.add_argument("--text2026", required=True)
    p2.add_argument("--out", required=True)
    p2.set_defaults(func=cmd_report)

    args = parser.parse_args()
    args.func(args)

if __name__ == "__main__":
    main()
