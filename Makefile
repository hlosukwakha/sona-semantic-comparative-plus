.PHONY: help extract analyze report notebooks clean

PY?=python
PDF2025?=data/raw/SONA_2025_Speech.pdf
PDF2026?=data/raw/SONA_2026_Speech.pdf
TEXT2025?=data/processed/sona_2025.txt
TEXT2026?=data/processed/sona_2026.txt
OUT?=outputs

export PYTHONPATH:=$(shell pwd)/src

help:
	@echo "Targets: extract | analyze | report | notebooks | clean"

extract:
	$(PY) -m sona_sa.cli extract-all --pdf2025 $(PDF2025) --pdf2026 $(PDF2026) --outdir data/processed

analyze:
	$(PY) -m sona_sa.cli analyze --text2025 $(TEXT2025) --text2026 $(TEXT2026) --out $(OUT)

report: extract analyze
	$(PY) -m sona_sa.cli report --text2025 $(TEXT2025) --text2026 $(TEXT2026) --out $(OUT)

notebooks: extract
	jupyter nbconvert --to html --execute notebooks/01_extract_both.ipynb --output-dir $(OUT)/reports
	jupyter nbconvert --to html --execute notebooks/02_compare_corpus_stats.ipynb --output-dir $(OUT)/reports
	jupyter nbconvert --to html --execute notebooks/03_compare_topics_network.ipynb --output-dir $(OUT)/reports
	jupyter nbconvert --to html --execute notebooks/04_sentiment_ner_policy.ipynb --output-dir $(OUT)/reports

clean:
	rm -rf $(OUT)/figures/* $(OUT)/tables/* $(OUT)/reports/*
