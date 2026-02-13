from __future__ import annotations
import re
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS
from sklearn.decomposition import LatentDirichletAllocation
import networkx as nx

DEFAULT_STOP = set(ENGLISH_STOP_WORDS) | {
    "south","africa","african","fellow","we","will","must","year","years",
    "people","country","our","us","together"
}

def _normalize_for_vectorizer(s: str) -> str:
    s = s.lower()
    s = re.sub(r"\b(r\d+(\.\d+)?|usd|percent)\b", " ", s)
    s = re.sub(r"[^a-z\s\-]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def split_paragraphs(text: str) -> list[str]:
    paras = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    if len(paras) < 25:
        paras = [p.strip() for p in text.split("\n") if p.strip()]
    return paras

def _docs(text: str) -> list[str]:
    paras = split_paragraphs(text)
    return [_normalize_for_vectorizer(p) for p in paras if len(p) > 30]

def _top_ngrams(docs: list[str], ngram_range=(1,1), min_df=2, max_df=0.95, topn=30, stopwords=DEFAULT_STOP) -> pd.DataFrame:
    cv = CountVectorizer(stop_words=list(stopwords), ngram_range=ngram_range, min_df=min_df, max_df=max_df)
    X = cv.fit_transform(docs)
    vocab = np.array(cv.get_feature_names_out())
    counts = np.asarray(X.sum(axis=0)).ravel()
    idx = counts.argsort()[::-1][:topn]
    colname = "term" if ngram_range == (1,1) else "ngram"
    return pd.DataFrame({colname: vocab[idx], "count": counts[idx]})

def plot_grouped_bars(df25: pd.DataFrame, df26: pd.DataFrame, label_col: str, title: str, out_path: Path, topn: int = 20, x_label: str = "Count") -> pd.DataFrame:
    d25 = df25.rename(columns={"count":"count_2025"})
    d26 = df26.rename(columns={"count":"count_2026"})
    merged = pd.merge(d25, d26, on=label_col, how="outer").fillna(0)
    merged["combined"] = merged["count_2025"] + merged["count_2026"]
    merged = merged.sort_values("combined", ascending=False).head(topn)
    merged = merged.sort_values("combined")

    y = np.arange(len(merged))
    h = 0.4
    plt.figure(figsize=(11,7))
    plt.barh(y - h/2, merged["count_2025"], height=h, label="2025")
    plt.barh(y + h/2, merged["count_2026"], height=h, label="2026")
    plt.yticks(y, merged[label_col])
    plt.xlabel(x_label)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    return merged.drop(columns=["combined"])

# -----------------------------
# Topics
# -----------------------------
def lda_model(docs: list[str], n_topics: int = 7, topn: int = 10, stopwords=DEFAULT_STOP):
    tf = CountVectorizer(stop_words=list(stopwords), min_df=3, max_df=0.8)
    X = tf.fit_transform(docs)
    terms = np.array(tf.get_feature_names_out())
    lda = LatentDirichletAllocation(n_components=n_topics, random_state=42, learning_method="batch")
    doc_topic = lda.fit_transform(X)
    topic_rows = []
    for i in range(n_topics):
        comp = lda.components_[i]
        idx = comp.argsort()[::-1][:topn]
        topic_rows.append({"topic": f"Topic {i+1}", "top_terms": ", ".join(terms[idx])})
    topics_df = pd.DataFrame(topic_rows)
    return doc_topic, topics_df

def plot_topic_drift_side_by_side(doc_topic_25, doc_topic_26, out_path: Path):
    n_topics = doc_topic_25.shape[1]
    roll25 = pd.DataFrame(doc_topic_25, columns=[f"T{i+1}" for i in range(n_topics)]).rolling(window=15, min_periods=1).mean()
    roll26 = pd.DataFrame(doc_topic_26, columns=[f"T{i+1}" for i in range(n_topics)]).rolling(window=15, min_periods=1).mean()

    fig, axes = plt.subplots(1, 2, figsize=(14,5), sharey=True)
    for col in roll25.columns:
        axes[0].plot(roll25.index, roll25[col])
        axes[1].plot(roll26.index, roll26[col])
    axes[0].set_title("2025 Topic drift (LDA)")
    axes[1].set_title("2026 Topic drift (LDA)")
    for ax in axes:
        ax.set_xlabel("Paragraph index")
    axes[0].set_ylabel("Topic proportion")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)

# -----------------------------
# Concept networks
# -----------------------------
def build_concept_graph(text: str) -> nx.Graph:
    sentences = re.split(r"(?<=[\.\?\!])\s+", re.sub(r"\s+", " ", text))
    sent_norm = [_normalize_for_vectorizer(s) for s in sentences if s.strip()]

    seed_terms = [
        "economy","growth","jobs","poverty","cost","living",
        "state","government","public","service","municipalities",
        "infrastructure","investment","energy","electricity","eskom","load shedding",
        "water","ports","rail","transnet",
        "education","skills","youth","health","nhi","housing",
        "crime","police","gun","violence","corruption",
        "climate","transition","renewable","digital","identity","visa","tourism",
        "g20","continent","peace","drc","ukraine","palestine","immigration","border"
    ]
    text_norm = _normalize_for_vectorizer(text)
    seed_terms = [t for t in seed_terms if re.search(rf"\b{re.escape(t)}\b", text_norm)]

    co = Counter()
    for s in sent_norm:
        present = sorted({t for t in seed_terms if re.search(rf"\b{re.escape(t)}\b", s)})
        for i in range(len(present)):
            for j in range(i+1, len(present)):
                co[(present[i], present[j])] += 1

    G = nx.Graph()
    for (a,b), w in co.items():
        if w >= 2:
            G.add_edge(a,b,weight=w)
    return G

def plot_concept_network_side_by_side(text_2025: str, text_2026: str, out_path: Path):
    G25 = build_concept_graph(text_2025)
    G26 = build_concept_graph(text_2026)

    def largest_subgraph(G):
        if G.number_of_nodes() == 0:
            return G
        comp = max(nx.connected_components(G), key=len)
        return G.subgraph(comp).copy()

    H25 = largest_subgraph(G25)
    H26 = largest_subgraph(G26)

    fig, axes = plt.subplots(1, 2, figsize=(14,6))
    for ax, H, title in [(axes[0], H25, "2025 Concept network"), (axes[1], H26, "2026 Concept network")]:
        ax.axis("off")
        ax.set_title(title)
        if H.number_of_nodes() == 0:
            ax.text(0.5, 0.5, "No edges (threshold too high)", ha="center", va="center")
            continue
        pos = nx.spring_layout(H, seed=42, k=0.55)
        deg = dict(H.degree())
        sizes = [250 + 200*deg[n] for n in H.nodes()]
        weights = [H[u][v]["weight"] for u,v in H.edges()]
        widths = [0.8 + 0.8*w for w in weights]
        nx.draw_networkx_edges(H, pos, ax=ax, width=widths, alpha=0.7)
        nx.draw_networkx_nodes(H, pos, ax=ax, node_size=sizes, alpha=0.9)
        nx.draw_networkx_labels(H, pos, ax=ax, font_size=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

# -----------------------------
# Lexical diversity (bar => grouped)
# -----------------------------
def section_stats(text: str, stopwords=DEFAULT_STOP, max_blocks: int = 8) -> pd.DataFrame:
    raw_lower = text.lower()
    marker = "we want a nation"
    parts = raw_lower.split(marker)

    labels = ["Intro & framing"] + [f"We want a nation block {i}" for i in range(1, min(max_blocks, len(parts)))]
    section_texts = [parts[0]] + [marker + p for p in parts[1:max_blocks]]

    def tokens(s: str) -> list[str]:
        s = _normalize_for_vectorizer(s)
        return [t for t in s.split() if t not in stopwords and len(t) > 2]

    rows = []
    for lab, sec in zip(labels, section_texts):
        toks = tokens(sec)
        if not toks:
            rows.append([lab, 0, 0, 0.0])
            continue
        c = Counter(toks)
        total = sum(c.values())
        types = len(c)
        ttr = types / total if total else 0
        rows.append([lab, total, types, ttr])

    return pd.DataFrame(rows, columns=["Section","Tokens","Unique","TTR"])

def plot_ttr_grouped(sec25: pd.DataFrame, sec26: pd.DataFrame, out_path: Path):
    merged = pd.merge(sec25, sec26, on="Section", how="outer", suffixes=("_2025","_2026")).fillna(0)
    d25 = merged[["Section","TTR_2025"]].rename(columns={"TTR_2025":"count"})
    d26 = merged[["Section","TTR_2026"]].rename(columns={"TTR_2026":"count"})
    plot_grouped_bars(d25, d26, "Section", "Lexical diversity by section (TTR)", out_path, topn=len(merged), x_label="TTR")

# -----------------------------
# Word clouds (non-bar => side-by-side)
# -----------------------------
def plot_wordcloud_side_by_side(text_2025: str, text_2026: str, out_path: Path):
    from wordcloud import WordCloud

    def wc(text: str):
        norm = _normalize_for_vectorizer(text)
        return WordCloud(width=900, height=600, background_color="white", stopwords=DEFAULT_STOP).generate(norm)

    wc25 = wc(text_2025)
    wc26 = wc(text_2026)

    fig, axes = plt.subplots(1, 2, figsize=(14,6))
    axes[0].imshow(wc25, interpolation="bilinear")
    axes[1].imshow(wc26, interpolation="bilinear")
    axes[0].set_title("2025 Word cloud")
    axes[1].set_title("2026 Word cloud")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)

# -----------------------------
# Sentiment trajectories (non-bar => side-by-side)
# -----------------------------
_POS = {"progress","growth","create","improve","support","success","strong","hope","peace","safe","opportunity","investment"}
_NEG = {"crime","corruption","violence","poverty","unemployment","crisis","fail","shortage","drought","inflation","load"}

def _sentiment_score_fallback(s: str) -> float:
    toks = _normalize_for_vectorizer(s).split()
    if not toks:
        return 0.0
    pos = sum(1 for t in toks if t in _POS)
    neg = sum(1 for t in toks if t in _NEG)
    return (pos - neg) / max(1, len(toks))

def sentiment_trajectory(text: str) -> pd.Series:
    paras = split_paragraphs(text)
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        a = SentimentIntensityAnalyzer()
        scores = [a.polarity_scores(p)["compound"] for p in paras if len(p) > 30]
    except Exception:
        scores = [_sentiment_score_fallback(p) for p in paras if len(p) > 30]
    return pd.Series(scores)

def plot_sentiment_side_by_side(text_2025: str, text_2026: str, out_path: Path):
    s25 = sentiment_trajectory(text_2025).rolling(window=10, min_periods=1).mean()
    s26 = sentiment_trajectory(text_2026).rolling(window=10, min_periods=1).mean()

    fig, axes = plt.subplots(1, 2, figsize=(14,5), sharey=True)
    axes[0].plot(s25.index, s25.values)
    axes[1].plot(s26.index, s26.values)
    axes[0].set_title("2025 Sentiment trajectory (smoothed)")
    axes[1].set_title("2026 Sentiment trajectory (smoothed)")
    for ax in axes:
        ax.set_xlabel("Paragraph index")
    axes[0].set_ylabel("Sentiment (compound)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)

# -----------------------------
# Policy-area classifier (keyword-based)
# -----------------------------
POLICY_AREAS = {
    "economy": ["economy","growth","investment","industry","trade","inflation","business","enterprise","market"],
    "energy": ["energy","electricity","eskom","power","grid","renewable","solar","wind","load shedding","transition"],
    "crime": ["crime","police","violence","corruption","guns","murder","court","justice","prosecut"],
    "health": ["health","hospital","nhi","hiv","tb","clinic","medicine","patient"],
    "education": ["education","school","teacher","university","skills","training","student","tvet"],
    "infrastructure": ["infrastructure","rail","ports","water","roads","housing","transport","transnet","municipal"],
    "social": ["poverty","grant","social","welfare","food","hunger","inequality","jobs","employment"],
    "foreign": ["g20","africa","continent","peace","drc","ukraine","palestine","united nations","brics"]
}

def policy_counts_by_paragraph(text: str) -> pd.DataFrame:
    paras = split_paragraphs(text)
    rows = []
    for p in paras:
        if len(p) < 30:
            continue
        pn = _normalize_for_vectorizer(p)
        counts = {}
        for area, kws in POLICY_AREAS.items():
            counts[area] = sum(pn.count(k) for k in kws)
        rows.append(counts)
    return pd.DataFrame(rows)

def plot_policy_totals_grouped(text_2025: str, text_2026: str, out_path: Path, out_csv: Path):
    df25 = policy_counts_by_paragraph(text_2025).sum().reset_index()
    df25.columns = ["area","count"]
    df26 = policy_counts_by_paragraph(text_2026).sum().reset_index()
    df26.columns = ["area","count"]
    merged = plot_grouped_bars(df25, df26, "area", "Policy-area emphasis (keyword counts)", out_path, topn=len(POLICY_AREAS))
    merged.to_csv(out_csv, index=False)

def plot_policy_trajectories_side_by_side(text_2025: str, text_2026: str, out_path: Path):
    p25 = policy_counts_by_paragraph(text_2025).rolling(window=10, min_periods=1).mean()
    p26 = policy_counts_by_paragraph(text_2026).rolling(window=10, min_periods=1).mean()

    fig, axes = plt.subplots(1, 2, figsize=(14,5), sharey=True)
    for col in p25.columns:
        axes[0].plot(p25.index, p25[col], label=col)
        axes[1].plot(p26.index, p26[col], label=col)
    axes[0].set_title("2025 Policy-area trajectories (smoothed)")
    axes[1].set_title("2026 Policy-area trajectories (smoothed)")
    for ax in axes:
        ax.set_xlabel("Paragraph index")
    axes[0].set_ylabel("Keyword count")
    axes[1].legend(loc="upper right", fontsize=7)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)

# -----------------------------
# Named-entity frequency (heuristic PERSON/ORG/PLACE; bar => grouped)
# -----------------------------
ORG_HINTS = {"department","ministry","bank","agency","commission","council","parliament","police","service","authority","municipality","office","court","university","institute","fund","programme","program","company","group","association"}
PLACE_KNOWN = {
    "South Africa","Pretoria","Cape Town","Johannesburg","Durban","Gauteng","KwaZulu-Natal","Eastern Cape","Western Cape",
    "Free State","Limpopo","Mpumalanga","North West","Northern Cape","Lesotho","Mozambique","Zimbabwe","Namibia","Botswana"
}

def _extract_cap_phrases(text: str) -> Counter:
    # Captures "National Prosecuting Authority", "Ramaphosa", "Cape Town", etc.
    pattern = r"\b(?:[A-Z][A-Za-z\-]+(?:\s+[A-Z][A-Za-z\-]+){0,4})\b"
    c = Counter()
    for m in re.finditer(pattern, text):
        span = m.group(0).strip()
        if len(span) < 3:
            continue
        c[span] += 1
    return c

def _classify_entity(name: str) -> str:
    if name in PLACE_KNOWN or name.endswith("Province"):
        return "PLACE"
    low = name.lower()
    if any(h in low for h in ORG_HINTS) or re.fullmatch(r"[A-Z]{2,6}", name):
        return "ORG"
    # crude PERSON heuristic: 2-3 words, not org/place
    parts = name.split()
    if 1 <= len(parts) <= 3:
        return "PERSON"
    return "ORG"

def entity_freq_table(text: str) -> pd.DataFrame:
    c = _extract_cap_phrases(text)
    rows = []
    # remove some boilerplate headings
    blacklist = {"State of the Nation Address","Hon Members","Honourable Members","Madam Speaker","Mr President"}
    for name, cnt in c.items():
        if name in blacklist:
            continue
        label = _classify_entity(name)
        rows.append((label, name, cnt))
    df = pd.DataFrame(rows, columns=["label","entity","count"])
    if df.empty:
        return df
    df = df.sort_values("count", ascending=False)
    return df

def plot_entity_bars_grouped(df25: pd.DataFrame, df26: pd.DataFrame, label: str, out_path: Path, out_csv: Path, topn: int = 15):
    a25 = df25[df25["label"]==label][["entity","count"]]
    a26 = df26[df26["label"]==label][["entity","count"]]
    if a25.empty and a26.empty:
        return
    merged = plot_grouped_bars(a25, a26, "entity", f"Top {label} entities (2025 vs 2026)", out_path, topn=topn)
    merged.to_csv(out_csv, index=False)

# -----------------------------
# Main
# -----------------------------
def run_comparative_analysis(text_2025: str, text_2026: str, out_dir: Path) -> None:
    figs = out_dir / "figures"
    tabs = out_dir / "tables"
    figs.mkdir(parents=True, exist_ok=True)
    tabs.mkdir(parents=True, exist_ok=True)

    docs25 = _docs(text_2025)
    docs26 = _docs(text_2026)

    # Bar charts (grouped)
    uni25 = _top_ngrams(docs25, (1,1), min_df=2, max_df=0.95, topn=80)
    uni26 = _top_ngrams(docs26, (1,1), min_df=2, max_df=0.95, topn=80)
    plot_grouped_bars(uni25, uni26, "term", "Top terms (2025 vs 2026)", figs/"top_terms_2025_vs_2026.png", topn=30).to_csv(
        tabs/"top_terms_2025_vs_2026.csv", index=False
    )

    bi25 = _top_ngrams(docs25, (2,2), min_df=2, max_df=0.9, topn=120).rename(columns={"ngram":"bigram"})
    bi26 = _top_ngrams(docs26, (2,2), min_df=2, max_df=0.9, topn=120).rename(columns={"ngram":"bigram"})
    plot_grouped_bars(bi25, bi26, "bigram", "Top bigrams (2025 vs 2026)", figs/"top_bigrams_2025_vs_2026.png", topn=25).to_csv(
        tabs/"top_bigrams_2025_vs_2026.csv", index=False
    )

    sec25 = section_stats(text_2025)
    sec26 = section_stats(text_2026)
    plot_ttr_grouped(sec25, sec26, figs/"lexical_diversity_ttr_2025_vs_2026.png")
    pd.merge(sec25, sec26, on="Section", how="outer", suffixes=("_2025","_2026")).fillna(0).to_csv(
        tabs/"section_stats_2025_2026.csv", index=False
    )

    # Policy totals (bar grouped) + trajectories (side-by-side)
    plot_policy_totals_grouped(text_2025, text_2026, figs/"policy_area_totals_2025_vs_2026.png", tabs/"policy_area_totals_2025_2026.csv")
    plot_policy_trajectories_side_by_side(text_2025, text_2026, figs/"policy_area_trajectories_2025_2026.png")

    # Topics (side-by-side drift; tables per year)
    doc_topic_25, topics25 = lda_model(docs25, n_topics=7, topn=10)
    doc_topic_26, topics26 = lda_model(docs26, n_topics=7, topn=10)
    plot_topic_drift_side_by_side(doc_topic_25, doc_topic_26, figs/"topic_drift_2025_2026.png")
    topics25.to_csv(tabs/"topics_2025.csv", index=False)
    topics26.to_csv(tabs/"topics_2026.csv", index=False)

    # Concept networks (side-by-side)
    plot_concept_network_side_by_side(text_2025, text_2026, figs/"concept_mindmap_2025_2026.png")

    # Word clouds (side-by-side)
    plot_wordcloud_side_by_side(text_2025, text_2026, figs/"wordcloud_2025_2026.png")

    # Sentiment trajectories (side-by-side) + CSV
    plot_sentiment_side_by_side(text_2025, text_2026, figs/"sentiment_trajectory_2025_2026.png")
    pd.DataFrame({
        "sentiment_2025": sentiment_trajectory(text_2025),
        "sentiment_2026": sentiment_trajectory(text_2026),
    }).to_csv(tabs/"sentiment_trajectory_2025_2026.csv", index=False)

    # Entities (grouped bars per label)
    ent25 = entity_freq_table(text_2025)
    ent26 = entity_freq_table(text_2026)
    ent25.to_csv(tabs/"entities_2025.csv", index=False)
    ent26.to_csv(tabs/"entities_2026.csv", index=False)
    for lab in ["PERSON","ORG","PLACE"]:
        plot_entity_bars_grouped(ent25, ent26, lab, figs/f"entities_{lab}_2025_vs_2026.png", tabs/f"entities_{lab}_2025_2026.csv", topn=15)
