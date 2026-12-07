"""
Customer Review Analysis - Streamlit dashboard (Multinomial Naive Bayes edition)

Reads the files exported by the Colab notebook:
  data/   cleaned_reviews.csv, model_comparison.csv
  models/ best_sentiment_model.pkl, vectorizer.pkl, preprocessing_components.pkl
  nlp_utils.py (same folder)

Run:  streamlit run app.py
"""
import html
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

import nlp_utils as nu

ROOT = Path(__file__).parent
DATA, MODELS = ROOT / "data", ROOT / "models"

st.set_page_config(page_title="Review Intelligence", page_icon="🍽️", layout="wide",
                   initial_sidebar_state="expanded")

# ----------------------------------------------------------------------------
# Design tokens + CSS (works in light and dark mode)
# ----------------------------------------------------------------------------
PRIMARY, PRIMARY_2 = "#5B3DF5", "#9B7BFF"
COLORS = {"Positive": "#22A06B", "Neutral": "#F2A93B", "Negative": "#E5484D"}
EMOJI = {"Positive": "😊", "Neutral": "😐", "Negative": "😠"}
ORDER = ["Negative", "Neutral", "Positive"]

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, button, input, textarea { font-family: 'Inter', sans-serif; }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1250px; }

.hero { background: linear-gradient(120deg, %P1% 0%, %P2% 100%); color: #fff; border-radius: 22px;
        padding: 2rem 2.2rem; margin-bottom: 1.4rem; box-shadow: 0 12px 30px rgba(91,61,245,.25); }
.hero h1 { color: #fff; font-size: 2.1rem; font-weight: 800; margin: 0 0 .35rem 0; letter-spacing: -.02em; }
.hero p  { color: rgba(255,255,255,.92); font-size: 1.02rem; margin: 0; }
.hero .pill { display:inline-block; background: rgba(255,255,255,.18); border-radius: 999px;
              padding: .2rem .8rem; font-size: .78rem; font-weight: 600; margin-bottom: .7rem; }

.kpi { border: 1px solid rgba(128,128,160,.28); background: rgba(128,128,160,.07); border-radius: 16px;
       padding: 1rem 1.2rem; height: 100%; }
.kpi .lab { font-size: .78rem; text-transform: uppercase; letter-spacing: .06em; opacity: .7; font-weight: 600; }
.kpi .val { font-size: 1.9rem; font-weight: 800; line-height: 1.15; margin-top: .15rem; }
.kpi .sub { font-size: .82rem; opacity: .65; margin-top: .1rem; }

.card { border: 1px solid rgba(128,128,160,.28); background: rgba(128,128,160,.07); border-radius: 16px;
        padding: 1.1rem 1.3rem; height: 100%; }
.card h4 { margin: 0 0 .4rem 0; font-weight: 700; }
.card p  { margin: 0; opacity: .85; font-size: .93rem; }

.step { display:flex; gap:.9rem; align-items:flex-start; border:1px solid rgba(128,128,160,.28);
        background: rgba(128,128,160,.07); border-radius: 16px; padding: .9rem 1.1rem; height:100%; }
.step .n { flex:0 0 2rem; height:2rem; border-radius:50%; background:%P1%; color:#fff; font-weight:700;
           display:flex; align-items:center; justify-content:center; font-size:.95rem; }
.step b { display:block; margin-bottom:.1rem; }
.step span { opacity:.8; font-size:.88rem; }

.result { border-radius: 20px; padding: 1.4rem 1.6rem; color:#fff; text-align:center; }
.result .big { font-size: 2.6rem; font-weight: 800; line-height: 1.1; }
.result .small { opacity: .92; font-size: .95rem; margin-top: .25rem; }

.chip { display:inline-block; padding:.28rem .75rem; border-radius:999px; font-size:.84rem; font-weight:600;
        margin:.2rem .3rem .2rem 0; border:1px solid transparent; }
.chip.plain { background: rgba(128,128,160,.14); border-color: rgba(128,128,160,.3); }
.chip.neg-token { background: rgba(229,72,77,.15); border-color: rgba(229,72,77,.5); color:#E5484D; }

.insight { border-left: 5px solid %P1%; background: rgba(128,128,160,.07); border-radius: 12px;
           padding: .9rem 1.1rem; margin-bottom: .6rem; }
.insight b { font-weight: 700; }

.rev { border:1px solid rgba(128,128,160,.28); border-radius:14px; padding:.8rem 1rem; margin:.4rem 0;
       background: rgba(128,128,160,.05); font-size:.93rem; }
.rev .meta { opacity:.65; font-size:.78rem; margin-top:.3rem; }

.sec { font-size: 1.25rem; font-weight: 700; margin: 1.3rem 0 .6rem 0; letter-spacing: -.01em; }

[data-testid="stBaseButton-primary"], button[kind="primary"] {
    background: linear-gradient(120deg, %P1%, %P2%); border: none; font-weight: 700; border-radius: 12px; }
[data-testid="stSidebar"] { border-right: 1px solid rgba(128,128,160,.2); }
div[data-testid="stTabs"] button { font-weight: 600; }
</style>
""".replace("%P1%", PRIMARY).replace("%P2%", PRIMARY_2)
st.markdown(CSS, unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Small UI helpers
# ----------------------------------------------------------------------------
def esc(x):
    return html.escape(str(x))


def hero(title, subtitle, pill=None):
    pill_html = f'<div class="pill">{esc(pill)}</div><br>' if pill else ""
    st.markdown(f'<div class="hero">{pill_html}<h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def kpi(col, label, value, sub="", color=None):
    style = f' style="color:{color}"' if color else ""
    col.markdown(f'<div class="kpi"><div class="lab">{esc(label)}</div><div class="val"{style}>{esc(value)}</div>'
                 f'<div class="sub">{esc(sub)}</div></div>', unsafe_allow_html=True)


def section(text):
    st.markdown(f'<div class="sec">{esc(text)}</div>', unsafe_allow_html=True)


def chips(tokens, css="plain"):
    return "".join(f'<span class="chip {css}">{esc(t)}</span>' for t in tokens) or "<i>nothing</i>"


def style_fig(fig, h=360):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=50, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Inter, sans-serif"))
    if fig.layout.title.text:          # only style a title that exists (avoids "undefined")
        fig.update_layout(title_font=dict(size=16))
    return fig


def show(fig, h=360):
    st.plotly_chart(style_fig(fig, h), width="stretch")


def review_card(text, rating=None, sentiment=None, extra=""):
    badge = ""
    if sentiment:
        badge = (f'<span class="chip" style="background:{COLORS[sentiment]}22;color:{COLORS[sentiment]};'
                 f'border-color:{COLORS[sentiment]}66">{EMOJI[sentiment]} {sentiment}</span>')
    stars = f"{'★' * int(rating)}{'☆' * (5 - int(rating))}" if rating is not None and rating == rating else ""
    st.markdown(f'<div class="rev">{badge} <b style="color:#F2A93B">{stars}</b><div style="margin-top:.3rem">'
                f'{esc(text[:420])}{"…" if len(text) > 420 else ""}</div><div class="meta">{esc(extra)}</div></div>',
                unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Load data and model (cached)
# ----------------------------------------------------------------------------
REQUIRED = ["data/cleaned_reviews.csv", "data/model_comparison.csv", "models/best_sentiment_model.pkl",
            "models/vectorizer.pkl", "models/preprocessing_components.pkl"]
missing = [f for f in REQUIRED if not (ROOT / f).exists()]
if missing:
    hero("Almost there", "Some exported files are missing, so the dashboard cannot start yet.")
    st.error("Missing files: " + ", ".join(missing))
    st.info("Run the Colab notebook to the end, download `customer_review_analysis.zip`, unzip it, "
            "and place `app.py` inside the unzipped folder (next to `data/`, `models/` and `nlp_utils.py`).")
    st.stop()


@st.cache_data(show_spinner=False)
def load_reviews():
    d = pd.read_csv(DATA / "cleaned_reviews.csv")
    d["review_date"] = pd.to_datetime(d["review_date"], errors="coerce")
    d["processed_text"] = d["processed_text"].fillna("")
    return d


@st.cache_resource(show_spinner="Loading the trained model…")
def load_model():
    return (joblib.load(MODELS / "best_sentiment_model.pkl"),
            joblib.load(MODELS / "vectorizer.pkl"),
            joblib.load(MODELS / "preprocessing_components.pkl"))


df = load_reviews()
comp = pd.read_csv(DATA / "model_comparison.csv")
clf, vec, prep = load_model()
BEST_REP = prep.get("best_representation", comp.iloc[0]["representation"])
best_row = comp[comp["representation"] == BEST_REP].iloc[0]
test_df = df[df["split"] == "test"] if "split" in df.columns else df
VOCAB = vec.get_feature_names_out()


# ----------------------------------------------------------------------------
# Analysis helpers
# ----------------------------------------------------------------------------
def explain(processed, label, top=10):
    """Words (and word pairs) that pushed Naive Bayes towards `label`."""
    X = vec.transform([processed])
    if X.nnz == 0:
        return []
    classes = list(clf.classes_)
    ci = classes.index(label)
    lp = clf.feature_log_prob_
    others = [j for j in range(len(classes)) if j != ci]
    contrast = lp[ci] - lp[others].mean(axis=0)
    cols = X.nonzero()[1]
    out = [(VOCAB[j], float(X[0, j] * contrast[j])) for j in cols]
    return sorted(out, key=lambda t: -abs(t[1]))[:top]


# ----------------------------------------------------------------------------
# PAGE: Home
# ----------------------------------------------------------------------------
def page_home():
    hero("Understand what your customers really feel",
         "A machine-learning system that reads thousands of food-delivery app reviews and tells you who is "
         "happy, who is angry, and why.", pill="NLP · Text Mining · Machine Learning")

    c = st.columns(4)
    pos = (df["sentiment"] == "Positive").mean() * 100
    kpi(c[0], "Reviews analysed", f"{len(df):,}", "collected by web scraping")
    kpi(c[1], "Positive reviews", f"{pos:.0f}%", "rated 4-5 stars", COLORS["Positive"])
    kpi(c[2], "Model accuracy", f"{best_row['accuracy']:.1%}", "on unseen test reviews")
    kpi(c[3], "Average rating", f"{df['rating'].mean():.2f} / 5", f"{df['product'].nunique()} apps compared")

    section("How it works")
    steps = [("Collect", "Reviews of Swiggy and Zomato scraped from the Google Play Store."),
             ("Clean", "Remove noise: HTML, links, emojis, contractions, punctuation."),
             ("Preprocess", "Tokenize, drop stop words, handle negation, lemmatize."),
             ("Represent", f"Turn text into numbers with {BEST_REP}."),
             ("Classify", "Multinomial Naive Bayes predicts Positive, Neutral or Negative."),
             ("Insight", "Find the words and complaints that drive satisfaction.")]
    cols = st.columns(3)
    for i, (t, d) in enumerate(steps):
        cols[i % 3].markdown(f'<div class="step"><div class="n">{i + 1}</div><div><b>{t}</b><span>{d}</span></div></div>',
                             unsafe_allow_html=True)
        if i % 3 == 2 and i < len(steps) - 1:
            cols = st.columns(3)

    section("Data source")
    src = df.groupby(["source", "product", "source_url"]).size().reset_index(name="reviews")
    st.dataframe(src, hide_index=True, width="stretch",
                 column_config={"source_url": st.column_config.LinkColumn("Page", display_text="Open on Google Play"),
                                "reviews": st.column_config.NumberColumn("Reviews used")})

    st.markdown("")
    a, b = st.columns([1, 1])
    a.markdown('<div class="card"><h4>⚡ Try it now</h4><p>Paste any customer review and the trained model '
               'predicts its sentiment instantly, with the words that influenced the decision.</p></div>',
               unsafe_allow_html=True)
    b.markdown('<div class="card"><h4>🔍 See how it works</h4><p>Browse the real reviews, watch text get cleaned '
               'step by step, and compare Bag of Words with TF-IDF.</p></div>', unsafe_allow_html=True)
    try:
        l, r = st.columns(2)
        l.page_link(PG_LIVE, label="Open the Live Analyzer", icon=":material/bolt:")
        r.page_link(PG_PIPE, label="See the text pipeline", icon=":material/tune:")
    except Exception:
        pass


# ----------------------------------------------------------------------------
# PAGE: Live Analyzer
# ----------------------------------------------------------------------------
def page_live():
    hero("Live Review Analyzer", "Type or paste a review. The saved model reads it and explains its decision.",
         pill="Real model · no hard-coded answers")
    ss = st.session_state
    ss.setdefault("live_text", "")
    ss.setdefault("history", [])
    ss.setdefault("last", None)

    def load_example(kind):
        pool = test_df if kind == "Random" else test_df[test_df["sentiment"] == kind]
        if len(pool) == 0:
            pool = df
        ss["live_text"] = pool.sample(1)["review_text"].iloc[0]

    st.caption("Need inspiration? Load a real review the model has never seen:")
    b = st.columns(4)
    for col, (label, kind) in zip(b, [("😊 Positive", "Positive"), ("😠 Negative", "Negative"),
                                      ("😐 Neutral", "Neutral"), ("🎲 Random", "Random")]):
        col.button(label, on_click=load_example, args=(kind,), width="stretch", key=f"ex_{kind}")

    text = st.text_area("Customer review", key="live_text", height=150, max_chars=2000,
                        placeholder="e.g. The delivery was very late and the food arrived cold. Support did not reply.")
    go_btn = st.button("Analyze review", type="primary", icon=":material/bolt:")

    if go_btn:
        if not text.strip():
            st.warning("Please type or paste a review first.")
        else:
            res = nu.predict_sentiment(text, vec, clf)
            if not res["label"]:
                st.info("After cleaning, no meaningful words were left. Try a longer or more descriptive review.")
                ss["last"] = None
            else:
                res["text"] = text
                res["drivers"] = explain(res["processed"], res["label"])
                ss["last"] = res
                ss["history"].insert(0, {"Review": text[:70] + ("…" if len(text) > 70 else ""),
                                         "Sentiment": f"{EMOJI[res['label']]} {res['label']}",
                                         "Confidence": f"{res['confidence']:.0%}" if res["confidence"] is not None else "n/a"})
                ss["history"] = ss["history"][:12]

    res = ss["last"]
    if res:
        label, conf = res["label"], res["confidence"]
        col = COLORS.get(label, PRIMARY)
        st.markdown("")
        a, b, c = st.columns([1.1, 1.1, 1.3])
        with a:
            st.markdown(f'<div class="result" style="background:linear-gradient(135deg,{col},{col}CC)">'
                        f'<div style="font-size:2.6rem">{EMOJI.get(label, "")}</div><div class="big">{label}</div>'
                        f'<div class="small">predicted sentiment</div></div>', unsafe_allow_html=True)
        with b:
            if conf is not None:
                g = go.Figure(go.Indicator(mode="gauge+number", value=conf * 100,
                                           number={"suffix": "%", "font": {"size": 34}},
                                           title={"text": "Model confidence", "font": {"size": 14}},
                                           gauge={"axis": {"range": [0, 100], "tickvals": [0, 50, 100]}, "bar": {"color": col}}))
                show(g, 215)
        with c:
            if res["probabilities"]:
                p = pd.DataFrame({"sentiment": list(res["probabilities"]), "p": list(res["probabilities"].values())})
                p["sentiment"] = pd.Categorical(p["sentiment"], ORDER, ordered=True)
                p = p.sort_values("sentiment")
                f = px.bar(p, x="p", y="sentiment", orientation="h", color="sentiment", color_discrete_map=COLORS,
                           range_x=[0, 1], text=p["p"].map(lambda v: f"{v:.0%}"), title="Probability of each class")
                f.update_layout(showlegend=False, xaxis_title=None, yaxis_title=None, xaxis_tickformat=".0%")
                show(f, 215)

        section("What drove this prediction")
        drivers = res["drivers"]
        if drivers:
            sup = [w for w, s in drivers if s > 0]
            opp = [w for w, s in drivers if s <= 0]
            st.markdown(f"**Pushed towards {label}:** " + "".join(
                f'<span class="chip" style="background:{col}22;color:{col};border-color:{col}66">{esc(w)}</span>'
                for w in sup) if sup else "No strong words found.", unsafe_allow_html=True)
            if opp:
                st.markdown("**Pulled the other way:** " + chips(opp), unsafe_allow_html=True)
        else:
            st.caption("None of the words in this review were frequent enough in the training data.")

        with st.expander("How the model saw your text"):
            st.markdown("Cleaned and preprocessed text (negations are joined, e.g. `not_good`):")
            st.markdown(chips(res["processed"].split()), unsafe_allow_html=True)

    if ss["history"]:
        section("Recent analyses")
        st.dataframe(pd.DataFrame(ss["history"]), hide_index=True, width="stretch")
        st.button("Clear history", on_click=lambda: ss.update(history=[], last=None))


# ----------------------------------------------------------------------------
# PAGE: Dataset explorer
# ----------------------------------------------------------------------------
def page_dataset():
    hero("Dataset Explorer", "The real reviews behind every number on this dashboard.")
    c = st.columns(4)
    kpi(c[0], "Reviews", f"{len(df):,}", "after cleaning")
    kpi(c[1], "Apps", df["product"].nunique(), ", ".join(sorted(df["product"].unique())))
    kpi(c[2], "Source", df["source"].iloc[0], "public review pages")
    d = df["review_date"].dropna()
    kpi(c[3], "Period", f"{d.min():%d %b} – {d.max():%d %b %Y}" if len(d) else "n/a", "review dates")

    st.markdown("")
    with st.container(border=True):
        f1, f2, f3 = st.columns([1, 1, 1])
        apps = f1.multiselect("App", sorted(df["product"].unique()), default=sorted(df["product"].unique()))
        sents = f2.multiselect("Sentiment", ORDER, default=ORDER)
        rmin, rmax = f3.slider("Star rating", 1, 5, (1, 5))
        q = st.text_input("Search review text", placeholder="Try: refund, late, cold, support …")
    v = df[df["product"].isin(apps) & df["sentiment"].isin(sents) & df["rating"].between(rmin, rmax)]
    if q.strip():
        v = v[v["review_text"].str.contains(q.strip(), case=False, na=False, regex=False)]
    st.caption(f"Showing **{len(v):,}** of {len(df):,} reviews")
    cols = ["product", "review_text", "rating", "sentiment", "review_date", "thumbs_up", "app_version"]
    st.dataframe(v[cols], hide_index=True, width="stretch", height=470, column_config={
        "product": "App", "review_text": st.column_config.TextColumn("Review", width="large"),
        "rating": st.column_config.NumberColumn("Stars", format="%d ⭐"),
        "sentiment": "Sentiment", "review_date": st.column_config.DatetimeColumn("Date", format="DD MMM YYYY, HH:mm"),
        "thumbs_up": st.column_config.NumberColumn("Helpful"), "app_version": "App version"})
    st.download_button("Download filtered reviews (CSV)", v[cols].to_csv(index=False).encode("utf8"),
                       "filtered_reviews.csv", "text/csv", icon=":material/download:")


# ----------------------------------------------------------------------------
# PAGE: Text pipeline
# ----------------------------------------------------------------------------
def page_pipeline():
    hero("Text Pipeline", "Watch a raw review turn into model-ready tokens, step by step.")
    ss = st.session_state
    ss.setdefault("pipe_text", "The food was NOT hot & the delivery didn't come on time 😡 !!! Worst service ever.")

    def sample_real():
        ss["pipe_text"] = df.sample(1)["review_text"].iloc[0]

    st.button("Use a real review from the dataset", on_click=sample_real, icon=":material/shuffle:")
    text = st.text_area("Review text", key="pipe_text", height=110)
    if not text.strip():
        st.info("Enter some text to see each step.")
        return
    s = nu.explain_steps(text)

    c = st.columns(4)
    kpi(c[0], "Word tokens", len(s["tokens"]), "after cleaning")
    kpi(c[1], "After stop words", len(s["no_stopwords"]), "common words removed")
    kpi(c[2], "Final tokens", len(s["final_tokens"]), "what the model reads")
    kpi(c[3], "Negations joined", sum(t.startswith("not_") for t in s["final_tokens"]), "e.g. not_good")

    def card(n, title, desc, body):
        with st.container(border=True):
            st.markdown(f"**{n}. {title}**  \n<span style='opacity:.7;font-size:.88rem'>{desc}</span>", unsafe_allow_html=True)
            st.markdown(body, unsafe_allow_html=True)

    st.markdown("")
    card(1, "Original review", "Exactly as the customer wrote it.", f"<div class='rev'>{esc(s['original'])}</div>")
    card(2, "Cleaning", "Removes HTML, links, emojis → words, contractions expanded, punctuation and digits removed, lowercase.",
         f"<div class='rev'>{esc(s['cleaned'])}</div>")
    card(3, "Tokenization", "Splits the text into sentences and words.",
         f"<b>Sentences:</b> {esc(s['sentences'])}<br>{chips(s['tokens'])}")
    card(4, "Stop-word removal", "Drops very common words (the, was, is). Negation words are kept on purpose.",
         chips(s["no_stopwords"]))
    a, b = st.columns(2)
    with a:
        card(5, "Stemming (comparison)", "Chops word endings: fast but crude.", chips(s["stemmed"]))
    with b:
        card(6, "Lemmatization + negation (used by the model)",
             "Dictionary form of each word; a negator is joined to the next word.",
             "".join(f'<span class="chip {"neg-token" if t.startswith("not_") else "plain"}">{esc(t)}</span>'
                     for t in s["final_tokens"]) or "<i>nothing left</i>")

    section("Before and after on real reviews")
    st.dataframe(df[["review_text", "clean_text", "processed_text"]].sample(8, random_state=7), hide_index=True,
                 width="stretch", column_config={"review_text": "Original", "clean_text": "Cleaned",
                                                          "processed_text": "Processed"})


# ----------------------------------------------------------------------------
# PAGE: Bag of Words vs TF-IDF
# ----------------------------------------------------------------------------
def page_features():
    hero("Bag of Words vs TF-IDF", "Two ways to turn text into numbers, and which one worked better.")
    a, b = st.columns(2)
    a.markdown('<div class="card"><h4>Bag of Words (BoW)</h4><p>Builds a vocabulary of all words and counts how many '
               'times each word appears in a review. Simple, but common words get big numbers.</p></div>',
               unsafe_allow_html=True)
    b.markdown('<div class="card"><h4>TF-IDF</h4><p>Weights each word by how often it appears in this review '
               '<i>and</i> how rare it is across all reviews, so distinctive words count more.</p></div>',
               unsafe_allow_html=True)

    section("Results on unseen test reviews")
    metrics = ["accuracy", "precision", "recall", "f1_weighted", "f1_macro"]
    names = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall",
             "f1_weighted": "F1 (weighted)", "f1_macro": "F1 (macro)"}
    c = st.columns(len(comp))
    for col, (_, r) in zip(c, comp.iterrows()):
        win = r["representation"] == BEST_REP
        kpi(col, r["representation"], f"{r['accuracy']:.1%}", f"accuracy · macro-F1 {r['f1_macro']:.3f}",
            COLORS["Positive"] if win else None)

    l, r = st.columns([1, 1.15])
    with l:
        t = comp[["representation"] + metrics].rename(columns=names)
        st.dataframe(t, hide_index=True, width="stretch", column_config={
            v: st.column_config.ProgressColumn(v, min_value=0, max_value=1, format="%.3f") for v in names.values()})
        st.success(f"Selected: **{BEST_REP}** (highest macro-F1, ties broken by accuracy). "
                   "Both use the same classifier, Multinomial Naive Bayes.")
    long = comp.melt(id_vars="representation", value_vars=metrics, var_name="metric", value_name="score")
    long["metric"] = long["metric"].map(names)
    f = px.bar(long, x="metric", y="score", color="representation", barmode="group",
               title="BoW vs TF-IDF", color_discrete_sequence=[PRIMARY, "#F2A93B"], range_y=[0, 1])
    f.update_layout(xaxis_title=None, yaxis_title=None)
    with r:
        show(f, 330)

    section("See the difference on real reviews")
    ss = st.session_state
    ss.setdefault("feat_seed", 3)
    st.button("Pick 3 different reviews", on_click=lambda: ss.update(feat_seed=np.random.randint(0, 10_000)),
              icon=":material/shuffle:")
    pool = df[df["n_tokens"].between(4, 8)] if "n_tokens" in df.columns else df
    docs = pool.sample(min(3, len(pool)), random_state=ss["feat_seed"])["processed_text"].tolist()
    if len(docs) < 2:
        st.info("Not enough short reviews to build a demo.")
        return
    for i, d in enumerate(docs, 1):
        st.markdown(f"**Review {i}:** `{d}`")
    idx = [f"Review {i}" for i in range(1, len(docs) + 1)]
    bow = CountVectorizer().fit(docs)
    tfv = TfidfVectorizer().fit(docs)
    x, y = st.columns(2)
    with x:
        st.markdown("**BoW: word counts**")
        st.dataframe(pd.DataFrame(bow.transform(docs).toarray(), columns=bow.get_feature_names_out(), index=idx),
                     width="stretch")
    with y:
        st.markdown("**TF-IDF: word weights**")
        st.dataframe(pd.DataFrame(tfv.transform(docs).toarray().round(2), columns=tfv.get_feature_names_out(), index=idx),
                     width="stretch")
    st.caption("Notice how a word shared by every review gets a lower TF-IDF weight, while a word unique to one review "
               "gets a higher one. BoW only counts.")


# ----------------------------------------------------------------------------
# Navigation
# ----------------------------------------------------------------------------
PG_HOME = st.Page(page_home, title="Home", icon=":material/home:", default=True)
PG_LIVE = st.Page(page_live, title="Live Analyzer", icon=":material/bolt:")
PG_DATA = st.Page(page_dataset, title="Dataset Explorer", icon=":material/dataset:")
PG_PIPE = st.Page(page_pipeline, title="Text Pipeline", icon=":material/tune:")
PG_FEAT = st.Page(page_features, title="BoW vs TF-IDF", icon=":material/compare_arrows:")

nav = st.navigation({"Overview": [PG_HOME, PG_LIVE], "Explore": [PG_DATA, PG_PIPE], "Compare": [PG_FEAT]})

with st.sidebar:
    st.markdown("---")
    st.markdown("**🍽️ Review Intelligence**")
    st.caption(f"{len(df):,} reviews · Multinomial NB + {BEST_REP}")

try:
    nav.run()
except Exception as exc:
    st.error(f"Something went wrong while rendering this page: {exc}")
    st.exception(exc)
