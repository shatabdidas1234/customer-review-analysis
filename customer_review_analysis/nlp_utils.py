import re
import html
import numpy as np
import nltk
import emoji

def _ensure_nltk():
    needed = [("punkt", "tokenizers/punkt"), ("punkt_tab", "tokenizers/punkt_tab"),
              ("stopwords", "corpora/stopwords"), ("wordnet", "corpora/wordnet"),
              ("omw-1.4", "corpora/omw-1.4")]
    for pkg, path in needed:
        try:
            nltk.data.find(path)
        except LookupError:
            try:
                nltk.download(pkg, quiet=True)
            except Exception:
                pass

_ensure_nltk()

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer, PorterStemmer
from nltk.tokenize import word_tokenize, sent_tokenize

NEGATORS = {"not", "no", "never", "nothing", "neither", "nor", "none", "nobody"}

CUSTOM_STOP = {"app", "apps", "application", "swiggy", "zomato", "eatsure",
               "dominos", "domino", "zepto", "blinkit", "instamart", "magicpin",
               "please", "pls", "plz"}

STOP = (set(stopwords.words("english")) - NEGATORS) | CUSTOM_STOP

_lemmatizer = WordNetLemmatizer()
_stemmer = PorterStemmer()

_URL = re.compile(r"(https?://\S+|www\.\S+)")
_TAG = re.compile(r"<[^>]+>")
_REPEAT = re.compile(r"(.)\1{2,}")
_SPACE = re.compile(r"\s+")

_CONTRACTIONS = [
    (r"\bwon't\b", "will not"), (r"\bcan't\b", "can not"), (r"\bcannot\b", "can not"),
    (r"\bain't\b", "is not"), (r"\bi'm\b", "i am"), (r"\bit's\b", "it is"),
    (r"\bthat's\b", "that is"), (r"\bthere's\b", "there is"),
    (r"\bwhat's\b", "what is"), (r"\blet's\b", "let us"),
    (r"n't\b", " not"), (r"'re\b", " are"), (r"'ve\b", " have"),
    (r"'ll\b", " will"), (r"'d\b", " would"), (r"'s\b", ""),
]

def clean_text(text):
    if not isinstance(text, str):
        return ""
    t = html.unescape(text)
    t = _TAG.sub(" ", t)
    t = _URL.sub(" ", t)
    t = emoji.demojize(t, delimiters=(" ", " ")).replace("_", " ")
    t = t.lower().replace("\u2019", "'").replace("`", "'")
    for pattern, repl in _CONTRACTIONS:
        t = re.sub(pattern, repl, t)
    t = re.sub(r"[^a-z\s]", " ", t)
    t = _REPEAT.sub(r"\1\1", t)
    return _SPACE.sub(" ", t).strip()

def split_sentences(text):
    return sent_tokenize(text) if isinstance(text, str) else []

def tokenize(cleaned):
    return word_tokenize(cleaned)

def lemmatize(word):
    return _lemmatizer.lemmatize(_lemmatizer.lemmatize(word, "v"))

def stem(word):
    return _stemmer.stem(word)

def preprocess_tokens(cleaned, method="lemma"):
    norm = lemmatize if method == "lemma" else stem
    tokens = tokenize(cleaned)
    out, i, n = [], 0, len(tokens)
    while i < n:
        w = tokens[i]
        if w in NEGATORS:
            j = i + 1
            while j < n and j <= i + 3 and (tokens[j] in STOP or len(tokens[j]) < 3):
                j += 1
            if j < n and j <= i + 3 and tokens[j] not in NEGATORS:
                out.append("not_" + norm(tokens[j]))
                i = j + 1
                continue
            i += 1
            continue
        if w in STOP or len(w) < 3 or not w.isalpha():
            i += 1
            continue
        out.append(norm(w))
        i += 1
    return out

def preprocess_clean(cleaned, method="lemma"):
    return " ".join(preprocess_tokens(cleaned, method))

def preprocess(text, method="lemma"):
    return preprocess_clean(clean_text(text), method)

def explain_steps(text):
    cleaned = clean_text(text)
    tokens = tokenize(cleaned)
    no_stop = [w for w in tokens if (w not in STOP) or (w in NEGATORS)]
    return {
        "original": text,
        "sentences": split_sentences(text),
        "cleaned": cleaned,
        "tokens": tokens,
        "no_stopwords": no_stop,
        "stemmed": [stem(w) for w in no_stop],
        "final_tokens": preprocess_tokens(cleaned, "lemma"),
    }

def predict_sentiment(text, vectorizer, model):
    proc = preprocess(text)
    if not proc:
        return {"processed": "", "label": None, "confidence": None, "probabilities": {}}
    X = vectorizer.transform([proc])
    label = model.predict(X)[0]
    probs = {}
    if hasattr(model, "predict_proba"):
        p = model.predict_proba(X)[0]
        probs = {str(c): float(v) for c, v in zip(model.classes_, p)}
    return {"processed": proc, "label": str(label),
            "confidence": probs.get(str(label)), "probabilities": probs}

def dominant_topic(text, vectorizer, topic_model, kind="lda"):
    proc = preprocess(text)
    if not proc:
        return None
    X = vectorizer.transform([proc])
    if X.nnz == 0:
        return None
    v = topic_model.transform(X)[0]
    strength = np.abs(v) if kind == "lsa" else v
    total = strength.sum()
    share = strength / total if total > 0 else strength
    return {"topic": int(np.argmax(strength)), "scores": share.tolist()}
