# build_rev_feature_pipeline_best.py
import re
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import FunctionTransformer
from scipy import sparse as sp
from scipy.sparse import save_npz

# -------------------------------------------------
# УТИЛИТЫ
# -------------------------------------------------
def normalize_text_ru(s: str) -> str:
    if not isinstance(s, str):
        return ""
    s = s.lower()
    s = re.sub(r"https?://\S+", " ", s)
    s = re.sub(r"\[/?[^\]]+\]", " ", s)
    s = re.sub(r"[«»\"“”'`]", " ", s)
    s = re.sub(r"[^a-zа-я0-9 .,!?;:\-\n]", " ", s, flags=re.I)
    s = re.sub(r"\s+", " ", s).strip()
    return s

# -------------------------------------------------
# КАСТОМНЫЕ ТРАНСФОРМЕРЫ
# -------------------------------------------------
class ToCSR(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None): return self
    def transform(self, X):
        return X if sp.issparse(X) else sp.csr_matrix(X)

class TextCleaner(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None): return self
    def transform(self, X):
        col = X if isinstance(X, pd.Series) else X.iloc[:, 0]
        return col.fillna("").map(normalize_text_ru).values

class TextStats(BaseEstimator, TransformerMixin):
    def __init__(self, col_name: str):
        self.col_name = col_name
        self.scaler = StandardScaler()
    def fit(self, X, y=None):
        vals = self._calc(X)
        self.scaler.fit(vals)
        return self
    def transform(self, X):
        vals = self._calc(X)
        return self.scaler.transform(vals)
    def _calc(self, X):
        col = X[self.col_name].fillna("").astype(str)
        lengths = col.apply(len).values.reshape(-1, 1)
        words = col.apply(lambda s: len(s.split())).values.reshape(-1, 1)
        excls = col.apply(lambda s: s.count("!")).values.reshape(-1, 1)
        ques  = col.apply(lambda s: s.count("?")).values.reshape(-1, 1)
        dots  = col.apply(lambda s: s.count(".")).values.reshape(-1, 1)
        commas= col.apply(lambda s: s.count(",")).values.reshape(-1, 1)
        sents = col.apply(lambda s: len(re.split(r"[.!?]+", s)) - 1).values.reshape(-1,1)

        def caps_ratio(s):
            letters = re.findall(r"[A-Za-zА-Яа-я]", s)
            if not letters: return 0.0
            caps = sum(1 for ch in letters if ch.isupper())
            return caps / max(1, len(letters))
        caps = col.apply(caps_ratio).values.reshape(-1, 1)

        def punct_ratio(s):
            if not s: return 0.0
            p = sum(ch in ".,!?;:" for ch in s)
            return p / max(1, len(s))
        pr = col.apply(punct_ratio).values.reshape(-1, 1)

        feats = np.hstack([lengths, words, excls, ques, dots, commas, sents, caps, pr])
        return feats.astype(float)

class RateMapper(BaseEstimator, TransformerMixin):
    def __init__(self, col="Rate"):
        self.col = col
        self.scaler = StandardScaler()
        self.map = {"Положительный": 1, "Нейтральный": 0, "Отрицательный": -1}
    def fit(self, X, y=None):
        v = X[self.col].map(self.map).fillna(0).astype(int).values.reshape(-1,1)
        self.scaler.fit(v)
        return self
    def transform(self, X):
        v = X[self.col].map(self.map).fillna(0).astype(int).values.reshape(-1,1)
        return self.scaler.transform(v)

# -------------------------------------------------
# ПАЙПЛАЙН
# -------------------------------------------------
def build_rev_pipeline(rev_df: pd.DataFrame) -> ColumnTransformer:
    has_rate = "Rate" in rev_df.columns
    has_text = "Text" in rev_df.columns

    rate_ohe = (
        Pipeline(steps=[
            ("select", FunctionTransformer(lambda X: X[["Rate"]], validate=False)),
            ("fillna", FunctionTransformer(lambda X: X.fillna("Нейтральный"), validate=False)),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
            ("to_csr", ToCSR()),
        ]) if has_rate else "drop"
    )

    rate_ord = (
        Pipeline(steps=[
            ("select", FunctionTransformer(lambda X: X, validate=False)),
            ("map", RateMapper(col="Rate")),
            ("to_csr", ToCSR()),
        ]) if has_rate else "drop"
    )

    text_stats = (
        Pipeline(steps=[
            ("select", FunctionTransformer(lambda X: X, validate=False)),
            ("stats", TextStats(col_name="Text")),
            ("to_csr", ToCSR()),
        ]) if has_text else "drop"
    )

    tfidf_text = (
        Pipeline(steps=[
            ("select", FunctionTransformer(lambda X: X[["Text"]], validate=False)),
            ("clean",  TextCleaner()),
            ("tfidf",  TfidfVectorizer(
                max_features=50000,
                ngram_range=(1, 2),
                min_df=3
            )),
        ]) if has_text else "drop"
    )

    full = ColumnTransformer(
        [
            ("rate_ohe",   rate_ohe,   rev_df.columns),
            ("rate_ord",   rate_ord,   rev_df.columns),
            ("text_stats", text_stats, rev_df.columns),
            ("tfidf_text", tfidf_text, rev_df.columns),
        ],
        remainder="drop",
        sparse_threshold=1.0,
    )
    return full

# -------------------------------------------------
# MAIN
# -------------------------------------------------
if __name__ == "__main__":
    REV_PATH     = "/kaggle/input/anime3/Anime_reviews_RU.csv"
    LINKS_PATH   = "/kaggle/working/final_links.csv"    # опционально
    OUT_FEATURES = "/kaggle/working/rev_features.npz"
    OUT_IDS      = "/kaggle/working/review_ids.csv"
    OUT_TF_TEXT  = "/kaggle/working/rev_tfidf_text_vocab.txt"
    OUT_FACT_IDS = "/kaggle/working/review_to_ext_ids.csv"

    rev = pd.read_csv(REV_PATH)

    if "review_id" not in rev.columns:
        rev = rev.reset_index().rename(columns={"index": "review_id"})

    pipe = build_rev_pipeline(rev)
    X = pipe.fit_transform(rev)
    X_sparse = X if sp.issparse(X) else sp.csr_matrix(X)

    save_npz(OUT_FEATURES, X_sparse)
    rev[["review_id"]].to_csv(OUT_IDS, index=False)

    # vocab TF-IDF(Text)
    try:
        tf_text = pipe.named_transformers_.get("tfidf_text")
        if isinstance(tf_text, Pipeline):
            tv = tf_text.named_steps["tfidf"]
            with open(OUT_TF_TEXT, "w", encoding="utf-8") as f:
                for t in tv.get_feature_names_out():
                    f.write(t + "\n")
    except Exception:
        pass

    # review_id ↔ ext_id (если есть final_links.csv)
    try:
        links = pd.read_csv(LINKS_PATH)
        links["review_id"] = pd.to_numeric(links["review_id"], errors="coerce").astype("Int64")
        links["ext_id"]    = pd.to_numeric(links["ext_id"],    errors="coerce").astype("Int64")
        fact_ids = rev[["review_id"]].merge(links, on="review_id", how="left")
        fact_ids.to_csv(OUT_FACT_IDS, index=False)
    except FileNotFoundError:
        pass

    print(f"✅ REV features shape: {X_sparse.shape}")
    print("ℹ️ TF-IDF(Text) only (no tfidf_anime). OneHot Rate + RateOrd + TextStats included.")
