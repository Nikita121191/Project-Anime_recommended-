# build_ext_feature_pipeline_best.py
import re
import ast
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OneHotEncoder, StandardScaler, MultiLabelBinarizer as SkMLB
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import FunctionTransformer
from scipy import sparse as sp
from scipy.sparse import save_npz

# ------------------------
# УТИЛИТЫ
# ------------------------
def cols_if_exist(df: pd.DataFrame, cols):
    return [c for c in cols if c in df.columns]

def literal_list(s):
    if isinstance(s, list):
        return s
    if not isinstance(s, str) or s.strip() == "":
        return []
    try:
        v = ast.literal_eval(s)
        if isinstance(v, (list, tuple)):
            return [str(x).strip() for x in v if str(x).strip() != ""]
        return []
    except Exception:
        parts = re.split(r"[;,]", s)
        parts = [p.strip() for p in parts if p.strip()]
        return parts

def normalize_text(s: str) -> str:
    if not isinstance(s, str):
        return ""
    s = s.lower()
    s = re.sub(r"[«»\"“”'`]", " ", s)
    s = re.sub(r"\[(?:тв|tv|ova|ona|special|movie)[^\]]*\]", " ", s, flags=re.I)
    s = re.sub(r"(season|сезон|тв)\s*[:\-]?\s*(\d+)", r"s\2", s, flags=re.I)
    s = re.sub(r"[^a-zа-я0-9 \-:]", " ", s, flags=re.I)
    s = re.sub(r"\s+", " ", s).strip()
    return s

# ------------------------
# КАСТОМНЫЕ ТРАНСФОРМЕРЫ
# ------------------------
class SafeNumericScaler(BaseEstimator, TransformerMixin):
    """to_numeric + fillna + StandardScaler (+ optional log1p)."""
    def __init__(self, log1p=False):
        self.log1p = log1p
        self.scaler = StandardScaler()

    def fit(self, X, y=None):
        x = pd.to_numeric(pd.Series(X.iloc[:, 0]), errors="coerce").fillna(0.0).values.reshape(-1, 1)
        if self.log1p:
            x = np.log1p(np.clip(x, a_min=0, a_max=None))
        self.scaler.fit(x)
        return self

    def transform(self, X):
        x = pd.to_numeric(pd.Series(X.iloc[:, 0]), errors="coerce").fillna(0.0).values.reshape(-1, 1)
        if self.log1p:
            x = np.log1p(np.clip(x, a_min=0, a_max=None))
        return self.scaler.transform(x)

class MultiCategoryBinarizer(BaseEstimator, TransformerMixin):
    """Бинаризация мультикатегорий из строковых списков."""
    def __init__(self):
        self.mlb = SkMLB()
        self._classes = None

    def fit(self, X, y=None):
        col = X if isinstance(X, pd.Series) else X.iloc[:, 0]
        parsed = col.fillna("").map(literal_list)
        self.mlb.fit(parsed)
        self._classes = list(self.mlb.classes_)
        return self

    def transform(self, X):
        col = X if isinstance(X, pd.Series) else X.iloc[:, 0]
        parsed = col.fillna("").map(literal_list)
        return self.mlb.transform(parsed)

    @property
    def classes_(self):
        return self._classes

class RUENTextCleaner(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None): return self
    def transform(self, X):
        col = X if isinstance(X, pd.Series) else X.iloc[:, 0]
        return col.fillna("").map(normalize_text).values

class ToCSR(BaseEstimator, TransformerMixin):
    """Гарантировать CSR (полезно для числовых/категор. блоков перед конкатенацией)."""
    def fit(self, X, y=None): return self
    def transform(self, X):
        return X if sp.issparse(X) else sp.csr_matrix(X)

# ------------------------
# ПАЙПЛАЙН ДЛЯ extended_anime
# ------------------------
def build_ext_pipeline(ext_df: pd.DataFrame) -> ColumnTransformer:
    # --- ЧИСЛОВЫЕ ---
    num_defs = [
        ("count_episodes", "Count episodes", True),
        ("rating",         "Rating", False),
        ("rating_count",   "Rating count", True),
        ("popularity",     "Popularity", True),
    ]
    num_subpipes = []
    for name, col, do_log in num_defs:
        if col in ext_df.columns:
            num_subpipes.append(
                (f"{name}", Pipeline(steps=[
                    ("select", FunctionTransformer(lambda X, c=col: X[[c]], validate=False)),
                    ("scale", SafeNumericScaler(log1p=do_log)),
                    ("to_csr", ToCSR()),
                ]))
            )
    numeric_union = FeatureUnion(num_subpipes) if num_subpipes else "drop"

    # --- ПРОСТЫЕ КАТЕГОРИИ (OneHot) ---
    cat_cols = cols_if_exist(ext_df, ["Translation"])
    categorical = (
        Pipeline(steps=[
            ("select", FunctionTransformer(lambda X: X[cat_cols], validate=False)),
            ("fillna", FunctionTransformer(lambda X: X.fillna("неизвестно"), validate=False)),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
            ("to_csr", ToCSR()),
        ])
        if cat_cols else "drop"
    )

    # --- МУЛЬТИКАТЕГОРИИ ---
    multi_cols = cols_if_exist(ext_df, [
        "Genres", "Tags", "Translators", "Seiyuu", "Characters", "Character designers"
    ])
    multi_blocks = []
    for col in multi_cols:
        multi_blocks.append(
            (f"multi_{col}",
             Pipeline(steps=[
                 ("select", FunctionTransformer(lambda X, c=col: X[[c]], validate=False)),
                 ("binarize", MultiCategoryBinarizer()),
                 ("to_csr", ToCSR()),
             ]))
        )
    multi_union = FeatureUnion(multi_blocks) if multi_blocks else "drop"

    # --- ТЕКСТЫ (TF-IDF) ---
    text_blocks = []
    if "Title" in ext_df.columns:
        text_blocks.append((
            "tfidf_title",
            Pipeline(steps=[
                ("select", FunctionTransformer(lambda X: X[["Title"]], validate=False)),
                ("clean",  RUENTextCleaner()),
                ("tfidf",  TfidfVectorizer(
                    max_features=20000,
                    ngram_range=(1, 2),
                    min_df=3
                )),
            ])
        ))
    if "Description" in ext_df.columns:
        text_blocks.append((
            "tfidf_desc",
            Pipeline(steps=[
                ("select", FunctionTransformer(lambda X: X[["Description"]], validate=False)),
                ("clean",  RUENTextCleaner()),
                ("tfidf",  TfidfVectorizer(
                    max_features=20000,
                    ngram_range=(1, 2),
                    min_df=3
                )),
            ])
        ))
    text_union = FeatureUnion(text_blocks) if text_blocks else "drop"

    # --- СБОРКА ---
    full = ColumnTransformer(
        [
            ("nums",  numeric_union, ext_df.columns),
            ("cats",  categorical,   ext_df.columns),
            ("multi", multi_union,   ext_df.columns),
            ("text",  text_union,    ext_df.columns),
        ],
        remainder="drop",
        sparse_threshold=1.0,
    )
    return full

# ------------------------
# MAIN
# ------------------------
if __name__ == "__main__":
    EXT_PATH      = "/kaggle/input/anime1/extended_anime.csv"
    OUT_FEATURES  = "/kaggle/working/ext_features.npz"
    OUT_IDS       = "/kaggle/working/ext_ids.csv"
    OUT_DIM       = "/kaggle/working/dim_ext.csv"
    OUT_VOC_T     = "/kaggle/working/ext_tfidf_title_vocab.txt"
    OUT_VOC_D     = "/kaggle/working/ext_tfidf_desc_vocab.txt"

    ext = pd.read_csv(EXT_PATH)

    # гарантируем ext_id для внешних join’ов
    if "ext_id" not in ext.columns:
        ext = ext.reset_index().rename(columns={"index": "ext_id"})

    # 1) сохраняем dim_ext.csv (источник истины)
    ext.to_csv(OUT_DIM, index=False)

    # 2) строим признаки
    pipe = build_ext_pipeline(ext)
    X = pipe.fit_transform(ext)
    X_sparse = X if sp.issparse(X) else sp.csr_matrix(X)

    # 3) сохраняем матрицу и id
    save_npz(OUT_FEATURES, X_sparse)
    ext[["ext_id"]].to_csv(OUT_IDS, index=False)

    # 4) (опционально) словари TF-IDF
    try:
        text_union = pipe.named_transformers_["text"]
        if hasattr(text_union, "transformer_list"):
            tr = dict(text_union.transformer_list)
            if "tfidf_title" in tr:
                tf_title = tr["tfidf_title"].named_steps["tfidf"]
                with open(OUT_VOC_T, "w", encoding="utf-8") as f:
                    for t in tf_title.get_feature_names_out():
                        f.write(t + "\n")
            if "tfidf_desc" in tr:
                tf_desc = tr["tfidf_desc"].named_steps["tfidf"]
                with open(OUT_VOC_D, "w", encoding="utf-8") as f:
                    for t in tf_desc.get_feature_names_out():
                        f.write(t + "\n")
    except Exception:
        pass

    print(f"✅ EXT features shape: {X_sparse.shape}")
    print(f"✅ dim_ext saved: {OUT_DIM} | rows: {ext.shape[0]}")
