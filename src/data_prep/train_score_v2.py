# train_score_v2.py
import re
import numpy as np
import pandas as pd
from rapidfuzz import fuzz
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import GroupKFold

# входы
CONT_REVIEW     = "/kaggle/working/en_contains_review.csv"
A_AUTO_CLEAN    = "/kaggle/working/A_auto_clean.csv"
LABEL_BATCH_ANS = "/kaggle/working/labels_all.csv"

# выходы
AUTO_V2_OUT = "/kaggle/working/auto_v2_scored.csv"
REVIEW_Q_V2 = "/kaggle/working/review_queue_v2.csv"
FINAL_LINKS = "/kaggle/working/final_links.csv"

# пороги
TAU_A = 0.963
TAU_B = 0.90
K_PER_TITLE = 2

def en_norm(s):
    if not isinstance(s, str):
        if pd.isna(s): s = ""
        else: s = str(s)
    s = s.lower()
    s = re.sub(r'[«»"“”\'`]', '', s)
    s = re.sub(r'\[(?:tv|ova|ona|special|movie)[^\]]*\]', ' ', s, flags=re.I)
    s = re.sub(r'\b(?:tv|ova|ona|special|movie|season\s*\d+|part\s*\d+|episode\s*\d+)\b', ' ', s, flags=re.I)
    s = re.sub(r'[^a-z0-9 \-:]', ' ', s)
    return re.sub(r'\s+',' ',s).strip()

def length_ratio(a, b):
    a, b = en_norm(a), en_norm(b)
    if not a or not b: return 0.0
    return min(len(a), len(b)) / max(len(a), len(b))

def qratio(a, b): return fuzz.QRatio(en_norm(a), en_norm(b))

# ---------- загрузка ----------
C_all = pd.read_csv(CONT_REVIEW)
A1 = pd.read_csv(A_AUTO_CLEAN)[["review_id","ext_id"]].assign(source="auto_v1")

for col in ("rev_en","title_en","Anime","Title"):
    if col in C_all.columns: C_all[col] = C_all[col].fillna("")
    else: C_all[col] = ""

# фичи
if "score" not in C_all.columns or C_all["score"].isna().any():
    C_all["score"] = C_all.apply(lambda r: fuzz.token_set_ratio(en_norm(r["rev_en"]), en_norm(r["title_en"])), axis=1)
if "len_ratio" not in C_all.columns or C_all["len_ratio"].isna().any():
    C_all["len_ratio"] = C_all.apply(lambda r: length_ratio(r["rev_en"], r["title_en"]), axis=1)
C_all["qratio"] = C_all.apply(lambda r: qratio(r["rev_en"], r["title_en"]), axis=1)

# ---------- обучение ----------
lbl = pd.read_csv(LABEL_BATCH_ANS)
lbl.columns = [c.strip().lower() for c in lbl.columns]

train_df = C_all.merge(
    lbl[["review_id","ext_id","label"]],
    on=["review_id","ext_id"],
    how="inner"
).dropna(subset=["label"])
train_df["label"] = train_df["label"].astype(int)

feat_cols = ["score","len_ratio","qratio"]
if len(train_df) == 0:
    # учиться не на чем — выходим как раньше
    pd.DataFrame(columns=["review_id","ext_id","p","score","len_ratio","Anime","Title","rev_en","title_en"]).to_csv(AUTO_V2_OUT, index=False)
    pd.DataFrame(columns=["review_id","ext_id","Anime","rev_en","Title","title_en","p","score","len_ratio"]).to_csv(REVIEW_Q_V2, index=False)
    final_links = A1.drop_duplicates(subset=["review_id"])
    final_links.to_csv(FINAL_LINKS, index=False)
    print(f"auto_v2: 0 | review_queue_v2: 0 | final_links: {len(final_links)}")
    raise SystemExit

X = train_df[feat_cols].values
y = train_df["label"].values

# Попытка сделать групповые сплиты по review_id
base = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=500))])
method = "isotonic"

use_group = "review_id" in train_df.columns
cv_obj = None

if use_group:
    from sklearn.model_selection import GroupKFold, StratifiedKFold
    groups = train_df["review_id"].values
    uniq = np.unique(groups)
    if len(uniq) >= 3:
        # предвычисляем список сплитов → iterable
        gkf = GroupKFold(n_splits=3)
        cv_obj = list(gkf.split(X, y, groups=groups))
    else:
        cv_obj = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
else:
    from sklearn.model_selection import StratifiedKFold
    cv_obj = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

# Если по какой-то причине групповые сплиты не получились, подстрахуемся стратифицированными
if cv_obj is None or (hasattr(cv_obj, "__len__") and len(cv_obj) == 0):
    from sklearn.model_selection import StratifiedKFold
    cv_obj = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

clf = CalibratedClassifierCV(base, method=method, cv=cv_obj)
clf.fit(X, y)


# ---------- скоринг ----------
C_all["p"] = clf.predict_proba(C_all[feat_cols].values)[:,1]

pairs_auto = set(A1[["review_id","ext_id"]].apply(tuple, axis=1))

# auto_v2
A2 = C_all[C_all["p"]>=TAU_A].copy()
A2 = A2[~A2[["review_id","ext_id"]].apply(tuple, axis=1).isin(pairs_auto)]
A2 = (A2.sort_values(["review_id","p","score","len_ratio"], ascending=[True,False,False,False])
          .drop_duplicates(subset=["review_id"]))
A2_out = A2[["review_id","ext_id","p","score","len_ratio","Anime","Title","rev_en","title_en"]]
A2_out.to_csv(AUTO_V2_OUT, index=False)

# review_v2
B = C_all[(C_all["p"]>=TAU_B) & (C_all["p"]<TAU_A)].copy()
B = (B.sort_values(["review_id","p","score","len_ratio"], ascending=[True,False,False,False])
        .drop_duplicates(subset=["review_id"]))
B["rn"] = B.groupby("ext_id").cumcount()
B_small = B[B["rn"]<K_PER_TITLE].drop(columns="rn")
B_small[["review_id","ext_id","Anime","rev_en","Title","title_en","p","score","len_ratio"]].to_csv(REVIEW_Q_V2, index=False)

# финальные ссылки
final_links = pd.concat([A1[["review_id","ext_id"]], A2[["review_id","ext_id"]].assign(source="auto_v2")], ignore_index=True)\
                .drop_duplicates(subset=["review_id"])
final_links.to_csv(FINAL_LINKS, index=False)

print(f"auto_v2: {len(A2_out)} | review_queue_v2: {len(B_small)} | final_links: {len(final_links)}")
