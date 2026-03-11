# build_auto_and_queue.py
import re
import pandas as pd
from rapidfuzz import fuzz

# входы
REV_EN_OUT = "/kaggle/working/df_rev_en.csv"
EXT_EN_OUT = "/kaggle/working/df_ext_en.csv"
EXACT_OUT  = "/kaggle/working/en_exact_matches.csv"
CONT_AUTO  = "/kaggle/working/en_contains_auto.csv"
CONT_REVIEW= "/kaggle/working/en_contains_review.csv"

# выходы
A_AUTO_CLEAN_OUT = "/kaggle/working/A_auto_clean.csv"
MERGED_AUTO_V1   = "/kaggle/working/merged_auto_v1.csv"
REVIEW_Q_OUT     = "/kaggle/working/review_queue_top1_topk.csv"

THRESH_REVIEW = 87
K_PER_TITLE   = 2  # компактная и разнообразная очередь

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

# --- load ---
df_rev_en = pd.read_csv(REV_EN_OUT)
df_ext_en = pd.read_csv(EXT_EN_OUT)
df_exact  = pd.read_csv(EXACT_OUT)
df_cauto  = pd.read_csv(CONT_AUTO)
df_crev   = pd.read_csv(CONT_REVIEW)

for col in ("rev_en", "title_en"):
    if col in df_cauto.columns: df_cauto[col] = df_cauto[col].fillna("")
    if col in df_crev.columns:  df_crev[col]  = df_crev[col].fillna("")

# --- A_auto_raw = exact ∪ contains_auto ---
A_raw = pd.concat([df_exact.assign(src="exact"), df_cauto.assign(src="contains_auto")], ignore_index=True)

def _is_ru_fallback_row(row):
    return (not str(row.get("rev_en","") or "").strip()) and (not str(row.get("title_en","") or "").strip())

A_raw["score"] = A_raw.apply(lambda r: fuzz.token_set_ratio(en_norm(r["rev_en"]), en_norm(r["title_en"])), axis=1)
A_raw["len_ratio"] = A_raw.apply(lambda r: length_ratio(r["rev_en"], r["title_en"]), axis=1)

# приоритеты float → допускаем 2.5
A_raw["prio"] = A_raw["src"].map({"exact": 3.0, "contains_auto": 2.0}).fillna(1.0)

is_ru_fb = A_raw.apply(_is_ru_fallback_row, axis=1)
A_raw.loc[is_ru_fb, ["score","len_ratio","prio"]] = [999.0, 1.0, 2.5]

# дедуп по одному линку на review_id
A_auto = (
    A_raw.sort_values(["review_id","prio","score","len_ratio","ext_id"], ascending=[True,False,False,False,True])
         .drop_duplicates(subset=["review_id"])
)

A_auto[["review_id","ext_id"]].to_csv(A_AUTO_CLEAN_OUT, index=False)

# первичный merge (только авто) — для sanity
final_auto = A_auto[["review_id","ext_id"]].assign(source="auto_v1")
merged_auto = (df_rev_en.merge(final_auto, on="review_id", how="left")
                        .merge(df_ext_en[["ext_id","Title","title_en"]], on="ext_id", how="left"))
merged_auto.to_csv(MERGED_AUTO_V1, index=False)

# --- очередь на ревью (EN-only, отсекаем чисто RU) ---
C = df_crev.copy()
C["score"] = C.apply(lambda r: fuzz.token_set_ratio(en_norm(r["rev_en"]), en_norm(r["title_en"])), axis=1)
C["len_ratio"] = C.apply(lambda r: length_ratio(r["rev_en"], r["title_en"]), axis=1)

# выкинем чисто-RU строки (где EN пусто и там, и там)
C = C[~((C["rev_en"].fillna("")=="") & (C["title_en"].fillna("")==""))].copy()

C_hi = C[C["score"] >= THRESH_REVIEW].copy()
C_hi_top1 = (C_hi.sort_values(["review_id","score","len_ratio"], ascending=[True,False,False])
                 .drop_duplicates(subset=["review_id"]))
C_hi_top1["rn"] = C_hi_top1.groupby("ext_id").cumcount()
review_queue = C_hi_top1[C_hi_top1["rn"] < K_PER_TITLE].drop(columns="rn")
review_queue.to_csv(REVIEW_Q_OUT, index=False)

print(f"A_auto_clean: {len(A_auto)} | merged_auto_v1: {len(merged_auto)} | review_queue: {len(review_queue)}")
