# build_en_keys_and_matches.py
import re, unicodedata
import numpy as np
import pandas as pd
from collections import defaultdict
from rapidfuzz import fuzz

# --- пути ---
PATH_REV = "/kaggle/input/anime3/Anime_reviews_RU.csv"
PATH_EXT = "/kaggle/input/anime1/extended_anime.csv"

# --- выходы ---
REV_EN_OUT = "/kaggle/working/df_rev_en.csv"
EXT_EN_OUT = "/kaggle/working/df_ext_en.csv"
EXACT_OUT  = "/kaggle/working/en_exact_matches.csv"
CONT_AUTO  = "/kaggle/working/en_contains_auto.csv"
CONT_REVIEW= "/kaggle/working/en_contains_review.csv"
UNMATCHED  = "/kaggle/working/en_unmatched_union.csv"

# --- параметры EN ---
TOP_K_PER_REVIEW_AUTO   = 3
TOP_K_PER_REVIEW_REVIEW = 5
MIN_RF_FOR_AUTO         = 80
MIN_RF_FOR_REVIEW       = 55

# --- параметры RU ---
RU_MAX_PER_TOKEN = 300
RU_JACC_MIN      = 0.60
RU_INTER_MIN     = 2
RU_TOP_K_AUTO    = 1
RU_TOP_K_REVIEW  = 3   # подрезали очередь

# ---------- базовые нормалки ----------
def _norm_unicode(s):
    if s is None or (isinstance(s, float) and np.isnan(s)): return ""
    s = str(s)
    s = unicodedata.normalize("NFKC", s)
    return s.replace("—","-").replace("–","-")

def _strip_quotes(s): return re.sub(r'[«»"“”\'`]', '', s)
def _norm_spaces(s):  return re.sub(r'\s+', ' ', s).strip()

def _strip_en_qualifiers(s):
    s = re.sub(r'\[(?:tv|ova|ona|special|movie)[^\]]*\]', ' ', s, flags=re.I)
    s = re.sub(r'\b(?:tv|ova|ona|special|movie)\b', ' ', s, flags=re.I)
    return s

# ---------- EN: сезоны ----------
_ROMAN = {"i":1,"ii":2,"iii":3,"iv":4,"v":5,"vi":6,"vii":7,"viii":8,"ix":9,"x":10}
ORD_END = r'(?:st|nd|rd|th)'

def _roman_to_int(tok): return _ROMAN.get(tok.lower(), None)

def _word_num_to_int(tok):
    m = re.fullmatch(r'(\d+)(?:' + ORD_END + r')?', tok.lower())
    return int(m.group(1)) if m else None

def _cap_season(n): return n if 1 <= n <= 10 else None

def extract_base_and_season(s):
    s0 = _norm_unicode(s).lower().replace('ё','е')
    s0 = _strip_quotes(s0)
    s0 = _strip_en_qualifiers(s0)
    s0 = re.sub(r'[^a-z0-9 :\-]', ' ', s0)
    s0 = _norm_spaces(s0)
    season = None

    m = re.search(r'\bseason\s+(\d+)\b', s0)
    if m:
        n = _cap_season(int(m.group(1)))
        if n: season = n

    if season is None:
        m = re.search(r'\b(\d+)' + ORD_END + r'\s+season\b', s0)
        if m:
            n = _cap_season(int(m.group(1)))
            if n: season = n

    if season is None:
        m = re.search(r'(?:[\s:\-])([ivx]+)\s*$', s0, flags=re.I)
        if m:
            r = _roman_to_int(m.group(1))
            r = _cap_season(r) if r is not None else None
            if r is not None:
                season = r
                s0 = s0[:m.start(1)]

    if season is None:
        m = re.search(r'(?:[\s:\-])(\d+)(?:' + ORD_END + r')?\s*$', s0, flags=re.I)
        if m:
            n = _cap_season(int(m.group(1)))
            if n is not None:
                season = n
                s0 = s0[:m.start(1)]

    if season is None:
        m = re.search(r'(?:[\s:\-])(\d+' + ORD_END + r')\b', s0, flags=re.I)
        if m:
            n = _word_num_to_int(m.group(1))
            n = _cap_season(n) if n is not None else None
            if n:
                season = n
                s0 = s0.replace(m.group(0), ' ')

    base = _norm_spaces(s0)
    return base, season

# ---------- EN токенизация ----------
STOP = {
    "the","a","an","of","and","or","no","na","ni","wo","to","ha","ga",
    "movie","tv","ova","ona","special","season","part","episode",
    "shi","no","koku","kuni","mono","yuusha","saga","monogatari",
}

def en_core_full(s):
    s = _norm_unicode(s).lower().replace('ё','е')
    s = _strip_quotes(s); s = _strip_en_qualifiers(s)
    s = re.sub(r'[^a-z0-9 :\-]', ' ', s)
    return _norm_spaces(s)

def en_tokens(s):
    s = en_core_full(s)
    toks = s.replace(":", " ").replace("-", " ").split()
    return [t for t in toks if len(t) >= 3 and t not in STOP]

def length_ratio(a, b):
    a, b = en_core_full(a), en_core_full(b)
    if not a or not b: return 0.0
    return min(len(a), len(b)) / max(len(a), len(b))

# ---------- загрузка ----------
df_rev = pd.read_csv(PATH_REV)
df_ext = pd.read_csv(PATH_EXT)

# ---------- извлечение EN ----------
def _find_english_in_parentheses(raw):
    if not raw: return ""
    inside = re.findall(r'\((.*?)\)', _norm_unicode(raw), flags=re.S)
    if not inside: return ""
    return en_core_full(" ".join(inside))

def _find_english_after_slash(raw):
    s = _norm_unicode(raw); s = _strip_quotes(s)
    parts = re.split(r'\/', s, maxsplit=1)
    if len(parts) == 2:
        return en_core_full(parts[1])
    return ""

def _fallback_english(raw):
    s = _norm_unicode(raw)
    s_en = re.sub(r'[^A-Za-z0-9 :\-]', ' ', s)
    s_en = _norm_spaces(s_en).lower()
    if len(re.sub(r'[^a-z]', '', s_en)) < 3:
        return ""
    return en_core_full(s_en)

def split_ru_en_from_title(raw):
    en1 = _find_english_in_parentheses(raw)
    if en1: return "", en1
    en2 = _find_english_after_slash(raw)
    if en2: return "", en2
    en3 = _fallback_english(raw)
    return "", en3

def split_ru_en_from_anime(raw):
    s = _norm_unicode(raw); s = _strip_quotes(s)
    parts = re.split(r'\/', s, maxsplit=1)
    if len(parts) == 2:
        return "", en_core_full(parts[1])
    return "", _find_english_in_parentheses(s)

df_rev["rev_en"]   = df_rev["Anime"].fillna("").map(lambda x: split_ru_en_from_anime(x)[1])
df_ext["title_en"] = df_ext["Title"].fillna("").map(lambda x: split_ru_en_from_title(x)[1])

df_rev_en = df_rev[df_rev["rev_en"].astype(str).str.len() > 0].reset_index().rename(columns={"index":"review_id"})
df_ext_en = df_ext[df_ext["title_en"].astype(str).str.len() > 0].reset_index().rename(columns={"index":"ext_id"})

df_rev_en[["review_id","Anime","rev_en"]].to_csv(REV_EN_OUT, index=False)
df_ext_en[["ext_id","Title","title_en"]].to_csv(EXT_EN_OUT, index=False)

# ---------- exact EN ----------
def _ok_same_season(a, b):
    ab, sa = extract_base_and_season(a)
    bb, sb = extract_base_and_season(b)
    if sa is not None and sb is not None and sa != sb:
        return False
    return ab == bb

df_exact = (
    df_rev_en.merge(df_ext_en, left_on="rev_en", right_on="title_en", how="inner")
             [["review_id","ext_id","Anime","Title","rev_en","title_en"]]
)
if len(df_exact):
    df_exact = df_exact[df_exact.apply(lambda r: _ok_same_season(r["rev_en"], r["title_en"]), axis=1)]
df_exact = df_exact.drop_duplicates(["review_id","ext_id"]).reset_index(drop=True)
df_exact.to_csv(EXACT_OUT, index=False)

# ---------- EN-кандидаты через индекс ----------
rev_left = df_rev_en[~df_rev_en["review_id"].isin(df_exact["review_id"])]
ext_left = df_ext_en[~df_ext_en["ext_id"].isin(df_exact["ext_id"])]

index_en = defaultdict(list)
for _, row in ext_left.iterrows():
    toks = en_tokens(row["title_en"])
    if not toks: continue
    for t in set(toks):
        index_en[t].append(row)

EN_MAX_PER_TOKEN = 200  # предохранитель
for t in list(index_en.keys()):
    if len(index_en[t]) > EN_MAX_PER_TOKEN:
        index_en[t] = index_en[t][:EN_MAX_PER_TOKEN]

def seasons_compatible(a, b):
    _, sa = extract_base_and_season(a)
    _, sb = extract_base_and_season(b)
    if sa is not None and sb is not None: return sa == sb
    return True

def token_overlap(a, b):
    ta = set(en_tokens(a)); tb = set(en_tokens(b))
    inter = ta & tb; union = ta | tb
    return len(inter), len(union)

auto_rows_en, review_rows_en = [], []
for _, r in rev_left.iterrows():
    r_en = r["rev_en"]
    r_toks = set(en_tokens(r_en))
    if not r_toks: continue

    cand_map = {}
    for t in r_toks:
        for cand in index_en.get(t, []):
            cand_map.setdefault(cand["ext_id"], cand)
    cand_rows = list(cand_map.values())
    if not cand_rows: continue

    scored = []
    for cand in cand_rows:
        if not seasons_compatible(r_en, cand["title_en"]): continue
        inter, union = token_overlap(r_en, cand["title_en"])
        if union == 0: continue
        jacc = inter / union
        rf = fuzz.token_set_ratio(en_core_full(r_en), en_core_full(cand["title_en"]))
        scored.append((cand, inter, jacc, rf))
    if not scored: continue

    scored.sort(key=lambda x: (x[1], x[3], x[2]), reverse=True)

    auto_taken = 0
    review_taken = 0
    for cand, inter, jacc, rf in scored:
        if auto_taken < TOP_K_PER_REVIEW_AUTO and (
            (inter >= 2 and rf >= MIN_RF_FOR_AUTO) or
            (jacc >= 0.6 and rf >= MIN_RF_FOR_AUTO - 5)
        ):
            auto_rows_en.append((r["review_id"], cand["ext_id"], r["Anime"], cand["Title"], r["rev_en"], cand["title_en"]))
            auto_taken += 1
        else:
            if review_taken < TOP_K_PER_REVIEW_REVIEW and rf >= MIN_RF_FOR_REVIEW:
                review_rows_en.append((r["review_id"], cand["ext_id"], r["Anime"], cand["Title"], r["rev_en"], cand["title_en"]))
                review_taken += 1

df_auto_en = pd.DataFrame(auto_rows_en, columns=["review_id","ext_id","Anime","Title","rev_en","title_en"])\
              .drop_duplicates(["review_id","ext_id"]).reset_index(drop=True)
df_review_en = pd.DataFrame(review_rows_en, columns=["review_id","ext_id","Anime","Title","rev_en","title_en"])\
                .drop_duplicates(["review_id","ext_id"]).reset_index(drop=True)

# =========================
# RU-LAYER
# =========================

linked_by_en_hard = set(df_exact["review_id"]) | set(df_auto_en["review_id"])
df_rev_unlinked = df_rev[~df_rev.index.isin(linked_by_en_hard)].copy()

def ru_core(s: str) -> str:
    s = _norm_unicode(s).lower().replace('ё','е')
    s = _strip_quotes(s)
    s = re.sub(r'\[(?:тв|фильм|сериал)[^\]]*\]', ' ', s, flags=re.I)
    s = s.split('/', 1)[0]
    s = s.split('(', 1)[0]
    s = re.sub(r'[^а-я0-9 \-]', ' ', s)
    return _norm_spaces(s)

RU_STOP = {"и","в","во","на","по","за","с","к","о","об","от","из","для"}

def ru_tokens(s: str):
    s = ru_core(s)
    toks = s.replace('-', ' ').split()
    return [t for t in toks if len(t) >= 3 and t not in RU_STOP]

ext_ru_rows = df_ext.reset_index().rename(columns={"index":"ext_id_full"}).copy()
ext_ru_rows["ru_core"]   = ext_ru_rows["Title"].map(ru_core)
ext_ru_rows["ru_tokens"] = ext_ru_rows["Title"].map(ru_tokens)

ru_index = defaultdict(list)
ru_exact_map = defaultdict(list)
for _, row in ext_ru_rows.iterrows():
    rc = row["ru_core"]
    if rc:
        ru_exact_map[rc].append(row)
    for t in set(row["ru_tokens"]):
        bucket = ru_index[t]
        if len(bucket) < RU_MAX_PER_TOKEN:
            bucket.append(row)

auto_rows_ru, review_rows_ru = [], []
for _, r in df_rev_unlinked.iterrows():
    r_rc   = ru_core(r["Anime"])
    r_toks = set(ru_tokens(r["Anime"]))

    # точный RU
    if r_rc in ru_exact_map:
        cands = ru_exact_map[r_rc]
        if len(cands) == 1:
            c = cands[0]
            auto_rows_ru.append((r.name, c["ext_id_full"], r["Anime"], c["Title"], "", ""))
            continue
        else:
            for c in cands[:RU_TOP_K_REVIEW]:
                review_rows_ru.append((r.name, c["ext_id_full"], r["Anime"], c["Title"], "", ""))
            continue

    if not r_toks: continue

    cand_map = {}
    for t in r_toks:
        for cand in ru_index.get(t, []):
            cand_map.setdefault(cand["ext_id_full"], cand)
    cands = list(cand_map.values())
    if not cands: continue

    scored = []
    for cand in cands:
        e_toks = set(cand["ru_tokens"])
        inter = len(r_toks & e_toks)
        if inter == 0: continue
        union = len(r_toks | e_toks)
        jac = inter / union if union else 0.0
        scored.append((cand, inter, jac))
    if not scored: continue
    scored.sort(key=lambda x: (x[1], x[2]), reverse=True)

    # адаптивные пороги для коротких названий
    r_len = len(r_toks)
    need_inter = 1 if r_len == 1 else RU_INTER_MIN
    need_jacc  = 0.90 if r_len == 1 else RU_JACC_MIN

    auto_taken = 0
    for cand, inter, jac in scored:
        if auto_taken < RU_TOP_K_AUTO and (inter >= need_inter or jac >= need_jacc):
            auto_rows_ru.append((r.name, cand["ext_id_full"], r["Anime"], cand["Title"], "", ""))
            auto_taken += 1

    if auto_taken == 0:
        for cand, inter, jac in scored[:RU_TOP_K_REVIEW]:
            review_rows_ru.append((r.name, cand["ext_id_full"], r["Anime"], cand["Title"], "", ""))

df_auto_ru = pd.DataFrame(auto_rows_ru, columns=["review_id","ext_id","Anime","Title","rev_en","title_en"])\
              .drop_duplicates(["review_id","ext_id"]).reset_index(drop=True)
df_review_ru = pd.DataFrame(review_rows_ru, columns=["review_id","ext_id","Anime","Title","rev_en","title_en"])\
                .drop_duplicates(["review_id","ext_id"]).reset_index(drop=True)

# ---------- склейка ----------
df_auto_all = pd.concat([df_auto_en, df_auto_ru], ignore_index=True, sort=False)\
                 .drop_duplicates(["review_id","ext_id"]).reset_index(drop=True)
df_review_all = pd.concat([df_review_en, df_review_ru], ignore_index=True, sort=False)\
                   .drop_duplicates(["review_id","ext_id"]).reset_index(drop=True)

# ---------- EN-propagation: если ext.title_en пуст, но есть rev_en — проталкиваем
fix_mask = (df_auto_all["title_en"].fillna("") == "") & (df_auto_all["rev_en"].fillna("") != "")
df_auto_all.loc[fix_mask, "title_en"] = df_auto_all.loc[fix_mask, "rev_en"]

# ---------- unmatched ----------
matched_reviews = set(df_exact["review_id"]) | set(df_auto_all["review_id"]) | set(df_review_all["review_id"])
matched_exts    = set(df_exact["ext_id"])    | set(df_auto_all["ext_id"])    | set(df_review_all["ext_id"])

unmatched_reviews = df_rev_en[~df_rev_en["review_id"].isin(matched_reviews)][["review_id","Anime","rev_en"]].copy()
unmatched_reviews["side"] = "review"
unmatched_titles  = df_ext_en[~df_ext_en["ext_id"].isin(matched_exts)][["ext_id","Title","title_en"]].copy()
unmatched_titles["side"] = "title"

df_unmatched = pd.concat([
    unmatched_reviews.rename(columns={"Anime":"text","rev_en":"en_key"})[["side","review_id","text","en_key"]],
    unmatched_titles.rename(columns={"Title":"text","title_en":"en_key"})[["side","ext_id","text","en_key"]],
], ignore_index=True)

# ---------- save ----------
df_exact.to_csv(EXACT_OUT, index=False)
df_auto_all.to_csv(CONT_AUTO, index=False)
df_review_all.to_csv(CONT_REVIEW, index=False)
df_unmatched.to_csv(UNMATCHED, index=False)

print(
    "Exact:", len(df_exact),
    "| Auto EN:", len(df_auto_en),
    "| Auto RU:", len(df_auto_ru),
    "| Auto total:", len(df_auto_all),
    "| Review total:", len(df_review_all),
    "| Unmatched:", len(df_unmatched),
)
