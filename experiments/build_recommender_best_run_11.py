%%writefile /kaggle/working/build_recommender_best.py
# build_recommender_best.py (run_11)
from __future__ import annotations

import os
import re
import math
from typing import Any, Dict, Optional, Set, List, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import load_npz, save_npz, csr_matrix, diags
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from sklearn.neighbors import NearestNeighbors

# =========================
# Paths (Kaggle/your env)
# =========================
EXT_FEATS      = "/kaggle/working/ext_features.npz"
EXT_IDS        = "/kaggle/working/ext_ids.csv"
DIM_EXT_CSV    = "/kaggle/working/dim_ext.csv"
REV_FEATS      = "/kaggle/working/rev_features.npz"
REV_IDS        = "/kaggle/working/review_ids.csv"
R2E_PATH       = "/kaggle/working/review_to_ext_ids.csv"
AGG_MEAN_PATH  = "/kaggle/working/agg_mean_reviews.npz"
CNT_PATH       = "/kaggle/working/review_counts_per_ext.csv"

# =========================
# Franchise / season filter
# =========================
_ROMAN = {"i","ii","iii","iv","v","vi","vii","viii","ix","x"}

def _strip_roman(s: str) -> str:
    return " ".join(t for t in s.split() if t not in _ROMAN)

def base_key(title: str) -> str:
    """Aggressive normalization to detect same franchise / season variants."""
    if not isinstance(title, str):
        return ""
    s = title.lower().replace("ё", "е")
    s = re.sub(r"\(.*?\)", " ", s)
    s = re.sub(r"\[.*?\]", " ", s)

    for w in ("final season", "the movie", "movie"):
        s = s.replace(w, " ")

    s = re.sub(r"\b(season|сезон|тв)\s*[:\-]?\s*\d+\b", " ", s)
    s = re.sub(r"\b\d+\s*(season|сезон)\b", " ", s)
    s = re.sub(r"\bs\d+\b", " ", s)
    s = re.sub(r"\b\d+(st|nd|rd|th)\s+season\b", " ", s)
    s = re.sub(r"\b(part|cour|chapter|arc|часть)\s*\d+\b", " ", s)
    s = re.sub(r"\b(ova|ona|special|sp|film|recap|summary|фильм|спешл|спец)\b", " ", s)
    s = re.sub(r"\b(19|20)\d{2}\b", " ", s)
    s = re.sub(r"\b\d+\b", " ", s)

    s = re.sub(r"[^\w\s]+", " ", s, flags=re.U)
    s = re.sub(r"\s+", " ", s).strip()
    s = _strip_roman(s)
    s = re.sub(r"\b(tv|bd)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()

def _tokenize(s: str) -> List[str]:
    s = (s or "").lower().replace("ё", "е")
    s = re.sub(r"[^\w\s]+", " ", s, flags=re.U)
    return [t for t in s.split() if t]

def token_set_ratio(a: str, b: str) -> float:
    """Lightweight RapidFuzz token_set_ratio-ish score in [0..100]."""
    ta, tb = set(_tokenize(a)), set(_tokenize(b))
    if not ta or not tb:
        return 0.0
    inter = len(ta & tb)
    if inter == 0:
        return 0.0
    p = inter / len(ta)
    r = inter / len(tb)
    f1 = 2 * p * r / (p + r)
    return 100.0 * (0.75 * (inter / len(ta)) + 0.25 * f1)

# =========================
# Weights
# =========================
def alpha_cnt(cnt: np.ndarray, a_min: float = 0.12, a_max: float = 0.85, k: float = 35.0) -> np.ndarray:
    c = cnt.astype(np.float32)
    return a_min + (a_max - a_min) * (c / (c + k))

def shrink_cnt(cnt: np.ndarray, k: float = 18.0) -> np.ndarray:
    c = cnt.astype(np.float32)
    return c / (c + k)

def blend_weights(a_i_eff: float, a_j_eff: float, boost: float = 1.35) -> Tuple[float, float]:
    """
    Returns (w_rev, w_meta) such that w_rev + w_meta == 1.
    boost>1 makes review signal stronger when confidence exists.
    """
    w_rev = float(np.sqrt(max(0.0, a_i_eff) * max(0.0, a_j_eff)))
    w_rev = float(np.clip(boost * w_rev, 0.0, 1.0))
    return w_rev, 1.0 - w_rev

# =========================
# Genre utils
# =========================
def _norm(s: str) -> str:
    s = (s or "").lower().replace("ё", "е")
    return re.sub(r"\s+", " ", s).strip()

def _parse_genres(x: Any) -> Set[str]:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return set()
    if isinstance(x, (list, tuple, set)):
        s = " ".join(map(str, x))
    else:
        s = str(x)
    s = _norm(s)
    if not s:
        return set()
    if s.startswith("[") and s.endswith("]"):
        items = re.findall(r"'([^']+)'|\"([^\"]+)\"", s)
        flat = [_norm(a or b) for a, b in items if (a or b)]
        if flat:
            return set(t for t in flat if t)
    return set(_norm(p) for p in re.split(r"[,;|/\n]+", s) if p.strip())

def _build_idf(dim: pd.DataFrame, col: str) -> Dict[str, float]:
    if col not in dim.columns:
        return {}
    N = len(dim)
    df: Dict[str, int] = {}
    for x in dim[col]:
        for t in _parse_genres(x):
            df[t] = df.get(t, 0) + 1
    return {t: math.log((1 + N) / (1 + c)) + 1 for t, c in df.items()}

GENERIC = {
    "аниме", "мультфильм", "комедия", "драма", "повседневность",
    "приключения", "романтика", "экшн", "школа"
}

def _key_genres(genres: Set[str], idf: Dict[str, float], n: int = 2) -> Set[str]:
    cand = sorted([g for g in genres if g and (g not in GENERIC)], key=lambda g: idf.get(g, 1.0), reverse=True)
    return set(cand[:n])

def _weighted_jaccard(a: Set[str], b: Set[str], idf: Dict[str, float]) -> float:
    """Weighted Jaccard in [0..1]."""
    if not a or not b:
        return 0.0
    inter = a & b
    uni = a | b
    if not uni:
        return 0.0
    w_inter = sum(idf.get(t, 1.0) for t in inter)
    w_uni = sum(idf.get(t, 1.0) for t in uni)
    return float(w_inter / max(1e-9, w_uni))

def _key_coverage(key: Set[str], b: Set[str], idf: Dict[str, float]) -> float:
    """How much of key-genres covered by candidate, [0..1] weighted by IDF."""
    if not key:
        return 0.0
    denom = sum(idf.get(t, 1.0) for t in key)
    if denom <= 0:
        return 0.0
    num = sum(idf.get(t, 1.0) for t in (key & b))
    return float(num / denom)

# =========================
# Aggregation: review -> ext mean
# =========================
def build_or_load_agg_mean():
    X_ext = load_npz(EXT_FEATS)
    ext_ids = pd.read_csv(EXT_IDS)["ext_id"].astype("Int64").to_numpy()

    if os.path.exists(AGG_MEAN_PATH) and os.path.exists(CNT_PATH):
        agg_mean = load_npz(AGG_MEAN_PATH)
        cnt = pd.read_csv(CNT_PATH)["n_reviews"].to_numpy().astype(np.float32)
        cnt = np.asarray(cnt, dtype=np.float32).ravel()
        return X_ext, ext_ids, agg_mean, cnt

    X_rev = load_npz(REV_FEATS)
    rev_ids = pd.read_csv(REV_IDS)["review_id"].astype("Int64").to_numpy()

    r2e = pd.read_csv(R2E_PATH)
    r2e["review_id"] = pd.to_numeric(r2e["review_id"], errors="coerce").astype("Int64")
    r2e["ext_id"] = pd.to_numeric(r2e["ext_id"], errors="coerce").astype("Int64")
    r2e = r2e.dropna(subset=["review_id", "ext_id"])

    ext_pos = {int(e): i for i, e in enumerate(ext_ids)}
    rev_pos = {int(r): i for i, r in enumerate(rev_ids)}

    rows, cols = [], []
    for rid, eid in zip(r2e["review_id"].to_numpy(), r2e["ext_id"].to_numpy()):
        rid_i = int(rid)
        eid_i = int(eid)
        if rid_i in rev_pos and eid_i in ext_pos:
            rows.append(ext_pos[eid_i])
            cols.append(rev_pos[rid_i])

    G = csr_matrix((np.ones(len(rows), np.float32), (rows, cols)),
                   shape=(X_ext.shape[0], X_rev.shape[0]))
    cnt = np.asarray(G.sum(axis=1)).ravel().astype(np.float32)

    agg_mean = diags(1 / np.maximum(cnt, 1)) @ (G @ X_rev)

    save_npz(AGG_MEAN_PATH, agg_mean)
    pd.DataFrame({"ext_id": ext_ids, "n_reviews": cnt}).to_csv(CNT_PATH, index=False)

    return X_ext, ext_ids, agg_mean, cnt

# =========================
# Cold-start anchor
# =========================
def _find_anchor_genre(bundle, q: int, min_cnt: int = 25, top_scan: int = 600, min_key_cov: float = 0.55) -> int:
    dim, cnt, Z_meta, nn_meta = bundle["dim"], bundle["cnt"], bundle["Z_meta"], bundle["nn_meta"]
    idf = bundle.get("genre_idf", {})
    gsets = bundle.get("genre_sets", None)

    if not idf or gsets is None or "Genres" not in dim.columns:
        return q

    q_gen = gsets[q]
    key = _key_genres(q_gen, idf, n=2)
    if not key:
        return q

    key_idf = sum(idf.get(g, 1.0) for g in key)
    n_take = min(int(top_scan), Z_meta.shape[0])
    _, idxs = nn_meta.kneighbors(Z_meta[q:q+1], n_neighbors=n_take)

    best, best_score = q, -1.0
    for j in idxs[0]:
        j = int(j)
        if j == q or float(cnt[j]) < float(min_cnt):
            continue
        j_gen = gsets[j]
        inter = key & j_gen
        if not inter:
            continue
        cov = sum(idf.get(g, 1.0) for g in inter) / max(1e-9, key_idf)
        if cov < float(min_key_cov):
            continue
        cos = float(np.dot(Z_meta[q], Z_meta[j]))
        score = 0.80 * cos + 0.15 * cov + 0.05 * math.log1p(float(cnt[j])) / 6.0
        if score > best_score:
            best_score, best = score, j

    return int(best)

def _pick_anchor_meta_popular(bundle, q: int, min_cnt_anchor: int = 50, top_scan: int = 800) -> Optional[int]:
    cnt = bundle["cnt"]
    Z_meta = bundle["Z_meta"]
    nn_meta = bundle["nn_meta"]

    n_take = min(int(top_scan), Z_meta.shape[0])
    _, idxs = nn_meta.kneighbors(Z_meta[q:q+1], n_neighbors=n_take)

    best = None
    best_cos = -1e9
    qv = Z_meta[q]

    for j in idxs[0]:
        j = int(j)
        if j == q:
            continue
        if float(cnt[j]) < float(min_cnt_anchor):
            continue
        cos = float(np.dot(qv, Z_meta[j]))
        if cos > best_cos:
            best_cos = cos
            best = j

    return int(best) if best is not None else None

# =========================
# Build index
# =========================
def build_index(
    n_rev: int = 256,
    n_meta: int = 256,
    a_min: float = 0.12,
    a_max: float = 0.85,
    k_alpha: float = 35.0,
    k_shrink: float = 18.0,
    n_neighbors: int = 900,
    seed: int = 42,
) -> Dict[str, Any]:
    X_ext, ext_ids, agg_mean, cnt = build_or_load_agg_mean()
    cnt = np.asarray(cnt, dtype=np.float32).ravel()

    dim = pd.read_csv(DIM_EXT_CSV)
    dim["ext_id"] = pd.to_numeric(dim["ext_id"], errors="coerce").astype("Int64")
    dim = dim.set_index("ext_id").loc[ext_ids].reset_index()

    # Robust title column selection
    for c in ("Title", "title", "title_ru", "ru_title", "name_ru"):
        if c in dim.columns:
            title_col = c
            break
    else:
        raise ValueError("Нет колонки с названием в dim_ext.csv (ожидались Title/title/title_ru/ru_title/name_ru)")

    # Centralized display title
    dim["_display"] = dim[title_col].fillna("").astype(str)
    if "title_en" in dim.columns:
        en = dim["title_en"].fillna("").astype(str)
        mask = dim["_display"].str.strip().ne("") & en.str.strip().ne("")
        dim.loc[mask, "_display"] = dim.loc[mask, "_display"].str.strip() + " (" + en.loc[mask].str.strip() + ")"

    dim["base_key"] = dim["_display"].map(base_key)

    # Precompute genre sets once
    if "Genres" in dim.columns:
        genre_sets = [_parse_genres(x) for x in dim["Genres"].tolist()]
        idf = _build_idf(dim, "Genres")
    else:
        genre_sets = [set() for _ in range(len(dim))]
        idf = {}

    # Meta embedding
    svd_meta = TruncatedSVD(n_meta, random_state=seed)
    Z_meta = normalize(svd_meta.fit_transform(X_ext).astype(np.float32))

    # Review embedding (mean of reviews per ext)
    has_rev = cnt > 0
    Z_rev = np.zeros((len(ext_ids), n_rev), np.float32)
    if has_rev.any():
        svd_rev = TruncatedSVD(n_rev, random_state=seed)
        Z_rev[has_rev] = normalize(svd_rev.fit_transform(agg_mean[has_rev]).astype(np.float32))
    Z_rev = normalize(Z_rev)

    a = alpha_cnt(cnt, a_min, a_max, k_alpha).astype(np.float32)
    a_eff = (a * shrink_cnt(cnt, k_shrink)).astype(np.float32)

    nn_meta = NearestNeighbors(
        n_neighbors=int(n_neighbors),
        metric="cosine",
        algorithm="brute",
    ).fit(Z_meta)

    nn_rev = None
    if has_rev.any():
        nn_rev = NearestNeighbors(
            n_neighbors=int(n_neighbors),
            metric="cosine",
            algorithm="brute",
        ).fit(Z_rev)

    return dict(
        ext_ids=ext_ids,
        dim=dim,
        title_col=title_col,
        cnt=cnt.astype(np.float32),
        a=a,
        a_eff=a_eff,
        Z_meta=Z_meta,
        Z_rev=Z_rev,
        nn_meta=nn_meta,
        nn_rev=nn_rev,
        genre_idf=idf,
        genre_sets=genre_sets,
    )

# =========================
# Recommend (run_11 strong)
# =========================
def recommend(
    bundle: Dict[str, Any],
    ext_id_query: int,
    topk: int = 10,
    oversample: int = 3000,
    title_fuzzy_thr: float = 95.0,
    allow_same_franchise: bool = False,
    max_fr_in_topk: int = 2,

    # candidate quality
    min_candidate_reviews: int = 3,
    low_cnt_threshold: int = 5,
    low_cnt_penalty: float = 0.62,
    max_low_cnt_in_topk: int = 2,

    # cold-start anchor
    min_reviews_for_anchor: int = 20,
    anchor_scan: int = 650,
    anchor_min_cnt_popular: int = 60,
    anchor_scan_popular: int = 900,

    # scoring weights (stronger genre signal, but soft)
    w_genre: float = 0.20,
    w_keycov: float = 0.12,
    pop_bonus: float = 0.06,
    pop_bonus_den: float = 6.0,

    # genre soft-penalty
    genre_soft_thr: float = 0.035,
    genre_soft_floor: float = 0.55,

    # review/meta blend boost
    wrev_boost: float = 1.35,

    verbose: bool = True,
    debug: bool = False,
    **_: Any,
) -> pd.DataFrame:
    ext_ids = bundle["ext_ids"]
    dim = bundle["dim"]
    cnt = np.asarray(bundle["cnt"], dtype=np.float32).ravel()
    a_eff = np.asarray(bundle["a_eff"], dtype=np.float32).ravel()
    Z_meta, Z_rev = bundle["Z_meta"], bundle["Z_rev"]
    nn_meta, nn_rev = bundle["nn_meta"], bundle.get("nn_rev")
    idf = bundle.get("genre_idf", {})
    gsets: List[Set[str]] = bundle.get("genre_sets", [set() for _ in range(len(ext_ids))])

    where = np.where(ext_ids == int(ext_id_query))[0]
    if not len(where):
        raise ValueError(f"ext_id={ext_id_query} не найден")
    q = int(where[0])

    # --- pick anchor for cold-start
    anchor = q
    anchor_reason = "self"
    if float(cnt[q]) < float(min_reviews_for_anchor):
        a1 = _find_anchor_genre(bundle, q, min_cnt=min_reviews_for_anchor, top_scan=anchor_scan, min_key_cov=0.55)
        if a1 != q:
            anchor = int(a1)
            anchor_reason = "genre"
        else:
            mp = _pick_anchor_meta_popular(bundle, q, min_cnt_anchor=anchor_min_cnt_popular, top_scan=anchor_scan_popular)
            if mp is not None and int(mp) != q:
                anchor = int(mp)
                anchor_reason = "meta_popular"
            else:
                anchor = q
                anchor_reason = "self_fallback"

        if verbose and anchor != q:
            print(f"ℹ️  cold-start: anchor → ext_id={int(ext_ids[anchor])} (cnt={int(cnt[anchor])}) reason={anchor_reason}")

    # query signals based on true query item q
    q_bk = str(dim.loc[q, "base_key"])
    q_gen = gsets[q]
    q_key = _key_genres(q_gen, idf, n=2) if (idf and q_gen) else set()

    # anchor vectors drive retrieval
    q_meta, q_rev = Z_meta[anchor], Z_rev[anchor]
    a_q_eff = float(a_eff[anchor])

    # --- candidate pool: union(meta_neighbors, rev_neighbors)
    n_take = min(int(oversample), Z_meta.shape[0])
    cands: Set[int] = set()

    _, ii = nn_meta.kneighbors(Z_meta[anchor:anchor+1], n_neighbors=n_take)
    cands.update(int(x) for x in ii[0])

    if nn_rev is not None and float(cnt[anchor]) > 0:
        _, ii = nn_rev.kneighbors(Z_rev[anchor:anchor+1], n_neighbors=n_take)
        cands.update(int(x) for x in ii[0])

    cands.discard(q)
    cands.discard(anchor)

    recs: List[Dict[str, Any]] = []
    for j in cands:
        j = int(j)

        c = float(cnt[j])  # ✅ scalar
        if c < float(min_candidate_reviews):
            continue

        c_title = str(dim.loc[j, "_display"])
        c_bk = str(dim.loc[j, "base_key"])

        same_fr = bool(q_bk and c_bk and c_bk == q_bk)
        if same_fr and not allow_same_franchise:
            continue

        # title near-duplicate suppress (remake/OVA naming noise)
        if token_set_ratio(q_bk, base_key(c_title)) >= float(title_fuzzy_thr):
            continue

        # base sims
        cos_m = float(np.dot(q_meta, Z_meta[j]))
        cos_r = float(np.dot(q_rev, Z_rev[j]))

        # blend
        w_rev, w_meta = blend_weights(a_q_eff, float(a_eff[j]), boost=float(wrev_boost))
        base = w_rev * cos_r + w_meta * cos_m

        # genre soft features
        c_gen = gsets[j]
        gsim = _weighted_jaccard(q_gen, c_gen, idf) if (q_gen and c_gen and idf) else 0.0
        kcov = _key_coverage(q_key, c_gen, idf) if (q_key and c_gen and idf) else 0.0

        # pop smooth
        pop = math.log1p(c) / float(pop_bonus_den)

        score = float(base)
        score += float(w_genre) * float(gsim)
        score += float(w_keycov) * float(kcov)
        score += float(pop_bonus) * float(pop)

        # penalize obvious mismatch (soft)
        if (q_gen and c_gen) and float(gsim) < float(genre_soft_thr):
            mult = float(
                genre_soft_floor + (1.0 - genre_soft_floor) * (float(gsim) / max(1e-9, float(genre_soft_thr)))
            )
            mult = float(np.clip(mult, float(genre_soft_floor), 1.0))
            score *= mult

        # very low review penalty
        if c < float(low_cnt_threshold):
            score *= float(low_cnt_penalty)

        recs.append(dict(
            ext_id=int(ext_ids[j]),
            score=float(score),
            title=c_title,
            cnt_reviews=int(c),          # ✅ FIXED (was int(cnt) in your broken run)
            w_rev=float(w_rev),
            w_meta=float(w_meta),
            cos_rev=float(cos_r),
            cos_meta=float(cos_m),
            genre_sim=float(gsim),
            key_cov=float(kcov),
            same_franchise_flag=bool(same_fr),
        ))

    df = pd.DataFrame(recs)
    if df.empty:
        return df

    df = df.sort_values("score", ascending=False).reset_index(drop=True)

    # selection with constraints
    out: List[pd.Series] = []
    fr_n = 0
    low_used = 0

    for _, row in df.iterrows():
        if len(out) >= int(topk):
            break

        c_int = int(row["cnt_reviews"])
        if c_int < int(low_cnt_threshold):
            if low_used >= int(max_low_cnt_in_topk):
                continue
            low_used += 1

        if bool(row["same_franchise_flag"]):
            if fr_n >= int(max_fr_in_topk):
                continue
            fr_n += 1

        out.append(row)

    return pd.DataFrame(out).reset_index(drop=True)

if __name__ == "__main__":
    b = build_index()
    print("✅ Index ok. Coverage:", float((np.asarray(b["cnt"]) > 0).mean()))
