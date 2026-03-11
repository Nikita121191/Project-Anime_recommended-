# qa_runner.py (robust: norm_q mapping + auto-queries fallback)
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List

import numpy as np
import pandas as pd

from app_title_to_recs import Searcher, norm_q
from build_recommender_best import build_index, recommend


# -------------------------
# Utils
# -------------------------
def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def as_list_ints(s: str) -> List[int]:
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return []
    s = str(s).strip()
    if not s:
        return []
    s = s.strip("[]")
    parts = []
    for sep in ["|", ",", ";"]:
        if sep in s:
            parts = [p.strip() for p in s.split(sep)]
            break
    if not parts:
        parts = [s]
    out: List[int] = []
    for p in parts:
        try:
            out.append(int(p))
        except Exception:
            pass
    return out


def hit_at_k(gold: List[int], recs: List[int], k: int) -> float:
    if not gold:
        return np.nan
    topk = recs[:k]
    return 1.0 if any(g in topk for g in gold) else 0.0


def mrr_at_k(gold: List[int], recs: List[int], k: int) -> float:
    if not gold:
        return np.nan
    topk = recs[:k]
    for i, rid in enumerate(topk, start=1):
        if rid in gold:
            return 1.0 / i
    return 0.0


def ndcg_at_k(gold: List[int], recs: List[int], k: int) -> float:
    if not gold:
        return np.nan
    topk = recs[:k]
    dcg = 0.0
    for i, rid in enumerate(topk, start=1):
        rel = 1.0 if rid in gold else 0.0
        if rel > 0:
            dcg += 1.0 / np.log2(i + 1.0)

    m = min(len(gold), k)
    idcg = 0.0
    for i in range(1, m + 1):
        idcg += 1.0 / np.log2(i + 1.0)
    return (dcg / idcg) if idcg > 0 else 0.0


# -------------------------
# Load expected (your format)
# -------------------------
def load_expected(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    need = {"query_display", "expected_ext_id"}
    if not need.issubset(set(df.columns)):
        raise ValueError(
            f"qa_expected_recs.csv must contain columns: {sorted(need)}. Got: {df.columns.tolist()}"
        )

    df = df.copy()
    df["query_display"] = df["query_display"].fillna("").astype(str)
    df["expected_ext_id"] = pd.to_numeric(df["expected_ext_id"], errors="coerce")
    df = df.dropna(subset=["query_display", "expected_ext_id"])
    df["expected_ext_id"] = df["expected_ext_id"].astype(int)

    if "expected_rank" in df.columns:
        df["expected_rank"] = pd.to_numeric(df["expected_rank"], errors="coerce")
    else:
        df["expected_rank"] = np.nan

    # ключ маппинга = norm_q(query_display)
    df["query_key"] = df["query_display"].map(norm_q)
    df = df[df["query_key"].astype(str).str.len() > 0]

    return df


def expected_map(df_expected: pd.DataFrame) -> Dict[str, List[int]]:
    """
    Map: query_key (norm_q) -> ordered unique expected_ext_id list
    """
    mp: Dict[str, List[int]] = {}
    for qk, g in df_expected.groupby("query_key"):
        gg = g.copy()
        if gg["expected_rank"].notna().any():
            gg = gg.sort_values("expected_rank", ascending=True)

        ids = gg["expected_ext_id"].astype(int).tolist()
        seen = set()
        out: List[int] = []
        for x in ids:
            if x in seen:
                continue
            seen.add(x)
            out.append(x)
        mp[str(qk)] = out
    return mp


# -------------------------
# Load queries (optional file)
# -------------------------
def load_queries_file(path: str) -> List[str]:
    lines: List[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            s = raw.strip()
            if not s or s.startswith("#"):
                continue
            lines.append(s)

    # unique preserve order
    seen = set()
    out: List[str] = []
    for q in lines:
        k = q.strip().lower()
        if k in seen:
            continue
        seen.add(k)
        out.append(q)
    return out


def make_queries_from_expected(df_expected: pd.DataFrame) -> List[str]:
    # берём query_display как “человеческий” запрос
    vals = df_expected["query_display"].dropna().astype(str).tolist()

    seen = set()
    out: List[str] = []
    for q in vals:
        q = q.strip()
        if not q:
            continue
        k = norm_q(q)
        if not k or k in seen:
            continue
        seen.add(k)
        out.append(q)
    return out


# -------------------------
# Matching policy
# -------------------------
def classify_match(sim: float, gap: float, min_sim: float, min_gap: float) -> str:
    if np.isnan(sim):
        return "not_found"
    if sim < min_sim:
        return "low_sim"
    if gap < min_gap:
        return "low_gap"
    return "ok"


# -------------------------
# Worst-case ranking
# -------------------------
def worstness(match_status: str, sim: float, gap: float, ndcg10: float) -> float:
    base = {"not_found": 1000.0, "low_sim": 200.0, "low_gap": 80.0, "ok": 0.0}.get(match_status, 0.0)
    s_pen = float(max(0.0, 1.0 - (sim if np.isfinite(sim) else 0.0))) * 20.0
    g_pen = float(max(0.0, 0.20 - (gap if np.isfinite(gap) else 0.0))) * 50.0
    n_pen = float(max(0.0, 1.0 - ndcg10)) * 10.0 if np.isfinite(ndcg10) else 0.0
    return base + s_pen + g_pen + n_pen


# -------------------------
# CLI
# -------------------------
def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--expected", required=True, help="Path to qa_expected_recs.csv (your format)")
    ap.add_argument("--outdir", required=True, help="Output directory")

    # queries are OPTIONAL now
    ap.add_argument("--queries", default="", help="Path to qa_queries.txt (optional). If missing -> use expected.query_display")

    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--oversample", type=int, default=3000)
    ap.add_argument("--worst", type=int, default=10)
    ap.add_argument("--min_sim", type=float, default=0.62)
    ap.add_argument("--min_gap", type=float, default=0.06)
    return ap


def main():
    ap = build_argparser()

    # важно для ноутбука: игнорим мусорные argv (например -f ...kernel.json)
    args, _unknown = ap.parse_known_args()

    t0 = time.time()
    ensure_dir(args.outdir)

    # Load expected first (so we can fallback to it)
    exp_df = load_expected(args.expected)
    gold_map = expected_map(exp_df)

    # Load queries: file if exists else from expected
    queries: List[str]
    qpath = (args.queries or "").strip()
    if qpath and os.path.exists(qpath):
        queries = load_queries_file(qpath)
    else:
        queries = make_queries_from_expected(exp_df)

    # Build model once
    bundle = build_index()
    dim = bundle["dim"].copy()
    if "_display" not in dim.columns:
        dim["_display"] = dim[bundle["title_col"]].fillna("").astype(str)
    bundle["dim"] = dim

    # ext_id -> title (pretty)
    ext2title: Dict[int, str] = {}
    if "ext_id" in dim.columns:
        for _, r in dim.iterrows():
            try:
                ext2title[int(r["ext_id"])] = str(r["_display"])
            except Exception:
                pass

    searcher = Searcher(dim)

    # -------------------------
    # Run matching + recs
    # -------------------------
    rows_match = []
    rows_recs = []

    for q in queries:
        q_key = norm_q(q)
        gold = gold_map.get(q_key, [])

        cand = searcher.search(q, topn=5)

        if cand is None or cand.empty:
            rows_match.append(dict(
                query=q,
                query_key=q_key,
                matched_ext_id=np.nan,
                matched_title="",
                sim=np.nan,
                sim_rf=np.nan,
                sim_tfidf=np.nan,
                gap=np.nan,
                match_status="not_found",
            ))
            rows_recs.append(dict(
                query=q,
                query_key=q_key,
                matched_ext_id=np.nan,
                matched_title="",
                gold_ext_ids="|".join(map(str, gold)),
                topk_ext_ids="",
                hit_at_5=np.nan,
                hit_at_10=np.nan,
                mrr_at_10=np.nan,
                ndcg_at_10=np.nan,
            ))
            continue

        t1 = float(cand.loc[0, "sim"])
        t2 = float(cand.loc[1, "sim"]) if len(cand) > 1 else 0.0
        gap = float(t1 - t2)

        status = classify_match(t1, gap, args.min_sim, args.min_gap)
        matched_ext = int(cand.loc[0, "ext_id"])
        matched_title = str(cand.loc[0, "title"])

        rows_match.append(dict(
            query=q,
            query_key=q_key,
            matched_ext_id=matched_ext,
            matched_title=matched_title,
            sim=float(cand.loc[0, "sim"]),
            sim_rf=float(cand.loc[0, "sim_rf"]),
            sim_tfidf=float(cand.loc[0, "sim_tfidf"]),
            gap=gap,
            match_status=status,
        ))

        df_recs = recommend(
            bundle=bundle,
            ext_id_query=matched_ext,
            topk=int(args.topk),
            oversample=int(args.oversample),
            verbose=False,
            debug=False,
        )

        rec_ids: List[int] = []
        if df_recs is not None and (not df_recs.empty) and ("ext_id" in df_recs.columns):
            rec_ids = [int(x) for x in df_recs["ext_id"].tolist()]

        h5 = hit_at_k(gold, rec_ids, 5)
        h10 = hit_at_k(gold, rec_ids, 10)
        mrr10 = mrr_at_k(gold, rec_ids, 10)
        ndcg10 = ndcg_at_k(gold, rec_ids, 10)

        rows_recs.append(dict(
            query=q,
            query_key=q_key,
            matched_ext_id=matched_ext,
            matched_title=matched_title,
            gold_ext_ids="|".join(map(str, gold)),
            topk_ext_ids="|".join(map(str, rec_ids)),
            hit_at_5=float(h5) if np.isfinite(h5) else np.nan,
            hit_at_10=float(h10) if np.isfinite(h10) else np.nan,
            mrr_at_10=float(mrr10) if np.isfinite(mrr10) else np.nan,
            ndcg_at_10=float(ndcg10) if np.isfinite(ndcg10) else np.nan,
        ))

    df_match = pd.DataFrame(rows_match)
    df_recs = pd.DataFrame(rows_recs)

    # -------------------------
    # Summary (evaluate only where gold exists)
    # -------------------------
    has_gold = df_recs["gold_ext_ids"].fillna("").astype(str).str.len().gt(0)
    df_eval = df_recs[has_gold].copy()

    summary = dict(
        n_queries=int(len(queries)),
        n_expected_queries=int(exp_df["query_key"].nunique()),
        n_queries_with_gold=int(has_gold.sum()),
        n_eval=int(df_eval["hit_at_10"].notna().sum()),
        n_matched=int((df_match["match_status"] != "not_found").sum()),
        match_ok=int((df_match["match_status"] == "ok").sum()),
        match_low_gap=int((df_match["match_status"] == "low_gap").sum()),
        match_low_sim=int((df_match["match_status"] == "low_sim").sum()),
        match_not_found=int((df_match["match_status"] == "not_found").sum()),
        mean_sim=float(np.nanmean(df_match["sim"])) if len(df_match) else None,
        mean_gap=float(np.nanmean(df_match["gap"])) if len(df_match) else None,
        hit_at_5_mean=float(np.nanmean(df_eval["hit_at_5"])) if len(df_eval) else None,
        hit_at_10_mean=float(np.nanmean(df_eval["hit_at_10"])) if len(df_eval) else None,
        mrr_at_10_mean=float(np.nanmean(df_eval["mrr_at_10"])) if len(df_eval) else None,
        ndcg_at_10_mean=float(np.nanmean(df_eval["ndcg_at_10"])) if len(df_eval) else None,
        elapsed_sec=float(time.time() - t0),
        args=dict(
            queries_path=os.path.abspath(qpath) if qpath else "",
            expected_path=os.path.abspath(args.expected),
            outdir=os.path.abspath(args.outdir),
            topk=int(args.topk),
            oversample=int(args.oversample),
            worst=int(args.worst),
            min_sim=float(args.min_sim),
            min_gap=float(args.min_gap),
        ),
    )

    # -------------------------
    # Worst cases
    # -------------------------
    dfw = df_match.merge(
        df_recs[["query", "query_key", "topk_ext_ids", "gold_ext_ids", "ndcg_at_10"]],
        on=["query", "query_key"],
        how="left",
    ).copy()

    dfw["worst_score"] = dfw.apply(
        lambda r: worstness(
            match_status=str(r["match_status"]),
            sim=float(r["sim"]) if pd.notna(r["sim"]) else np.nan,
            gap=float(r["gap"]) if pd.notna(r["gap"]) else np.nan,
            ndcg10=float(r["ndcg_at_10"]) if pd.notna(r["ndcg_at_10"]) else np.nan,
        ),
        axis=1,
    )
    dfw = dfw.sort_values("worst_score", ascending=False)
    dfw_head = dfw.head(max(1, int(args.worst))) if len(dfw) else dfw

    worst_path = os.path.join(args.outdir, "worst_cases.txt")
    with open(worst_path, "w", encoding="utf-8") as f:
        if dfw_head is None or dfw_head.empty:
            f.write("worst_cases: <empty>\n")
        else:
            for _, r in dfw_head.iterrows():
                q = str(r["query"])
                f.write("=" * 80 + "\n")
                f.write(f"query: {q}\n")
                f.write(f"query_key: {r.get('query_key','')}\n")
                try:
                    f.write(f"match_status: {r['match_status']} | sim={float(r['sim']):.4f} | gap={float(r['gap']):.4f}\n")
                except Exception:
                    f.write(f"match_status: {r['match_status']} | sim={r.get('sim')} | gap={r.get('gap')}\n")

                cand = searcher.search(q, topn=5)
                if cand is None or cand.empty:
                    f.write("candidates: <empty>\n")
                else:
                    f.write("candidates:\n")
                    for i in range(len(cand)):
                        f.write(
                            f"  {i}) ext_id={int(cand.loc[i,'ext_id'])} | sim={float(cand.loc[i,'sim']):.4f} | {cand.loc[i,'title']}\n"
                        )

                gold = as_list_ints(r.get("gold_ext_ids", ""))
                recs = as_list_ints(r.get("topk_ext_ids", ""))

                f.write(f"gold_ext_ids: {gold}\n")
                f.write("top_recs:\n")
                for i, rid in enumerate(recs[: int(args.topk)], start=1):
                    ttl = ext2title.get(int(rid), "")
                    f.write(f"  {i:02d}) ext_id={rid} | {ttl}\n")

    # -------------------------
    # Write outputs
    # -------------------------
    match_path = os.path.join(args.outdir, "matching_results.csv")
    recs_path = os.path.join(args.outdir, "recs_results.csv")
    summary_path = os.path.join(args.outdir, "qa_summary.json")
    meta_path = os.path.join(args.outdir, "run_meta.json")

    df_match.to_csv(match_path, index=False)
    df_recs.to_csv(recs_path, index=False)

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    run_meta = dict(
        timestamp_unix=int(time.time()),
        python=sys.version,
        package=dict(rapidfuzz=("rapidfuzz" in sys.modules)),
        summary=summary,
    )
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(run_meta, f, ensure_ascii=False, indent=2)

    print("✅ QA done.")
    print("outdir:", args.outdir)
    print("files:", match_path, recs_path, summary_path, worst_path, meta_path)


if __name__ == "__main__":
    main()
