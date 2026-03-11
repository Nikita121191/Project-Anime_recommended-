import re
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

try:
    from rapidfuzz import fuzz, process
    _RF = True
except ImportError:
    _RF = False

from build_recommender_best import build_index, recommend, base_key, token_set_ratio

MIN_SIM = 0.62
MIN_GAP = 0.06

def norm_q(s: str) -> str:
    if not isinstance(s, str):
        return ""
    s = s.lower().replace("ё", "е").strip()
    s = re.sub(r"[«»\"']", " ", s)
    s = re.sub(r"\[(?:тв|tv|ova|ona|special|movie|film)[^\]]*\]", " ", s, flags=re.I)
    s = re.sub(r"[\-:]+", " ", s)
    s = re.sub(r"[^a-zа-я0-9 ]+", " ", s, flags=re.I)
    return re.sub(r"\s+", " ", s).strip()

def _rf(q: str, s: str) -> float:
    if _RF:
        return float(fuzz.token_set_ratio(q, s)) / 100.0
    return float(token_set_ratio(q, s)) / 100.0

_URL_RE = re.compile(r"^https?://", re.I)

def _make_alias(row: pd.Series) -> str:
    parts = []
    for c in ("_display", "Title", "title", "title_ru", "ru_title", "name_ru", "title_en", "english"):
        if c in row.index:
            v = str(row[c] or "").strip()
            if not v:
                continue
            if _URL_RE.match(v):
                continue
            if "http" in v.lower():
                continue
            parts.append(v)
            parts.append(base_key(v))
    return norm_q(" | ".join(p for p in parts if p))

class Searcher:
    def __init__(self, dim: pd.DataFrame):
        self.dim = dim.reset_index(drop=True).copy()
        self.aliases = self.dim.apply(_make_alias, axis=1).tolist()

        self.vect_word = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=1,
            max_features=120_000,
            sublinear_tf=True,
        )
        Xw = self.vect_word.fit_transform(self.aliases)
        self.Xw = normalize(Xw, "l2")

        self.vect_char = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=1,
            max_features=160_000,
            sublinear_tf=True,
        )
        Xc = self.vect_char.fit_transform(self.aliases)
        self.Xc = normalize(Xc, "l2")

    def search(self, query: str, topn: int = 5) -> pd.DataFrame:
        q = norm_q(query)
        if not q:
            return pd.DataFrame()

        qvw = normalize(self.vect_word.transform([q]), "l2")
        sw = (self.Xw @ qvw.T).toarray().ravel()

        qvc = normalize(self.vect_char.transform([q]), "l2")
        sc = (self.Xc @ qvc.T).toarray().ravel()

        tfidf_sim = 0.55 * sw + 0.45 * sc

        cands = set(np.argsort(-tfidf_sim)[:120].tolist())

        rf_map = {}
        if _RF:
            for (_, sc_rf, i) in process.extract(q, self.aliases, scorer=fuzz.token_set_ratio, limit=120):
                ii = int(i)
                cands.add(ii)
                rf_map[ii] = float(sc_rf) / 100.0

        rows = []
        for i in cands:
            rf = rf_map.get(i, _rf(q, self.aliases[i]))
            rows.append(dict(
                ext_id=int(self.dim.loc[i, "ext_id"]),
                title=str(self.dim.loc[i, "_display"]),
                sim_rf=float(rf),
                sim_tfidf=float(tfidf_sim[i]),
            ))

        out = pd.DataFrame(rows)
        if out.empty:
            return out

        out["sim"] = 0.66 * out["sim_rf"] + 0.34 * out["sim_tfidf"]
        return out.sort_values("sim", ascending=False).head(topn).reset_index(drop=True)

def _choose_candidate(cand: pd.DataFrame, interactive: bool = True) -> Optional[int]:
    if cand.empty:
        return None

    t1 = float(cand.loc[0, "sim"])
    t2 = float(cand.loc[1, "sim"]) if len(cand) > 1 else 0.0
    gap = t1 - t2

    if t1 >= MIN_SIM and gap >= MIN_GAP:
        print(f"\n✅ Автовыбор: {cand.loc[0,'title']}  (sim={t1:.4f})")
        return 0

    if not interactive:
        print(f"\n⚠️ Неуверенный матч, беру top-1: {cand.loc[0,'title']} (sim={t1:.4f})")
        return 0

    choice = input("\n⚠️ Матч неуверенный. Введи 0..4 для выбора, ИЛИ новое название, ИЛИ Enter=отмена: ").strip()
    if not choice:
        return None
    if choice.isdigit():
        idx = int(choice)
        if 0 <= idx < len(cand):
            return idx
        print("Нет такой строки.")
        return None
    return -1  # sentinel: new query string entered

def run_once(bundle, searcher: Searcher, query_title: str, topk: int = 10, oversample: int = 3000, interactive: bool = True, debug: bool = False) -> bool:
    cand = searcher.search(query_title, topn=5)
    if cand.empty:
        print(f"\n❌ '{query_title}' не найдено в базе.")
        return True

    print("\n=== Кандидаты ===")
    print(cand[["ext_id", "title", "sim", "sim_rf", "sim_tfidf"]].to_string(index=True))

    pick = _choose_candidate(cand, interactive=interactive)
    if pick is None:
        print("Ок, отмена.")
        return True

    if pick == -1:
        return False  # caller will ask for a new title and retry

    q_ext = int(cand.loc[pick, "ext_id"])
    q_ttl = str(cand.loc[pick, "title"])
    t_sim = float(cand.loc[pick, "sim"])

    print("\n=== Итоговый запрос ===")
    print(f"input: {query_title}")
    print(f"match: {q_ttl} | ext_id={q_ext} | title_sim={t_sim:.4f}")

    recs = recommend(
        bundle,
        q_ext,
        topk=topk,
        oversample=oversample,
        verbose=debug,
        debug=debug,
    )

    print("\n=== Top recommendations ===")
    if recs is None or recs.empty:
        print("Пусто — попробуй ослабить min_jacc / require_key_genre или проверь Genres.")
        return True

    cols = ["ext_id", "score", "title", "cnt_reviews", "w_rev", "w_meta", "same_franchise_flag"]
    cols = [c for c in cols if c in recs.columns]
    print(recs[cols].to_string(index=False))
    return True

def main():
    bundle = build_index()
    dim = bundle["dim"].copy()
    if "_display" not in dim.columns:
        dim["_display"] = dim[bundle["title_col"]].fillna("").astype(str)
    bundle["dim"] = dim

    searcher = Searcher(dim)

    print("=== Anime recommender CLI ===")
    print("Пустая строка — выход.\n")

    while True:
        q = input("Введите название аниме:  ").strip()
        if not q:
            break

        query_title = q
        while True:
            cont = run_once(bundle, searcher, query_title, topk=10, oversample=3000, interactive=True, debug=False)
            if cont:
                break
            new_q = input("\n↩️ Новый запрос: ").strip()
            if not new_q:
                print("Ок, отмена.")
                break
            query_title = new_q

    print("\n↑↓ for history. Search history with c-↑/c-↓")

if __name__ == "__main__":
    main()
