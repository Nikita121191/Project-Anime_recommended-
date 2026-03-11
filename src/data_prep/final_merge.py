# final_merge.py
import pandas as pd

DF_REV_EN = "/kaggle/working/df_rev_en.csv"      # review_id, Anime, rev_en
DF_EXT_EN = "/kaggle/working/df_ext_en.csv"      # ext_id, Title, title_en

A_AUTO_CLEAN = "/kaggle/working/A_auto_clean.csv"
AUTO_V2_OPT  = "/kaggle/working/auto_v2_scored.csv"
MANUAL_OPT   = "/kaggle/working/review_queue_approved.csv"

OUT_MERGED   = "/kaggle/working/merged_final.csv"

# --- загрузка ---
df_rev_en = pd.read_csv(DF_REV_EN)
df_ext_en = pd.read_csv(DF_EXT_EN)

# приведение типов ext_id к Int64
if "ext_id" in df_ext_en.columns:
    df_ext_en["ext_id"] = pd.to_numeric(df_ext_en["ext_id"], errors="coerce").astype("Int64")

links = pd.read_csv(A_AUTO_CLEAN)[["review_id","ext_id"]].assign(source="auto_v1")
links["ext_id"] = pd.to_numeric(links["ext_id"], errors="coerce").astype("Int64")

# подмешаем auto_v2 / manual при наличии
def _maybe_cat(path, src):
    try:
        df = pd.read_csv(path)[["review_id","ext_id"]].copy()
        df["ext_id"] = pd.to_numeric(df["ext_id"], errors="coerce").astype("Int64")
        df["source"] = src
        return df
    except FileNotFoundError:
        return None

x = _maybe_cat(AUTO_V2_OPT, "auto_v2");  links = pd.concat([links, x], ignore_index=True) if x is not None else links
x = _maybe_cat(MANUAL_OPT, "manual");    links = pd.concat([links, x], ignore_index=True) if x is not None else links

prio = {"manual":3, "auto_v2":2, "auto_v1":1}
links["prio"] = links["source"].map(prio).fillna(0)

links = (links.sort_values(["review_id","prio"], ascending=[True,False])
               .drop_duplicates(subset=["review_id"]))

# --- мердж ---
merged = (df_rev_en
    .merge(links[["review_id","ext_id","source"]], on="review_id", how="left")
    .merge(df_ext_en.add_prefix("ext_"), left_on="ext_id", right_on="ext_ext_id", how="left")
)

# валидации
assert not links["review_id"].duplicated().any(), "Дубликаты по review_id в links."

bad_link = merged[merged["source"].notna() & merged["ext_ext_id"].isna()]
if len(bad_link):
    print("WARN: source present but ext link missing:", len(bad_link))
    # по желанию можно «обнулить» source для честного отчёта
    # merged.loc[bad_link.index, "source"] = pd.NA

# Проверим на рассинхрон типов/наличие ext_id в df_ext_en
missing_ext_ids = set(links["ext_id"].dropna()) - set(df_ext_en["ext_id"].dropna())
if len(missing_ext_ids):
    print("WARN: ext_id в links отсутствуют в df_ext_en:", len(missing_ext_ids))

merged.to_csv(OUT_MERGED, index=False)
print(f"merged_final: {len(merged)} → {OUT_MERGED}")
print("coverage (имеют линк):", merged["ext_ext_id"].notna().mean())

top = (merged.dropna(subset=["ext_ext_id"])
             .groupby("ext_ext_id")["review_id"].nunique()
             .sort_values(ascending=False).head(10))
print("top ext_id by #reviews:\n", top)
