# labels_merge.py
import pandas as pd
from collections import Counter

paths = [
    "/kaggle/input/lba-csv/label_batch_v1_answer.csv",
    "/kaggle/input/lba-csv2/label_batch_v2_answer.csv",
    "/kaggle/input/lba-csv3/label_batch_v3_answer.csv",
]

frames = []
for p in paths:
    df = pd.read_csv(p)
    df.columns = [c.strip().lower() for c in df.columns]
    frames.append(df[["review_id","ext_id","label"]])

lbl = pd.concat(frames, ignore_index=True)

# нормализация меток без silent downcasting
norm_map = {
    "1":1,"0":0, 1:1, 0:0,
    "true":1,"false":0,
    "yes":1,"no":0,
    "y":1,"n":0,
    "да":1,"нет":0
}
lbl["label"] = lbl["label"].astype(str).str.strip().str.lower().map(norm_map)
lbl = lbl.dropna(subset=["label"])
lbl["label"] = lbl["label"].astype("Int64")

# конфликт-резолв: majority -> last wins (если поровну)
lbl["_key"] = lbl["review_id"].astype(str) + "§" + lbl["ext_id"].astype(str)
majority = (lbl.groupby("_key")["label"].apply(lambda s: Counter(s.dropna().tolist()).most_common(2)).reset_index())
maj_pick = {}
for k, votes in zip(majority["_key"], majority["label"]):
    if len(votes)==0: continue
    if len(votes)==1 or votes[0][1] != votes[1][1]:
        maj_pick[k] = votes[0][0]  # победитель
# применим majority, а затем поверх — last-wins на равных
lbl_sorted = lbl.sort_values(by=["_key"]).copy()
lbl_sorted["label_major"] = lbl_sorted["_key"].map(maj_pick)
lbl_sorted["label_final"] = lbl_sorted["label_major"].copy()
mask_no_major = lbl_sorted["label_major"].isna()
# last-wins для тех, где majority не определён (ничья)
lbl_sorted.loc[mask_no_major, "label_final"] = lbl_sorted.loc[mask_no_major].groupby("_key")["label"].transform("last")
lbl_sorted["label_final"] = lbl_sorted["label_final"].astype("Int64")

lbl_final = (lbl_sorted.drop_duplicates(subset=["_key"], keep="last")
                        .drop(columns=["_key","label_major"])
                        .rename(columns={"label_final":"label"}))

lbl_final = lbl_final[["review_id","ext_id","label"]].reset_index(drop=True)
lbl_final.to_csv("/kaggle/working/labels_all.csv", index=False)

print(f"labels_all: {len(lbl_final)}  (+1: {(lbl_final['label']==1).sum()}, 0: {(lbl_final['label']==0).sum()})")
