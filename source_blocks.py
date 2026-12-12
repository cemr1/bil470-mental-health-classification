"""Per-source counts of Combined Data.csv (report Table I-b).

The released file has no source column, but it stores the nine source
datasets as contiguous blocks of rows. The block boundaries below were found
from the label changes along the file and checked against the source pages
(e.g. 3,725 rows for the 3k Conversations dataset, 6,982 for the Students
dataset). This script recomputes, for every block, the raw rows, the missing
statements, the rows left after the report's cleaning, and how many removed
duplicates have their first copy in another block.

Usage: python source_blocks.py "Combined Data.csv"
"""
import sys
import pandas as pd

BLOCKS = [  # (first row, last row, source dataset)
    (0, 6981, "Students Anxiety and Depression Dataset"),
    (6982, 27345, "Suicidal Mental Health Dataset"),
    (27346, 30183, "Human Stress Prediction"),
    (30184, 33908, "3k Conversations Dataset for Chatbot"),
    (33909, 35875, "Predicting Anxiety in Mental Health Data"),
    (35876, 37662, "Suicidal Tweet Detection Dataset"),
    (37663, 45393, "Depression Reddit Cleaned"),
    (45394, 47085, "Mental Health Dataset Bipolar"),
    (47086, 53042, "Reddit Mental Health Data"),
]


def main(path):
    raw = pd.read_csv(path)
    assert len(raw) == 53043
    raw["block"] = None
    for a, b, name in BLOCKS:
        raw.loc[a:b, "block"] = name
    assert raw["block"].notna().all()

    # same cleaning as the reproducibility notebook
    nm = raw.dropna(subset=["statement", "status"])
    n_lab = nm.groupby("statement")["status"].nunique()
    conflict = set(n_lab[n_lab > 1].index)
    no_conf = nm[~nm["statement"].isin(conflict)]
    clean = no_conf.drop_duplicates(subset=["statement"])
    assert len(clean) == 51055

    first_block = clean.set_index("statement")["block"]
    dups = no_conf[no_conf.duplicated(subset=["statement"])]
    cross = dups["statement"].map(first_block) != dups["block"]

    rows = []
    for a, b, name in BLOCKS:
        blk = raw[raw["block"] == name]
        rows.append({
            "source": name,
            "labels": ", ".join(f"{k} {v}" for k, v in blk["status"].value_counts().items()),
            "raw_rows": len(blk),
            "missing": int(blk["statement"].isna().sum()),
            "conflicting": int(nm[(nm["block"] == name) & nm["statement"].isin(conflict)].shape[0]),
            "dup_removed": int((dups["block"] == name).sum()),
            "dup_first_copy_elsewhere": int(((dups["block"] == name) & cross).sum()),
            "clean_rows": int((clean["block"] == name).sum()),
        })
    t = pd.DataFrame(rows)
    pd.set_option("display.width", 200); pd.set_option("display.max_colwidth", 60)
    print(t.to_string(index=False))
    print("\ntotals:", t[["raw_rows", "missing", "conflicting", "dup_removed",
                          "dup_first_copy_elsewhere", "clean_rows"]].sum().to_dict())
    t.to_csv("source_blocks.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "Combined Data.csv")
