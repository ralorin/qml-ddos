# Reads the original CICDDoS2019 CSV files of both days and keeps:
#  - every unique benign flow, from all the files of the day (the benign traffic of a single
#    file is small: the first version used only the 374 benign flows of 01-12/Syn.csv)
#  - the flows of the attacks that appear in both days
# Columns that identify the network are removed, then rows with NaN/inf and duplicated rows.
# The attacks in ATTACKS are kept up to MAX_PER_ATTACK unique flows per day (random, fixed seed).
#
# Usage: python 00_extract.py [day ...]   (both days if none is given)

import glob
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

from common import RAW_PATH, DATA_PATH, COLUMNS_TO_REMOVE, LABELS, ATTACKS

MAX_PER_ATTACK = 300000   # per day, for the attacks in ATTACKS (benign and UDP-Lag are kept whole)
CHUNK = 1000000           # rows read at a time; some files have several million rows

os.makedirs(DATA_PATH, exist_ok=True)

days = sys.argv[1:] or ["01-12", "03-11"]

for day in days:
    seen = set()                                    # hashes of the rows kept so far this day
    kept = defaultdict(list)                        # label -> list of data frames
    counts = defaultdict(lambda: defaultdict(int))  # (file, label) -> raw and unique counts
    feature_columns = None

    for path in sorted(glob.glob(f"{RAW_PATH}/{day}/*.csv")):
        name = os.path.basename(path)
        print(day, name, flush=True)
        for chunk in pd.read_csv(path, chunksize=CHUNK, low_memory=False):
            # most column names in the CSV files start with a space
            chunk.columns = [c.strip() for c in chunk.columns]
            chunk = chunk.drop(columns=[c.strip() for c in COLUMNS_TO_REMOVE])
            raw_labels = chunk.pop("Label").astype(str).str.strip()
            for l, k in raw_labels.value_counts().items():
                counts[(name, LABELS.get(l, l))]["raw"] += int(k)

            # labels that are not in LABELS map to NaN and are dropped here
            label = raw_labels.map(LABELS)
            wanted = label.notna().to_numpy()
            chunk, label = chunk[wanted], label[wanted]

            chunk = chunk.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
            ok = chunk.notna().all(axis=1).to_numpy()
            chunk, label = chunk[ok], label[ok]
            # the first chunk fixes the column order for the rest of the day
            if feature_columns is None:
                feature_columns = list(chunk.columns)
            chunk = chunk[feature_columns].astype(np.float64)
            chunk["label"] = label.to_numpy()

            # Duplicates: a row is dropped if the same features and label were already kept
            # (in an earlier chunk or file of the day) or appear earlier in this chunk.
            hashes = pd.util.hash_pandas_object(chunk, index=False).to_numpy()
            new = np.array([h not in seen for h in hashes], dtype=bool)
            _, first = np.unique(hashes, return_index=True)
            in_chunk_first = np.zeros(len(hashes), dtype=bool)
            in_chunk_first[first] = True
            keep = new & in_chunk_first
            seen.update(hashes[keep].tolist())
            chunk = chunk[keep]

            for l, part in chunk.groupby("label"):
                counts[(name, l)]["unique"] += len(part)
                kept[l].append(part)

    # random subsample of the large attacks; np.sort keeps the flows in their original order
    rng = np.random.default_rng(2019)
    parts = []
    for l, frames in kept.items():
        df_l = pd.concat(frames)
        if l in ATTACKS and len(df_l) > MAX_PER_ATTACK:
            df_l = df_l.iloc[np.sort(rng.choice(len(df_l), MAX_PER_ATTACK, replace=False))]
        print(day, l, "unique", sum(len(f) for f in frames), "kept", len(df_l), flush=True)
        parts.append(df_l)
    df = pd.concat(parts, ignore_index=True)
    df.to_parquet(f"{DATA_PATH}/day_{day}.parquet", index=False)

    # counts per file and label, for the data table of the article (50_stats.py)
    rows = [{"file": f, "label": l, **v} for (f, l), v in counts.items()]
    pd.DataFrame(rows).to_csv(f"{DATA_PATH}/counts_{day}.csv", index=False)
    print(day, df["label"].value_counts().to_dict(), flush=True)
