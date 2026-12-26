import os

import numpy as np
import pandas as pd

os.makedirs("app_data", exist_ok=True)

nodes = pd.read_csv("data/node_names.tsv", sep="\t")
triples = pd.read_csv("data/triples.tsv", sep="\t")

keep = ["CbG", "CdG", "CuG", "DaG", "DdG", "DuG", "GpPW", "CrC", "CtD", "CpD"]
t = triples[triples["relation"].isin(keep)]
used = set(t["head"]) | set(t["tail"])
n = nodes[nodes["kind"].isin(["Compound", "Disease"]) | nodes["id"].isin(used)]

n.to_csv("app_data/node_names.tsv.gz", sep="\t", index=False)
t.to_csv("app_data/triples.tsv.gz", sep="\t", index=False)

score = np.load("results/RotatE_100ep_scores.npy")
np.save("app_data/scores.npy", score.astype(np.float32))

for f in os.listdir("app_data"):
    print(f, round(os.path.getsize(os.path.join("app_data", f)) / 1e6, 1), "MB")