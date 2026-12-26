import glob
import os

import numpy as np
import pandas as pd

DISEASE = "Disease::DOID:7148"
TOP_N = 30

SCORES = max(glob.glob("results/*_scores.npy"), key=os.path.getmtime)
print("Using scores:", SCORES)
score = np.load(SCORES)

nodes = pd.read_csv("data/node_names.tsv", sep="\t")
triples = pd.read_csv("data/triples.tsv", sep="\t")
names = dict(zip(nodes["id"], nodes["name"]))

compounds = nodes[nodes["kind"] == "Compound"]["id"].tolist()
diseases = nodes[nodes["kind"] == "Disease"]["id"].tolist()
d = diseases.index(DISEASE)

treats = set(triples[(triples["relation"] == "CtD") & (triples["tail"] == DISEASE)]["head"])
palliates = set(triples[(triples["relation"] == "CpD") & (triples["tail"] == DISEASE)]["head"])

df = pd.DataFrame({
    "compound_id": compounds,
    "drug": [names[c] for c in compounds],
    "score": score[:, d],
})
df["overall_rank"] = df["score"].rank(ascending=False).astype(int)
df["known_status"] = df["compound_id"].map(
    lambda c: "treats" if c in treats else ("palliates" if c in palliates else "new")
)
df = df.sort_values("score", ascending=False)
df.to_csv("results/ra_all_ranked.csv", index=False)

top50 = df.head(50)
print("Known RA treatments found in the overall top 50:", (top50["known_status"] == "treats").sum(), "of", len(treats))

new = df[df["known_status"] == "new"].head(TOP_N)
new.to_csv("results/ra_candidates.csv", index=False)
print("\nTop new candidates:")
print(new[["drug", "score", "overall_rank"]].to_string(index=False))