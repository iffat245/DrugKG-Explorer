import pandas as pd

nodes = pd.read_csv("data/hetionet-nodes.tsv", sep="\t")
edges = pd.read_csv("data/hetionet-edges.sif.gz", sep="\t")

print(nodes["kind"].value_counts())
print(edges["metaedge"].value_counts().head(10))

diseases = nodes[(nodes["kind"] == "Disease") &
                 nodes["name"].str.contains("osteo|arthritis", case=False)]
ctd = edges[edges["metaedge"] == "CtD"]

for _, row in diseases.iterrows():
    n = (ctd["target"] == row["id"]).sum()
    print(row["id"], row["name"], "known treatments:", n)