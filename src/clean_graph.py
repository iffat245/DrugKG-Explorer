import pandas as pd

nodes = pd.read_csv("data/hetionet-nodes.tsv", sep="\t")
edges = pd.read_csv("data/hetionet-edges.sif.gz", sep="\t")

keep = ["CtD", "CpD", "CbG", "CdG", "CuG", "DaG", "DdG", "DuG",
        "GpPW", "GiG", "CrC", "DrD", "PCiC"]

missing = [k for k in keep if k not in set(edges["metaedge"])]
print("Missing edge types:", missing)

triples = edges[edges["metaedge"].isin(keep)].copy()
triples.columns = ["head", "relation", "tail"]
triples = triples.drop_duplicates()
triples.to_csv("data/triples.tsv", sep="\t", index=False)

nodes.to_csv("data/node_names.tsv", sep="\t", index=False)

print("Edges kept:", len(triples))
print(triples["relation"].value_counts())

used = set(triples["head"]) | set(triples["tail"])
print("Nodes used:", len(used))
print(nodes[nodes["id"].isin(used)]["kind"].value_counts())