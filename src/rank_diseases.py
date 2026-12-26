import pandas as pd

nodes = pd.read_csv("data/hetionet-nodes.tsv", sep="\t")
edges = pd.read_csv("data/hetionet-edges.sif.gz", sep="\t")

diseases = nodes[nodes["kind"] == "Disease"][["id", "name"]].copy()

def count(metaedge, col, label):
    sub = edges[edges["metaedge"] == metaedge]
    c = sub.groupby(col).size().rename(label)
    return c

treat = count("CtD", "target", "treatments")
palliate = count("CpD", "target", "palliations")
genes = pd.concat([
    count("DaG", "source", "g1"),
    count("DdG", "source", "g2"),
    count("DuG", "source", "g3"),
], axis=1).fillna(0).sum(axis=1).rename("gene_links")

df = diseases.set_index("id").join([treat, palliate, genes]).fillna(0)
df[["treatments", "palliations", "gene_links"]] = df[["treatments", "palliations", "gene_links"]].astype(int)
df = df.sort_values("treatments", ascending=False)

df.to_csv("results/disease_ranking.csv")
print(df.head(30).to_string())