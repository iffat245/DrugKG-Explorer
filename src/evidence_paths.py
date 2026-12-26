from collections import Counter, defaultdict

import pandas as pd

DISEASE = "Disease::DOID:7148"
DNAME = "rheumatoid arthritis"

nodes = pd.read_csv("data/node_names.tsv", sep="\t")
triples = pd.read_csv("data/triples.tsv", sep="\t")
names = dict(zip(nodes["id"], nodes["name"]))
cand = pd.read_csv("results/ra_candidates.csv")


def link_sets(rels, both=False):
    sub = triples[triples["relation"].isin(rels)]
    out = defaultdict(set)
    for h, t in zip(sub["head"], sub["tail"]):
        out[h].add(t)
        if both:
            out[t].add(h)
    return out


comp_genes = link_sets(["CbG", "CdG", "CuG"])
dis_genes = link_sets(["DaG", "DdG", "DuG"])
gene_pw = link_sets(["GpPW"])
similar = link_sets(["CrC"], both=True)

known = set(triples[(triples["relation"] == "CtD") & (triples["tail"] == DISEASE)]["head"])
d_genes = dis_genes[DISEASE]
d_pathways = set()
for g in d_genes:
    d_pathways |= gene_pw[g]

rows = []
for _, r in cand.iterrows():
    c = r["compound_id"]
    shared = sorted(comp_genes[c] & d_genes, key=lambda g: names[g])
    pw = Counter()
    for g in comp_genes[c]:
        for p in gene_pw[g]:
            if p in d_pathways:
                pw[p] += 1
    similar_known = [names[x] for x in similar[c] if x in known]
    example = f"{r['drug']} -> {names[shared[0]]} -> {DNAME}" if shared else ""
    rows.append({
        "drug": r["drug"],
        "score": r["score"],
        "overall_rank": r["overall_rank"],
        "n_shared_genes": len(shared),
        "shared_genes": "; ".join(names[g] for g in shared[:8]),
        "top_pathways": "; ".join(names[p] for p, _ in pw.most_common(5)),
        "similar_known_drugs": "; ".join(similar_known),
        "example_path": example,
    })

out = pd.DataFrame(rows)
out.to_csv("results/ra_evidence.csv", index=False)
print(out[["drug", "n_shared_genes", "shared_genes", "similar_known_drugs"]].head(15).to_string(index=False))