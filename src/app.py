import glob
import os
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="DrugKG Explorer", layout="wide")


@st.cache_resource
def load():
    nodes = pd.read_csv("data/node_names.tsv", sep="\t")
    triples = pd.read_csv("data/triples.tsv", sep="\t")
    score = np.load(max(glob.glob("results/*_scores.npy"), key=os.path.getmtime))

    def link_sets(rels, both=False):
        sub = triples[triples["relation"].isin(rels)]
        out = defaultdict(set)
        for h, t in zip(sub["head"], sub["tail"]):
            out[h].add(t)
            if both:
                out[t].add(h)
        return out

    data = {
        "names": dict(zip(nodes["id"], nodes["name"])),
        "compounds": nodes[nodes["kind"] == "Compound"]["id"].tolist(),
        "diseases": nodes[nodes["kind"] == "Disease"]["id"].tolist(),
        "score": score,
        "comp_genes": link_sets(["CbG", "CdG", "CuG"]),
        "dis_genes": link_sets(["DaG", "DdG", "DuG"]),
        "gene_pw": link_sets(["GpPW"]),
        "similar": link_sets(["CrC"], both=True),
        "treats": link_sets(["CtD"], both=False),
        "palliates": link_sets(["CpD"], both=False),
    }
    treated_by = defaultdict(set)
    for comp, dis_set in data["treats"].items():
        for dis in dis_set:
            treated_by[dis].add(comp)
    palliated_by = defaultdict(set)
    for comp, dis_set in data["palliates"].items():
        for dis in dis_set:
            palliated_by[dis].add(comp)
    data["treated_by"] = treated_by
    data["palliated_by"] = palliated_by
    return data


D = load()
names = D["names"]

st.title("DrugKG Explorer")
st.caption("Explainable drug repurposing with knowledge graphs")

disease_names = sorted({names[d]: d for d in D["diseases"]}.keys())
default = disease_names.index("rheumatoid arthritis") if "rheumatoid arthritis" in disease_names else 0
choice = st.sidebar.selectbox("Disease", disease_names, index=default)
top_n = st.sidebar.slider("Number of candidates", 5, 50, 20)

disease_id = next(d for d in D["diseases"] if names[d] == choice)
col = D["score"][:, D["diseases"].index(disease_id)]
known = D["treated_by"][disease_id] | D["palliated_by"][disease_id]

df = pd.DataFrame({
    "compound_id": D["compounds"],
    "drug": [names[c] for c in D["compounds"]],
    "score": col,
})
df["overall_rank"] = df["score"].rank(ascending=False).astype(int)
df = df[~df["compound_id"].isin(known)].sort_values("score", ascending=False).head(top_n)

lit = None
if disease_id == "Disease::DOID:7148" and os.path.exists("results/ra_final.csv"):
    lit = pd.read_csv("results/ra_final.csv")[["drug", "pubmed_hits", "literature_status"]]
    df = df.merge(lit, on="drug", how="left")

st.subheader(f"Top candidate drugs for {choice}")
st.dataframe(df.drop(columns=["compound_id"]), use_container_width=True, hide_index=True)

st.subheader("Why this drug?")
drug = st.selectbox("Pick a candidate", df["drug"].tolist())
cid = df[df["drug"] == drug]["compound_id"].iloc[0]

d_genes = D["dis_genes"][disease_id]
d_pathways = set()
for g in d_genes:
    d_pathways |= D["gene_pw"][g]

shared = sorted(D["comp_genes"][cid] & d_genes, key=lambda g: names[g])
pw = Counter()
for g in D["comp_genes"][cid]:
    for p in D["gene_pw"][g]:
        if p in d_pathways:
            pw[p] += 1
similar_known = [names[x] for x in D["similar"][cid] if x in known]

c1, c2, c3 = st.columns(3)
c1.metric("Shared genes", len(shared))
c2.metric("Shared pathways", len(pw))
c3.metric("Similar known drugs", len(similar_known))

if shared:
    st.write("**Gene paths:**")
    for g in shared[:10]:
        st.write(f"{drug} → {names[g]} → {choice}")
if pw:
    st.write("**Top shared pathways:** " + "; ".join(names[p] for p, _ in pw.most_common(5)))
if similar_known:
    st.write("**Chemically similar to known treatments:** " + ", ".join(similar_known))
if lit is not None:
    row = lit[lit["drug"] == drug]
    if len(row):
        st.write(f"**PubMed papers mentioning {drug} and {choice}:** {int(row['pubmed_hits'].iloc[0])}")

st.warning("These are computer-generated research hypotheses, not medical advice.")