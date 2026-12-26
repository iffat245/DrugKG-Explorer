import os
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="DrugKG Explorer", layout="wide")


@st.cache_resource
def load():
    nodes = pd.read_csv("app_data/node_names.tsv.gz", sep="\t")
    triples = pd.read_csv("app_data/triples.tsv.gz", sep="\t")
    score = np.load("app_data/scores.npy")

    def link_sets(rels, both=False):
        sub = triples[triples["relation"].isin(rels)]
        out = defaultdict(set)
        for h, t in zip(sub["head"], sub["tail"]):
            out[h].add(t)
            if both:
                out[t].add(h)
        return out

    treated_by = defaultdict(set)
    for comp, dis_set in link_sets(["CtD"]).items():
        for dis in dis_set:
            treated_by[dis].add(comp)
    palliated_by = defaultdict(set)
    for comp, dis_set in link_sets(["CpD"]).items():
        for dis in dis_set:
            palliated_by[dis].add(comp)

    return {
        "names": dict(zip(nodes["id"], nodes["name"])),
        "compounds": nodes[nodes["kind"] == "Compound"]["id"].tolist(),
        "diseases": nodes[nodes["kind"] == "Disease"]["id"].tolist(),
        "score": score,
        "comp_genes": link_sets(["CbG", "CdG", "CuG"]),
        "dis_genes": link_sets(["DaG", "DdG", "DuG"]),
        "gene_pw": link_sets(["GpPW"]),
        "similar": link_sets(["CrC"], both=True),
        "treated_by": treated_by,
        "palliated_by": palliated_by,
    }


try:
    D = load()
except Exception as e:
    st.error("The app data could not be loaded. Please refresh the page or try again later.")
    st.exception(e)
    st.stop()

names = D["names"]


def clean(text):
    return str(text).replace("]", ")").replace("[", "(")


st.title("DrugKG Explorer")
st.caption("Explainable drug repurposing with knowledge graphs")

disease_names = sorted({names[d] for d in D["diseases"]})
default = disease_names.index("rheumatoid arthritis") if "rheumatoid arthritis" in disease_names else 0
choice = st.sidebar.selectbox("Disease", disease_names, index=default)
top_n = st.sidebar.selectbox("Candidates to show", [10, 20, 30, 50], index=1)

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
df["shared_genes"] = df["compound_id"].map(
    lambda c: len(D["comp_genes"][c] & D["dis_genes"][disease_id])
)

lit = None
if disease_id == "Disease::DOID:7148" and os.path.exists("app_data/ra_final.csv"):
    lit = pd.read_csv("app_data/ra_final.csv")[["drug", "pubmed_hits", "literature_status"]]
    df = df.merge(lit, on="drug", how="left")

tab1, tab2, tab3 = st.tabs(["Candidate drugs", "Why this drug?", "About"])

with tab1:
    st.subheader(f"Candidate drugs for {choice}")
    st.caption(
        "Rank is the drug's position among all 1,552 drugs. Drugs already known for "
        "this disease are left out, so the first rank shown can be above 1."
    )
    cols = ["drug", "overall_rank", "shared_genes"]
    if lit is not None:
        cols += ["pubmed_hits", "literature_status"]
    st.dataframe(
        df[cols],
        hide_index=True,
        column_config={
            "drug": st.column_config.TextColumn("Drug"),
            "overall_rank": st.column_config.NumberColumn("Overall rank"),
            "shared_genes": st.column_config.NumberColumn("Shared genes"),
            "pubmed_hits": st.column_config.NumberColumn("PubMed papers"),
            "literature_status": st.column_config.TextColumn("Literature"),
        },
    )

with tab2:
    drug = st.selectbox("Drug", df["drug"].tolist())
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

    st.write(f"{drug} shares {len(shared)} genes and {len(pw)} pathways with {choice}.")

    if shared:
        st.markdown("Genes")
        st.markdown(" ".join(f":gray-badge[{clean(names[g])}]" for g in shared[:20]))
        st.caption(f"For example: {drug} acts on {names[shared[0]]}, which is linked to {choice}.")
    else:
        st.caption("No shared genes. This suggestion comes from the wider network pattern.")

    if pw:
        st.markdown("Pathways")
        st.markdown(" ".join(f":primary-badge[{clean(names[p])}]" for p, _ in pw.most_common(6)))

    if similar_known:
        st.markdown("Similar to known treatments")
        st.write(", ".join(similar_known))

    if lit is not None:
        row = lit[lit["drug"] == drug]
        if len(row):
            st.markdown("Published research")
            st.write(f"{int(row['pubmed_hits'].iloc[0])} PubMed papers mention {drug} and {choice}.")

with tab3:
    st.write(
        "The app suggests existing drugs that might be repurposed for a disease. "
        "It uses the Hetionet knowledge graph and a RotatE model trained to predict "
        "which drugs treat which diseases. For each suggestion it lists the genes and "
        "pathways behind it."
    )
    st.markdown(
        """
| Test on hidden treatments | Shared-gene baseline | RotatE |
|---|---|---|
| AUROC | 0.766 | 0.878 |
| Found in top 10 | 6.6% | 20.5% |
| Found in top 50 | 19.9% | 45.0% |
"""
    )
    st.write(
        "Limits: only 3 rheumatoid arthritis treatments were in the hidden test set, "
        "Hetionet is a 2017 snapshot, cancer drugs rank high partly because they link to many genes, "
        "and PubMed counts are rough."
    )

st.caption("Computer-generated research hypotheses, not medical advice.")