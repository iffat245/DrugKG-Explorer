import os
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="DrugKG Explorer", layout="wide")

st.markdown(
    """
    <style>
    .hero {background: linear-gradient(135deg, #EC4899 0%, #DB2777 55%, #BE185D 100%);
           padding: 1.8rem 2.2rem; border-radius: 16px; margin-bottom: 1.2rem;}
    .hero .title {color: white; font-size: 2.2rem; font-weight: 700; line-height: 1.2;}
    .hero .sub {color: #FCE7F3; font-size: 1.05rem; margin-top: .3rem;}
    </style>
    <div class="hero">
      <div class="title">DrugKG Explorer</div>
      <div class="sub">Explainable drug repurposing with knowledge graphs</div>
    </div>
    """,
    unsafe_allow_html=True,
)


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


m1, m2, m3, m4 = st.columns(4)
m1.metric("Model AUROC", "0.878", "+0.112 vs baseline")
m2.metric("Hidden treatments in top 50", "45.0%", "+25.1 pts vs baseline")
m3.metric("Drugs in the graph", f"{len(D['compounds']):,}")
m4.metric("Diseases in the graph", f"{len(D['diseases']):,}")

disease_names = sorted({names[d] for d in D["diseases"]})
default = disease_names.index("rheumatoid arthritis") if "rheumatoid arthritis" in disease_names else 0
st.sidebar.header("Choose a disease")
choice = st.sidebar.selectbox("Disease", disease_names, index=default)
top_n = st.sidebar.selectbox("Number of candidates", [10, 20, 30, 50], index=1)
st.sidebar.caption("Rheumatoid arthritis is the main case study, with PubMed paper counts.")

disease_id = next(d for d in D["diseases"] if names[d] == choice)
col = D["score"][:, D["diseases"].index(disease_id)]
known = D["treated_by"][disease_id] | D["palliated_by"][disease_id]

smin, smax = float(col.min()), float(col.max())
df = pd.DataFrame({
    "compound_id": D["compounds"],
    "drug": [names[c] for c in D["compounds"]],
    "score": col,
})
df["match"] = ((df["score"] - smin) / (smax - smin) * 100).round(1)
df["overall_rank"] = df["score"].rank(ascending=False).astype(int)
df = df[~df["compound_id"].isin(known)].sort_values("score", ascending=False).head(top_n)

lit = None
if disease_id == "Disease::DOID:7148" and os.path.exists("app_data/ra_final.csv"):
    lit = pd.read_csv("app_data/ra_final.csv")[["drug", "pubmed_hits", "literature_status"]]
    df = df.merge(lit, on="drug", how="left")

tab1, tab2, tab3 = st.tabs(["Candidate drugs", "Why this drug?", "About"])

with tab1:
    st.subheader(f"Top candidate drugs for {choice}")
    st.caption(
        "Match strength is scaled from 0 to 100 across all drugs for this disease. "
        "Drugs already known to treat or relieve this disease are hidden."
    )
    cols = ["drug", "match", "overall_rank"]
    if lit is not None:
        cols += ["pubmed_hits", "literature_status"]
    st.dataframe(
        df[cols],
        hide_index=True,
        column_config={
            "drug": st.column_config.TextColumn("Drug"),
            "match": st.column_config.ProgressColumn("Match strength", min_value=0, max_value=100, format="%.0f"),
            "overall_rank": st.column_config.NumberColumn("Overall rank"),
            "pubmed_hits": st.column_config.NumberColumn("PubMed papers"),
            "literature_status": st.column_config.TextColumn("Literature"),
        },
    )
    st.bar_chart(df.set_index("drug")["match"], height=300)

with tab2:
    drug = st.selectbox("Pick a candidate drug", df["drug"].tolist())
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
    with c1.container(border=True):
        st.metric("Shared genes", len(shared))
    with c2.container(border=True):
        st.metric("Shared pathways", len(pw))
    with c3.container(border=True):
        st.metric("Similar known drugs", len(similar_known))

    st.markdown("##### Genes linking the drug to the disease")
    if shared:
        st.markdown(" ".join(f":gray-badge[{clean(names[g])}]" for g in shared[:20]))
        st.caption(
            f"Example path: {drug} → {names[shared[0]]} → {choice}. "
            "A shared gene means the drug acts on the gene, and the gene is linked to the disease."
        )
    else:
        st.info("No directly shared genes. This suggestion comes from the wider network pattern.")

    st.markdown("##### Biological pathways in common")
    if pw:
        st.markdown(" ".join(f":primary-badge[{clean(names[p])}]" for p, _ in pw.most_common(6)))
    else:
        st.info("No shared pathways found.")

    if similar_known:
        st.markdown("##### Similar to known treatments")
        st.write(", ".join(similar_known))

    if lit is not None:
        row = lit[lit["drug"] == drug]
        if len(row):
            st.markdown("##### Published research")
            st.write(
                f"{int(row['pubmed_hits'].iloc[0])} PubMed papers mention {drug} and {choice} "
                f"({row['literature_status'].iloc[0]})."
            )

with tab3:
    st.subheader("About this app")
    st.write(
        "DrugKG Explorer suggests existing drugs that might be repurposed for a disease. "
        "It uses the public Hetionet knowledge graph and a RotatE model trained to predict "
        "'drug treats disease' links. For every suggestion it shows the genes and pathways behind it."
    )
    st.markdown(
        """
| Measure | Simple shared-gene method | RotatE model |
|---|---|---|
| AUROC | 0.766 | **0.878** |
| Hidden treatments in the top 10 | 6.6% | **20.5%** |
| Hidden treatments in the top 50 | 19.9% | **45.0%** |
"""
    )
    st.markdown("**Limits**")
    st.write(
        "Only 3 rheumatoid arthritis treatments were in the hidden test set. "
        "Hetionet is a 2017 snapshot. Many cancer drugs rank high because they link to many genes. "
        "PubMed paper counts are rough."
    )
    st.warning("These are computer-generated research hypotheses, not medical advice.")