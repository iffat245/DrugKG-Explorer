import json
import os
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

TOP = 30
LIVE_APP = "https://drugkg-explorer-kdnhbrgrczsuxcezhbiybs.streamlit.app"
REPO = "https://github.com/iffat245/DrugKG-Explorer"
RA = "Disease::DOID:7148"

nodes = pd.read_csv("app_data/node_names.tsv.gz", sep="\t")
triples = pd.read_csv("app_data/triples.tsv.gz", sep="\t")
score = np.load("app_data/scores.npy")
names = dict(zip(nodes["id"], nodes["name"]))
compounds = nodes[nodes["kind"] == "Compound"]["id"].tolist()
diseases = nodes[nodes["kind"] == "Disease"]["id"].tolist()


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

known_by = defaultdict(set)
for rel in (["CtD"], ["CpD"]):
    for comp, dset in link_sets(rel).items():
        for dis in dset:
            known_by[dis].add(comp)

lit = {}
if os.path.exists("app_data/ra_final.csv"):
    l = pd.read_csv("app_data/ra_final.csv")
    lit = {r["drug"]: (int(r["pubmed_hits"]), str(r["literature_status"])) for _, r in l.iterrows()}

data = {}
for j, d in enumerate(diseases):
    col = score[:, j]
    known = known_by[d]
    d_genes = dis_genes[d]
    d_pw = set()
    for g in d_genes:
        d_pw |= gene_pw[g]
    rows = []
    for pos, i in enumerate(np.argsort(-col)):
        c = compounds[i]
        if c in known:
            continue
        shared = sorted(comp_genes[c] & d_genes, key=lambda g: str(names[g]))
        pw = Counter()
        for g in comp_genes[c]:
            for p in gene_pw[g]:
                if p in d_pw:
                    pw[p] += 1
        drug = str(names[c])
        papers, status = (None, "")
        if d == RA and drug in lit:
            papers, status = lit[drug]
        rows.append({
            "drug": drug,
            "rank": pos + 1,
            "genes_n": len(shared),
            "genes": [str(names[g]) for g in shared[:10]],
            "pathways": [str(names[p]) for p, _ in pw.most_common(6)],
            "similar": [str(names[x]) for x in similar[c] if x in known],
            "papers": papers,
            "lit": status,
        })
        if len(rows) >= TOP:
            break
    data[str(names[d])] = {"hidden": len(known), "rows": rows}

TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>DrugKG Explorer</title>
<style>
:root{--bg:#E9DCC3;--ink:#3B2A2A;--pink:#DB2777;--line:#CDB98F;--muted:#6E5E4E}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;line-height:1.55}
.wrap{max-width:980px;margin:0 auto;padding:28px 16px 48px}
h1{margin:0;font-size:2rem}
.tag{margin:4px 0 0;color:var(--muted)}
.links a{color:var(--pink);font-weight:600;text-decoration:none;margin-right:18px}
.links{margin:10px 0 22px}
h2{font-size:1.2rem;margin:28px 0 6px}
select{font-size:1rem;padding:7px 10px;border-radius:6px;border:1px solid var(--line);background:#F6EEDD;color:var(--ink);max-width:100%}
.note{color:var(--muted);font-size:.9rem;margin:6px 0 10px}
.tablewrap{overflow-x:auto}
table{width:100%;border-collapse:collapse;font-size:.95rem}
th{text-align:left;padding:8px 10px;border-bottom:2px solid var(--line);color:var(--muted);font-weight:600}
td{padding:8px 10px;border-bottom:1px solid var(--line)}
tr.main{cursor:pointer}
tr.main:hover{background:#DFCEAA}
tr.detail{display:none;background:#EFE3CB}
tr.detail.open{display:table-row}
.chip{display:inline-block;background:#D8C6A0;border-radius:999px;padding:1px 10px;margin:2px;font-size:.82rem}
.chip.pw{background:#F5C6DC;color:#6B1A3E}
.ev h4{margin:8px 0 3px;font-size:.92rem}
ul{margin:6px 0;padding-left:20px}
.foot{margin-top:30px;color:var(--muted);font-size:.85rem}
</style>
</head>
<body>
<div class="wrap">
<h1>DrugKG Explorer</h1>
<p class="tag">Explainable drug repurposing with knowledge graphs</p>
<div class="links"><a href="__REPO__">Code on GitHub</a><a href="__LIVE__">Interactive app</a></div>

<label for="disease">Disease</label>
<select id="disease"></select>
<h2 id="dtitle"></h2>
<p class="note" id="dnote"></p>
<div class="tablewrap"><table>
<thead><tr><th>Drug</th><th>Overall rank</th><th>Shared genes</th><th>PubMed papers</th><th>Literature</th></tr></thead>
<tbody id="rows"></tbody>
</table></div>
<p class="note">Click a row to see the genes and pathways behind a suggestion. PubMed counts are only available for rheumatoid arthritis. Rank is the drug's position among all 1,552 drugs, so the first rank shown can be above 1.</p>

<h2>About</h2>
<p>The page suggests existing drugs that might be repurposed for a disease. It uses the Hetionet knowledge graph and a RotatE model trained to predict which drugs treat which diseases. For each suggestion it lists the genes and pathways behind it.</p>
<table style="max-width:520px">
<thead><tr><th>Test on hidden treatments</th><th>Shared-gene baseline</th><th>RotatE</th></tr></thead>
<tbody>
<tr><td>AUROC</td><td>0.766</td><td>0.878</td></tr>
<tr><td>Found in top 10</td><td>6.6%</td><td>20.5%</td></tr>
<tr><td>Found in top 50</td><td>19.9%</td><td>45.0%</td></tr>
</tbody></table>
<p>Limits: only 3 rheumatoid arthritis treatments were in the hidden test set, Hetionet is a 2017 snapshot, cancer drugs rank high partly because they link to many genes, and PubMed counts are rough.</p>
<p class="foot">Computer-generated research hypotheses, not medical advice.</p>
</div>
<script>
const DATA = __DATA__;
const sel = document.getElementById("disease");
Object.keys(DATA).sort().forEach(n => {
  const o = document.createElement("option");
  o.value = n; o.textContent = n; sel.appendChild(o);
});
if (DATA["rheumatoid arthritis"]) sel.value = "rheumatoid arthritis";
function esc(s){return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");}
function render(){
  const name = sel.value;
  const d = DATA[name];
  document.getElementById("dtitle").textContent = "Candidate drugs for " + name;
  document.getElementById("dnote").textContent = d.hidden + " drugs already known for this disease are left out.";
  let html = "";
  d.rows.forEach(r => {
    const papers = r.papers === null ? "-" : r.papers;
    const lit = r.lit ? esc(r.lit) : "-";
    const genes = r.genes.length
      ? r.genes.map(g => `<span class="chip">${esc(g)}</span>`).join("")
      : `<span class="note">No shared genes. This suggestion comes from the wider network pattern.</span>`;
    const pws = r.pathways.length
      ? r.pathways.map(p => `<span class="chip pw">${esc(p)}</span>`).join("")
      : `<span class="note">No shared pathways found.</span>`;
    const example = r.genes.length ? `<div class="note">For example: ${esc(r.drug)} acts on ${esc(r.genes[0])}, which is linked to ${esc(name)}.</div>` : "";
    const sim = r.similar.length ? `<h4>Similar to known treatments</h4>${esc(r.similar.join(", "))}` : "";
    html += `<tr class="main"><td>${esc(r.drug)}</td><td>${r.rank}</td><td>${r.genes_n}</td><td>${papers}</td><td>${lit}</td></tr>`
      + `<tr class="detail"><td colspan="5"><div class="ev"><h4>Genes</h4>${genes}${example}<h4>Pathways</h4>${pws}${sim}</div></td></tr>`;
  });
  document.getElementById("rows").innerHTML = html;
}
document.getElementById("rows").addEventListener("click", e => {
  const tr = e.target.closest("tr.main");
  if (!tr) return;
  tr.nextElementSibling.classList.toggle("open");
});
sel.addEventListener("change", render);
render();
</script>
</body>
</html>
"""

payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
html = TEMPLATE.replace("__DATA__", payload).replace("__LIVE__", LIVE_APP).replace("__REPO__", REPO)
os.makedirs("docs", exist_ok=True)
with open("docs/index.html", "w", encoding="utf-8") as f:
    f.write(html)
print("Wrote docs/index.html", round(os.path.getsize("docs/index.html") / 1e6, 2), "MB")