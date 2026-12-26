import time

import pandas as pd
import requests

DNAME = "rheumatoid arthritis"
df = pd.read_csv("results/ra_evidence.csv")


def pubmed_count(drug):
    term = f'"{drug}"[Title/Abstract] AND "{DNAME}"[Title/Abstract]'
    try:
        r = requests.get(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
            params={"db": "pubmed", "term": term, "retmode": "json", "retmax": 0},
            timeout=30,
        )
        return int(r.json()["esearchresult"]["count"])
    except Exception as e:
        print("Failed for", drug, e)
        return -1


counts = []
for drug in df["drug"]:
    counts.append(pubmed_count(drug))
    time.sleep(0.4)

df["pubmed_hits"] = counts


def label(n):
    if n < 0:
        return "check failed"
    if n == 0:
        return "no papers found (novel)"
    if n < 20:
        return "some papers"
    return "well studied"


df["literature_status"] = df["pubmed_hits"].map(label)
df.to_csv("results/ra_final.csv", index=False)
print(df[["drug", "score", "n_shared_genes", "pubmed_hits", "literature_status"]].to_string(index=False))