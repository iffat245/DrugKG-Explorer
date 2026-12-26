# DrugKG Explorer

Explainable drug repurposing with knowledge graphs.

- Results page (always on): https://iffat245.github.io/DrugKG-Explorer/
- Interactive app: https://drugkg-explorer-kdnhbrgrczsuxcezhbiybs.streamlit.app

Drug repurposing means finding new uses for drugs that already exist. This project suggests candidate drugs for a disease, using rheumatoid arthritis as the main example, and shows the genes and pathways behind each suggestion. The suggestions are research hypotheses, not medical advice.

## Method

1. The Hetionet knowledge graph links about 1,500 drugs, 20,000 genes, 1,800 pathways and 137 diseases. It lists 755 drug-treats-disease pairs.
2. 20% of those pairs (151) were hidden. A RotatE model from the PyKEEN library was trained on the rest.
3. The model scores every drug for a disease. Drugs already known for that disease are removed, and the rest are ranked.
4. For each candidate, the shared genes and pathways come from the graph. For rheumatoid arthritis, PubMed paper counts show which ideas are already studied.

## Results on the hidden treatments

| | Shared-gene baseline | TransE | RotatE |
|---|---|---|---|
| AUROC | 0.766 | 0.848 | 0.878 |
| Found in top 10 | 6.6% | 16.6% | 20.5% |
| Found in top 50 | 19.9% | 35.1% | 45.0% |

Of the 3 hidden rheumatoid arthritis treatments, Prednisone ranked 1st, Hydrocortisone 19th and Auranofin 48th out of 1,540 drugs.

## Limits

- Only 3 rheumatoid arthritis treatments were in the hidden test set, so the overall numbers are more reliable than the disease-specific ones.
- Hetionet is a 2017 snapshot.
- Many cancer drugs rank high partly because they link to many genes.
- Three retinoid drugs share an identical gene list and should be read as one idea.
- PubMed counts are rough.

## Run it yourself

Needs Python 3.11 on Windows (PowerShell).

```powershell
git clone https://github.com/iffat245/DrugKG-Explorer.git
cd DrugKG-Explorer
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-full.txt
mkdir data
Invoke-WebRequest -Uri "https://github.com/hetio/hetionet/raw/main/hetnet/tsv/hetionet-v1.0-edges.sif.gz" -OutFile "data\hetionet-edges.sif.gz"
Invoke-WebRequest -Uri "https://github.com/hetio/hetionet/raw/main/hetnet/tsv/hetionet-v1.0-nodes.tsv" -OutFile "data\hetionet-nodes.tsv"
python src\clean_graph.py
python src\split_data.py
python src\baseline.py
python src\train_pykeen.py
python src\rank_candidates.py
python src\evidence_paths.py
python src\pubmed_check.py
python src\export_app_data.py
streamlit run src\app.py
```

`train_pykeen.py` trains TransE by default. For the main result, set `MODEL = "RotatE"` and `EPOCHS = 100` near the top of the file. That took about 26 minutes on a laptop CPU.

## Credits

Data: Hetionet (Himmelstein et al., eLife, 2017). Model: RotatE (Sun et al., ICLR, 2019) via PyKEEN. Literature counts: PubMed.