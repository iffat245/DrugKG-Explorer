# DrugKG Explorer

**Explainable drug repurposing with knowledge graphs (KG)**

## What is this project?

Developing a brand-new medicine takes over ten years and costs billions. A faster idea is **drug repurposing**: finding new uses for medicines that already exist and are already known to be safe.

DrugKG Explorer is a computer program that suggests which existing drugs might help with a disease. This project focuses on **rheumatoid arthritis** (RA), an autoimmune disease that causes painful, swollen joints. The app can also show results for other diseases in the data.

For every suggested drug, the program shows **why** it was suggested, so a researcher can judge the idea instead of trusting a black box.

> **Important:** The results are computer-generated research ideas. They are **not medical advice**, and no drug should be used for a new purpose without clinical research.

## How does it work?

1. **A map of medical knowledge.** The program uses a free public database called [Hetionet](https://het.io). It works like a giant map linking about 1,500 drugs, 20,000 genes, 1,800 biological pathways and 137 diseases.
2. **Learning from known treatments.** The map already records 755 cases of "this drug treats this disease". A model called RotatE learns the patterns behind those cases.
3. **Testing it fairly.** Before training, 20% of the known treatments (151 cases) were hidden. The model was then tested on whether it could find them again.
4. **Making suggestions.** The model scores every drug for rheumatoid arthritis and ranks them. Drugs that are already known treatments are removed, leaving the new suggestions.
5. **Explaining each suggestion.** For each drug, the app shows the genes and biological pathways it shares with the disease, and how many scientific papers (from PubMed) already mention the drug together with the disease.

## Results

The model was compared with a simple method that just counts shared genes between a drug and a disease.

| Measure | Simple method | Our model (RotatE) |
|---|---|---|
| AUROC (higher is better, 0.5 is random guessing) | 0.766 | **0.878** |
| Hidden treatments found in the top 10 of 1,540 drugs | 6.6% | **20.5%** |
| Hidden treatments found in the top 50 of 1,540 drugs | 19.9% | **45.0%** |

Of the 3 rheumatoid arthritis treatments that were hidden, the model ranked Prednisone 1st, Hydrocortisone 19th and Auranofin 48th out of 1,540 drugs.

Another model (TransE) was also tried and scored AUROC 0.848.

Among the top 30 new suggestions, 7 already have 40 or more published papers about rheumatoid arthritis (for example Colchicine, Ruxolitinib and Mycophenolate mofetil). This suggests the model is picking up real signals. Suggestions with few or no papers are ideas for further study, not discoveries.

## Limits you should know about

- Only 3 rheumatoid arthritis treatments were in the hidden test set, so the disease-specific results are a small sample. The overall numbers across all 151 hidden treatments are more reliable.
- Hetionet is a 2017 snapshot, so newer knowledge is missing.
- Many cancer drugs rank high. They are linked to many genes in the database, which may favour them. Some of these suggestions may be an artefact, not a real signal.
- Some drugs in the list are very similar to each other (for example three retinoid drugs share the same gene list) and should be read as one idea.
- Paper counts from PubMed are rough. A paper can mention a drug without it working.

## Try it yourself

You need Python 3.11 and about 3 GB of free disk space. Commands below are for Windows PowerShell.

```powershell
git clone https://github.com/iffat245/DrugKG-Explorer.git
cd DrugKG-Explorer
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
mkdir data
Invoke-WebRequest -Uri "https://github.com/hetio/hetionet/raw/main/hetnet/tsv/hetionet-v1.0-edges.sif.gz" -OutFile "data\hetionet-edges.sif.gz"
Invoke-WebRequest -Uri "https://github.com/hetio/hetionet/raw/main/hetnet/tsv/hetionet-v1.0-nodes.tsv" -OutFile "data\hetionet-nodes.tsv"
```

Then run the steps in order:

```powershell
python src\clean_graph.py
python src\split_data.py
python src\baseline.py
python src\train_pykeen.py
python src\rank_candidates.py
python src\evidence_paths.py
python src\pubmed_check.py
streamlit run src\app.py
```

By default `train_pykeen.py` trains TransE. To reproduce the main result, open the file and set `MODEL = "RotatE"` and `EPOCHS = 100` near the top. Training RotatE takes about 26 minutes on a normal laptop with no graphics card.

## What each file does

| File | What it does |
|---|---|
| `src/clean_graph.py` | Selects the useful parts of the database and saves them |
| `src/split_data.py` | Hides 20% of the known treatments for testing |
| `src/baseline.py` | Scores drugs with the simple shared-gene method |
| `src/train_pykeen.py` | Trains the model and measures how well it does |
| `src/rank_candidates.py` | Ranks drugs for rheumatoid arthritis |
| `src/evidence_paths.py` | Finds the shared genes and pathways behind each suggestion |
| `src/pubmed_check.py` | Counts related scientific papers on PubMed |
| `src/app.py` | The interactive web app |

## Tools and credits

- Data: [Hetionet](https://het.io), Himmelstein et al., eLife, 2017
- Model library: [PyKEEN](https://github.com/pykeen/pykeen)
- Model: RotatE, Sun et al., ICLR, 2019
- Literature counts: [PubMed](https://pubmed.ncbi.nlm.nih.gov/) (NCBI)
- Built with Python, PyTorch, pandas, scikit-learn and Streamlit