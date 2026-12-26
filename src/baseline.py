import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics import roc_auc_score

train = pd.read_csv("data/train_triples.tsv", sep="\t")
test = pd.read_csv("data/test_ctd.tsv", sep="\t")
nodes = pd.read_csv("data/node_names.tsv", sep="\t")
names = dict(zip(nodes["id"], nodes["name"]))

compounds = nodes[nodes["kind"] == "Compound"]["id"].tolist()
diseases = nodes[nodes["kind"] == "Disease"]["id"].tolist()
genes = nodes[nodes["kind"] == "Gene"]["id"].tolist()
ci = {c: i for i, c in enumerate(compounds)}
di = {d: i for i, d in enumerate(diseases)}
gi = {g: i for i, g in enumerate(genes)}

def build(rels, index):
    sub = train[train["relation"].isin(rels)]
    sub = sub[sub["head"].isin(index) & sub["tail"].isin(gi)]
    rows = sub["head"].map(index).values
    cols = sub["tail"].map(gi).values
    m = csr_matrix((np.ones(len(sub)), (rows, cols)), shape=(len(index), len(gi)))
    m.data = np.ones_like(m.data)
    return m

C = build(["CbG", "CdG", "CuG"], ci)
D = build(["DaG", "DdG", "DuG"], di)

overlap = (C @ D.T).toarray()
csize = np.asarray(C.sum(axis=1)).ravel()
dsize = np.asarray(D.sum(axis=1)).ravel()
score = overlap / (csize[:, None] + dsize[None, :] - overlap + 1e-9)

train_pos = np.zeros(score.shape, dtype=bool)
for h, t in train[train["relation"] == "CtD"][["head", "tail"]].values:
    train_pos[ci[h], di[t]] = True

test_pairs = [(ci[h], di[t]) for h, t in test[["head", "tail"]].values]
test_pos = np.zeros(score.shape, dtype=bool)
for c, d in test_pairs:
    test_pos[c, d] = True

neg_mask = ~(train_pos | test_pos)
y_true = np.concatenate([np.ones(test_pos.sum()), np.zeros(neg_mask.sum())])
y_score = np.concatenate([score[test_pos], score[neg_mask]])
print("Baseline AUROC:", round(roc_auc_score(y_true, y_score), 3))

ranks = []
ra = di["Disease::DOID:7148"]
for c, d in test_pairs:
    col = score[:, d].copy()
    others = np.delete(col, [c] + list(np.where(train_pos[:, d])[0]))
    s = col[c]
    rank = 1 + (others > s).sum() + 0.5 * (others == s).sum()
    ranks.append(rank)
    if d == ra:
        print("RA test drug:", names[compounds[c]], "| rank:", rank, "of", len(others) + 1)

ranks = np.array(ranks)
print("Hits@10:", round((ranks <= 10).mean(), 3))
print("Hits@50:", round((ranks <= 50).mean(), 3))
print("Mean rank:", round(ranks.mean(), 1))
