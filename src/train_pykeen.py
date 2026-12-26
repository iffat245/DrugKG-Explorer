import numpy as np
import pandas as pd
import torch
from pykeen.pipeline import pipeline
from pykeen.triples import TriplesFactory
from sklearn.metrics import roc_auc_score

MODEL = "RotatE"   # try "RotatE" later
EPOCHS = 100         # 5 = quick test, then change to 100
DIM = 128


def main():
    train = pd.read_csv("data/train_triples.tsv", sep="\t")
    test = pd.read_csv("data/test_ctd.tsv", sep="\t")
    nodes = pd.read_csv("data/node_names.tsv", sep="\t")
    names = dict(zip(nodes["id"], nodes["name"]))

    cols = ["head", "relation", "tail"]
    tf = TriplesFactory.from_labeled_triples(train[cols].astype(str).values)
    tf_test = TriplesFactory.from_labeled_triples(
        test[cols].astype(str).values,
        entity_to_id=tf.entity_to_id,
        relation_to_id=tf.relation_to_id,
    )

    result = pipeline(
        training=tf,
        testing=tf_test,
        model=MODEL,
        model_kwargs=dict(embedding_dim=DIM),
        training_loop="slcwa",
        training_kwargs=dict(num_epochs=EPOCHS, batch_size=2048, use_tqdm=True),
        negative_sampler_kwargs=dict(num_negs_per_pos=8),
        random_seed=42,
    )
    result.save_to_directory(f"results/{MODEL}_{EPOCHS}ep")

    compounds = nodes[nodes["kind"] == "Compound"]["id"].tolist()
    diseases = nodes[nodes["kind"] == "Disease"]["id"].tolist()
    ci = {c: i for i, c in enumerate(compounds)}
    di = {d: i for i, d in enumerate(diseases)}

    model = result.model
    model.eval()
    rel = tf.relation_to_id["CtD"]

    S = np.full((len(compounds), len(diseases)), np.nan)
    valid = [(i, tf.entity_to_id[c]) for i, c in enumerate(compounds) if c in tf.entity_to_id]
    rows = np.array([v[0] for v in valid])
    eids = np.array([v[1] for v in valid])

    with torch.no_grad():
        for j, d in enumerate(diseases):
            if d not in tf.entity_to_id:
                continue
            rt = torch.tensor([[rel, tf.entity_to_id[d]]], device=model.device)
            sc = model.score_h(rt)[0].cpu().numpy()
            S[rows, j] = sc[eids]

    score = np.nan_to_num(S, nan=np.nanmin(S) - 1)
    np.save(f"results/{MODEL}_{EPOCHS}ep_scores.npy", score)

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
    print(f"\n{MODEL} ({EPOCHS} epochs) AUROC:", round(roc_auc_score(y_true, y_score), 3))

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
    print("\nBaseline: AUROC 0.766 | Hits@10 0.066 | Hits@50 0.199 | Mean rank 417.1")


if __name__ == "__main__":
    main()
