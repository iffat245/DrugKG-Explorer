import pandas as pd

triples = pd.read_csv("data/triples.tsv", sep="\t")
ctd = triples[triples["relation"] == "CtD"]

test = ctd.sample(frac=0.2, random_state=42)
train = triples.drop(test.index)

train.to_csv("data/train_triples.tsv", sep="\t", index=False)
test.to_csv("data/test_ctd.tsv", sep="\t", index=False)

RA = "Disease::DOID:7148"
print("Total treat links:", len(ctd))
print("Test links hidden:", len(test))
print("Train triples:", len(train))
print("RA treat links hidden in test:", (test["tail"] == RA).sum())

