"""Convert CONDA csv files into the input formats of rnn-nlu and JointBERT.

CONDA_test.csv has no labels (CodaLab), so:
  train = 90% of CONDA_train.csv, dev = other 10%, test = CONDA_valid.csv

Usage: python prepare_conda.py <CONDA/data dir> <out dir>
"""
import csv
import os
import random
import re
import sys

EMPTY = "_EMPTY_"  # ponytail: 1,102 rows have no tokens (e.g. "???"); keep them as one O token so counts match the paper


def load(path):
    rows = []
    for r in csv.DictReader(open(path, encoding="utf-8")):
        pairs = re.findall(r"(.*?) \((\w+)\), ", r["slotTokens"])
        toks = [t.replace(" ", "_") for t, _ in pairs] or [EMPTY]
        tags = [l for _, l in pairs] or ["O"]
        assert tags == (r["slotClasses"].split() or ["O"]), r
        rows.append((toks, tags, r["intentClass"]))
    return rows


def write(rows, d, prefix):
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, prefix + "seq.in"), "w", encoding="utf-8") as fi, \
         open(os.path.join(d, prefix + "seq.out"), "w", encoding="utf-8") as fo, \
         open(os.path.join(d, prefix + "label"), "w", encoding="utf-8") as fl:
        for toks, tags, intent in rows:
            fi.write(" ".join(toks) + "\n")
            fo.write(" ".join(tags) + "\n")
            fl.write(intent + "\n")


def main(src, out):
    train = load(os.path.join(src, "CONDA_train.csv"))
    test = load(os.path.join(src, "CONDA_valid.csv"))
    random.Random(42).shuffle(train)
    n_dev = len(train) // 10
    splits = {"train": train[n_dev:], "dev": train[:n_dev], "test": test}

    # rnn-nlu: <dir>/train/train.seq.in, <dir>/valid/valid.seq.in, <dir>/test/test.seq.in
    for name, rows in splits.items():
        rn = "valid" if name == "dev" else name
        write(rows, os.path.join(out, "rnn-nlu", rn), rn + ".")

    # JointBERT: <data_dir>/conda/{train,dev,test}/{seq.in,seq.out,label} + label vocab files
    jb = os.path.join(out, "jointbert", "conda")
    for name, rows in splits.items():
        write(rows, os.path.join(jb, name), "")
    intents = sorted({i for _, _, i in train})
    slots = sorted({t for _, tags, _ in train for t in tags})
    open(os.path.join(jb, "intent_label.txt"), "w").write("\n".join(["UNK"] + intents) + "\n")
    open(os.path.join(jb, "slot_label.txt"), "w").write("\n".join(["PAD", "UNK"] + slots) + "\n")

    for name, rows in splits.items():
        print(name, len(rows), "max_len", max(len(t) for t, _, _ in rows))


if __name__ == "__main__":
    main(*sys.argv[1:3])
