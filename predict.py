"""Score new URLs or HDFS log sequences with the trained detectors.

    python predict.py --input redteam_urls.csv --output outputs/redteam_scored.csv

The input CSV needs a column `url` (character CNN) or `events` (LSTM/GRU, e.g. "E5 E22 E5 E11").
The output has the same rows plus `score` (0 to 1) and `alert` (0 or 1).
URLs are treated as strings only: nothing is opened, resolved or downloaded.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

MODELS = Path(__file__).resolve().parent / "models"


# --- The same two classes as in the notebooks -------------------------------
class CharCNN(nn.Module):
    def __init__(self, vocab_size, emb=32, filters=128, kernel=5, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb, padding_idx=0)
        self.conv = nn.Conv1d(emb, filters, kernel_size=kernel)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(filters, 1)

    def forward(self, x):                          # x: (batch, L)
        e = self.embedding(x).transpose(1, 2)      # (batch, emb, L)
        h = torch.relu(self.conv(e))               # (batch, filters, L - kernel + 1)
        h = h.max(dim=2).values                    # global max pooling: (batch, filters)
        return self.fc(self.dropout(h)).squeeze(1) # (batch,) logits


class LogRNN(nn.Module):
    def __init__(self, vocab_size, emb=16, hidden=64, cell="LSTM"):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb, padding_idx=0)
        rnn_class = nn.LSTM if cell == "LSTM" else nn.GRU
        self.rnn = rnn_class(emb, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x, lengths):                 # x: (batch, L)
        packed = pack_padded_sequence(self.embedding(x), lengths.cpu(),
                                      batch_first=True, enforce_sorted=False)
        _, state = self.rnn(packed)
        h = state[0] if isinstance(state, tuple) else state  # LSTM returns (h, c)
        return self.fc(h[-1]).squeeze(1)           # (batch,) logits


# --- Text to integers: 0 = padding, 1 = unknown -----------------------------
def encode(sequences, vocab, L):
    X = np.zeros((len(sequences), L), dtype=np.int64)
    for i, seq in enumerate(sequences):
        ids = [vocab.get(token, 1) for token in seq[:L]]
        X[i, :len(ids)] = ids
    return X


def parse_events(text):
    return re.findall(r"E\d+", str(text))


# --- Loading and scoring ----------------------------------------------------
def load_detector(kind):
    """kind: 'cnn' or 'rnn'. Returns (model, config, threshold)."""
    ckpt = torch.load(MODELS / f"{kind}.pt", map_location="cpu")
    cfg = ckpt["config"]
    if kind == "cnn":
        model = CharCNN(len(cfg["vocab"]) + 2, cfg["emb"], cfg["filters"], cfg["kernel"], cfg["dropout"])
    else:
        model = LogRNN(len(cfg["vocab"]) + 2, cfg["emb"], cfg["hidden"], cfg["cell"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()                                   # switches dropout off
    threshold = json.loads((MODELS / "thresholds.json").read_text())[kind]
    return model, cfg, threshold


def _score(model, arrays, batch=1024):
    out = []
    with torch.no_grad():
        for i in range(0, len(arrays[0]), batch):
            logits = model(*[torch.from_numpy(a[i:i + batch]) for a in arrays])
            out.append(torch.sigmoid(logits.double()).numpy())
    return np.concatenate(out) if out else np.array([])


def score_urls(urls, detector=None):
    model, cfg, thr = detector or load_detector("cnn")
    X = encode([str(u).strip() for u in urls], cfg["vocab"], cfg["L"])
    s = _score(model, [X])
    return s, (s >= thr).astype(int)


def score_events(event_strings, detector=None):
    model, cfg, thr = detector or load_detector("rnn")
    seqs = [parse_events(e) for e in event_strings]
    empty = [i for i, s in enumerate(seqs) if not s]
    if empty:
        raise ValueError(f"No event IDs such as E5 found in row(s) {empty[:5]}")
    X = encode(seqs, cfg["vocab"], cfg["L"])
    lengths = np.array([min(len(s), cfg["L"]) for s in seqs], dtype=np.int64)
    s = _score(model, [X, lengths])
    return s, (s >= thr).astype(int)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    if "url" in df.columns:
        df["score"], df["alert"] = score_urls(df["url"])
    elif "events" in df.columns:
        df["score"], df["alert"] = score_events(df["events"])
    else:
        raise SystemExit(f"Need a column 'url' or 'events'; found {list(df.columns)}")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"Scored {len(df)} rows, {int(df['alert'].sum())} alerts -> {args.output}")


if __name__ == "__main__":
    main()
