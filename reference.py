"""Reference odds from Maia-3 in torch, to check mammal-chess-engine against.
Run with a Python that has Maia-3 installed:

    python reference.py positions.json > reference.json

positions.json is a list of move lists (uci, from the start). For each, at
the settings the mammals use and at THINK_ELO, it writes the probability
torch gives every legal move: Maia-3 with --use-uci-history, float32 on the
CPU, legal moves only. `mammal-chess-engine --probs positions.json` writes
the same from the engine, and check.py compares the two.
"""
import json
import sys

import torch
from maia3 import uci
from maia3.dataset import get_legal_moves_mask

cfg = uci.parse_args(["--model", "maia3-5m", "--use-uci-history", "--device", "cpu",
                      "--no-use-amp"])
maia = uci.Maia3UCIEngine(cfg)
maia.ensure_model_loaded()
ELOS = [0, 100, 200, 280, 370, 455, 540, 645, 800, 1150]

out = []
for moves in json.load(open(sys.argv[1])):
    maia.cmd_position("position startpos moves " + " ".join(moves))
    tokens = maia._tokens_from_history(maia.history).unsqueeze(0).repeat(len(ELOS), 1, 1)
    elos = torch.tensor(ELOS)
    with torch.no_grad():
        logits, _v, _p = maia.model(tokens, elos, elos)
    mask = get_legal_moves_mask(maia.board, maia.all_moves_dict)
    logits = logits.float().masked_fill(~mask, float("-inf"))
    probs = torch.softmax(logits, 1)
    legal = [i for i in range(len(mask)) if mask[i]]
    row = {"moves": moves, "elos": ELOS, "legal": {}}
    for i in legal:
        mv = maia._move_from_index(i).uci()
        row["legal"][mv] = [float(probs[k, i]) for k in range(len(ELOS))]
    out.append(row)
json.dump(out, sys.stdout)
