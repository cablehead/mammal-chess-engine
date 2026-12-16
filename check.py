"""Compares mammal-chess-engine's odds with Maia-3's in torch:

    python reference.py positions.json > reference.json
    ./target/release/mammal-chess-engine --probs positions.json > rust.json
    python check.py reference.json rust.json

It prints how far apart the two are on every legal move at every setting,
and how often they agree on the likeliest move. It exits 1 when any odds
differ by more than 0.0001 or a likeliest move differs.
"""
import json
import sys

ref, rust = (json.load(open(p)) for p in sys.argv[1:3])
assert len(ref) == len(rust), "the two cover different positions"
worst, odds, tops, same = 0.0, 0, 0, 0
for a, b in zip(ref, rust):
    assert a["moves"] == b["moves"] and a["elos"] == b["elos"], a["moves"]
    assert set(a["legal"]) == set(b["legal"]), f"legal moves differ after {a['moves']}"
    for k in range(len(a["elos"])):
        for m in a["legal"]:
            worst = max(worst, abs(a["legal"][m][k] - b["legal"][m][k]))
            odds += 1
        top = lambda r: max(r["legal"], key=lambda m: r["legal"][m][k])
        tops += 1
        same += top(a) == top(b)
print(f"{len(ref)} positions, {odds} odds: the largest difference is {worst:.2g}; "
      f"the likeliest move agrees in {same} of {tops}")
sys.exit(0 if worst <= 1e-4 and same == tops else 1)
