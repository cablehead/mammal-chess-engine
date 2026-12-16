"""Writes positions.json, the positions check.py compares the engine on:
random legal games from a fixed seed, each cut at a random length, plus the
start. Run with a Python that has python-chess:

    python positions.py > positions.json
"""
import json
import random

import chess

rng = random.Random(1)
out = [[]]
while len(out) < 65:
    board, moves = chess.Board(), []
    for _ in range(rng.randrange(1, 120)):
        legal = list(board.legal_moves)
        if not legal:
            break
        m = rng.choice(legal)
        board.push(m)
        moves.append(m.uci())
    if not board.is_game_over():
        out.append(moves)
json.dump(out, __import__("sys").stdout)
