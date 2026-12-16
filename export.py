"""Export Maia-3 5M's weights for mammal-chess-engine.

Run with a Python that has Maia-3 installed (https://github.com/CSSLab/maia3):
    python export.py maia3-5m.safetensors

It loads Maia-3 5M (UofTCSSLab/Maia3-5M, downloaded from Hugging Face on the
first run and cached after), float32 on the CPU, and writes every tensor the
move head uses, as float32, in the safetensors layout: an 8-byte
little-endian header length, a JSON header naming each tensor's dtype, shape
and byte range, then the raw little-endian floats. mammal-chess-engine
embeds that file and reads it at start.
"""
import json
import struct
import sys

import torch
from maia3 import uci

cfg = uci.parse_args(["--model", "maia3-5m", "--device", "cpu", "--no-use-amp"])
engine = uci.Maia3UCIEngine(cfg)
engine.ensure_model_loaded()
state = engine.model.state_dict()

# Only what the move head needs: each layer's gab_weight is the one shared
# gab_shared_weight (equal, checked below), and the value and ponder heads
# are never read by mammal-chess-engine.
for i in range(cfg.num_blocks):
    assert torch.equal(state[f"transformer.layers.{i}.self_attn.gab_weight"], state["gab_shared_weight"])
state = {k: v for k, v in state.items()
         if not k.endswith("self_attn.gab_weight") and not k.startswith(("fc_value", "fc_ponder"))}

header, blobs, at = {}, [], 0
for name, t in state.items():
    data = t.detach().to(torch.float32).contiguous().numpy().tobytes()
    header[name] = {"dtype": "F32", "shape": list(t.shape), "data_offsets": [at, at + len(data)]}
    blobs.append(data)
    at += len(data)
head = json.dumps(header, separators=(",", ":")).encode()
head += b" " * (-len(head) % 8)
with open(sys.argv[1], "wb") as f:
    f.write(struct.pack("<Q", len(head)))
    f.write(head)
    for b in blobs:
        f.write(b)
print(f"{len(header)} tensors, {at} bytes of weights", file=sys.stderr)
