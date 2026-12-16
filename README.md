# mammal-chess-brain

The brain of Chess with Mammals, a chess game where you play against animals of different strengths. It is a small HTTP service, one static binary, that knows the rules of chess and picks each mammal's move with [Maia-3](https://github.com/CSSLab/maia3), a network trained to play like people of a given rating. The game's pages ask it for the position after each move, and for the mammal's reply.

## Routes

Each is a `POST` with a JSON body, on `127.0.0.1:<port>`:

```
POST /state {"moves": [uci, ...]}
  -> {"pieces": {square: symbol}, "turn": "w"|"b", "check": square|null,
      "took": [bool, ...], "taken": {"w": [symbol], "b": [symbol]}, "lead": int,
      "last": [from, to]|null, "legal": {from: [to, ...]}, "promote": [fromto, ...],
      "mate": "w"|"b"|null, "draw": words|null}

POST /reply {"moves": [uci, ...], "mammal": animal, "think": percent}
  -> {"move": uci, "wait_ms": int, "entropy": nats, "legal": int, "ms": int}
```

- `/state` answers as python-chess does: `legal` in its order, and the game over as `outcome(claim_draw=True)` has it.
- `/reply` picks the mammal's move from Maia-3's odds at the mammal's setting and temperature, and how long it thinks first, in `wait_ms`, from how hard the position is, times `think` percent and the mammal's pace.
- A move list it can't play gets a 400 with the reason.

```
brain [PORT]                   serve on 127.0.0.1:PORT (3181)
brain --probs positions.json   print Maia-3's odds for every legal move in each position
```

It reads `mammals.csv` from the folder it starts in: each animal's `setting` (the rating Maia-3 plays at), `temperature` and `pace`. `BRAIN_SEED=<n>` makes its picks and waits repeat, for tests.

## Code

- `src/rules.rs`: the rules, with the [shakmaty](https://crates.io/crates/shakmaty) crate.
- `src/maia.rs`: Maia-3 5M's forward pass, layer for layer as Maia-3's `models.py`, in float32 with the matrixmultiply crate. Its input is the last 8 positions, as Maia-3's `--use-uci-history` builds them.
- `src/main.rs`: the HTTP service, each mammal's pick, and its think time.

## Build

The weights are built into the binary but not kept here. `export.py` writes them, with a Python that has [Maia-3 installed](https://github.com/CSSLab/maia3#install). It downloads Maia-3 5M from [Hugging Face](https://huggingface.co/UofTCSSLab/Maia3-5M) on its first run.

```
python export.py maia3-5m.safetensors
cargo build --release                                     # this machine
cargo build --release --target x86_64-unknown-linux-musl  # Linux on x86_64, static
```

The Linux build needs only `rustup target add x86_64-unknown-linux-musl`: `.cargo/config.toml` links it with rust-lld, since the crate has no C code. The binary is about 22 MB, 20 MB of it Maia-3's weights.

## Check

`check.py` compares the brain's odds with Maia-3's own, in torch, on the positions in `positions.json` (random games from a fixed seed, written by `positions.py`):

```
python reference.py positions.json > reference.json
./target/release/brain --probs positions.json > rust.json
python check.py reference.json rust.json
```

On those 65 positions the 20620 odds differ by at most 0.0000028, and the likeliest move is the same at every setting.

## Credit and licence

Maia-3 is by the University of Toronto's Computational Social Science Lab ([CSSLab/maia3](https://github.com/CSSLab/maia3), [paper](https://arxiv.org/abs/2605.19091)). `src/maia.rs` translates its `models.py` into Rust, following commit `1e13597`. Maia-3's code is under the GNU Affero General Public License v3.0, and so is this program: see `LICENSE`. The weights are Maia-3's, fetched from Hugging Face, and are not part of this repository.
