# mammal-chess-engine

mammal-chess-engine is the HTTP service behind Chess with Mammals, a chess game where you play against animals of different strengths. It checks each move against the rules of chess, and picks each animal's moves with [Maia-3](https://github.com/CSSLab/maia3). Maia-3 is a neural network trained to play like people of a given rating. The service runs as one binary, with Maia-3's weights built in.

## Routes

Both routes take a JSON body by `POST`, on `127.0.0.1:<port>`. `/state` returns the position after a list of moves. `/reply` returns the animal's next move, and how long it waits before playing it.

```
POST /state {"moves": [uci, ...]}
  -> {"pieces": {square: symbol}, "turn": "w"|"b", "check": square|null,
      "took": [bool, ...], "taken": {"w": [symbol], "b": [symbol]}, "lead": int,
      "last": [from, to]|null, "legal": {from: [to, ...]}, "promote": [fromto, ...],
      "mate": "w"|"b"|null, "draw": words|null}

POST /reply {"moves": [uci, ...], "mammal": animal, "think": percent}
  -> {"move": uci, "wait_ms": int, "entropy": nats, "legal": int, "ms": int}
```

- `/state` lists the legal moves in the order python-chess lists them. It ends a game where python-chess's `outcome(claim_draw=True)` ends it.
- `/reply` draws the move at random from Maia-3's odds at the animal's `setting`. The animal's `temperature` flattens those odds above 1, and sharpens them below 1. At a temperature of 0, it plays Maia-3's likeliest move.
- `wait_ms` is longer when Maia-3's odds for a player rated 1150 are spread over many moves. `entropy` measures that spread. The formula from spread to seconds is fitted on Lichess rapid games between players rated 700 to 1400.
- The animal's `pace` multiplies the wait, and a random factor varies it. At `think` 100, the wait stays between 2.5 and 40 seconds. A lower `think` shortens it in proportion.
- A move list with an illegal move gets a 400 with the reason.

```
mammal-chess-engine [PORT]                   serve on 127.0.0.1:PORT (3181)
mammal-chess-engine --probs positions.json   print Maia-3's odds for every legal move in each position
```

The service reads `mammals.csv` from the folder it starts in. Each row gives an animal's `setting`, the rating passed to Maia-3, its `temperature` and its `pace`. Setting `ENGINE_SEED` to a number makes its moves and waits repeat, for tests.

## Code

- `src/rules.rs` holds the rules of chess, using the [shakmaty](https://crates.io/crates/shakmaty) crate.
- `src/maia.rs` runs Maia-3 5M, translated layer by layer from Maia-3's `models.py`. It computes in float32 with the matrixmultiply crate. Its input is the last 8 positions, built as Maia-3's `--use-uci-history` builds them.
- `src/main.rs` holds the HTTP service, the move pick and the wait.

## Build

The weights are built into the binary, but are not in this repository. `export.py` writes them to a file. It needs a Python with [Maia-3 installed](https://github.com/CSSLab/maia3#install), and downloads Maia-3 5M from [Hugging Face](https://huggingface.co/UofTCSSLab/Maia3-5M) on its first run.

```
python export.py maia3-5m.safetensors
cargo build --release                                     # this machine
cargo build --release --target x86_64-unknown-linux-musl  # Linux on x86_64, static
```

The Linux build needs only `rustup target add x86_64-unknown-linux-musl`. `.cargo/config.toml` links it with rust-lld, which works because the crate has no C code. The binary is about 22 MB, of which 20 MB is Maia-3's weights.

## Check

`check.py` compares the service's odds with the odds Maia-3 itself computes in torch. It uses the positions in `positions.json`, which `positions.py` writes from random games with a fixed seed.

```
python reference.py positions.json > reference.json
./target/release/mammal-chess-engine --probs positions.json > rust.json
python check.py reference.json rust.json
```

On those 65 positions, the 20620 odds differ by at most 0.0000028. The likeliest move is the same at every setting.

## Credit and licence

Maia-3 is by the University of Toronto's Computational Social Science Lab ([CSSLab/maia3](https://github.com/CSSLab/maia3), [paper](https://arxiv.org/abs/2605.19091)). `src/maia.rs` translates its `models.py` into Rust, following commit `1e13597`. Maia-3's code is under the GNU Affero General Public License v3.0, and so is this program: see `LICENSE`. The weights are Maia-3's. They come from Hugging Face, and are not part of this repository.
