# Decoder-Only Transformers Can Execute Graph Search, Step by Step

This repository implements the paper's fixed-weight decoder-only Transformer
in PyTorch. Give it a directed graph, a source, a goal, and a search mode. It
generates the algorithm's execution trace one token at a time and returns a
path or emits `NO_PATH`.

For fixed bounds on the number of nodes, edge weights, and heuristic values,
the same weights implement BFS, Dijkstra's algorithm, greedy best-first
search, and A*. The code constructs those weights from the bounds. Running
the examples needs Python 3.10+ and PyTorch. A CPU is enough.

## Run an example

From the repository directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_example.py paper
```

The paper example returns `2 -> 1 -> 0`, with total edge weight `2`, after
generating 64 tokens. Use `--trace` to see the prompt and every generated token.

| Example | What to look for |
| --- | --- |
| `paper` | Dijkstra replaces node 0's parent when it finds a cheaper route. |
| `heuristic` | A* and greedy best-first search choose different paths on the same input graph. |
| `carry` | Adding 8 and 7 produces a carry in the trace. |
| `unreachable` | The decoder emits `NO_PATH` for an isolated goal. |

```bash
python run_example.py --list
python run_example.py heuristic --mode astar
python run_example.py heuristic --mode greedy
python run_example.py carry --trace
python run_example.py unreachable
```

Use `--mode bfs`, `--mode dijkstra`, `--mode greedy`, or `--mode astar` to
override an example's default. BFS uses unit costs. The printed edge-weight
sum always uses the input weights.

## Inspect a decoding step

```bash
python inspect_step.py --start 3 --steps 1
```

This is the step immediately after `S-NEXT(2)` in the paper example. The
inspector shows each head's attention and copied values, the FFN rule that
fires, and the logits that lead to `CALC(0,0)`. Step indices start at zero.
Run `python inspect_step.py --help` for the custom graph options.

## Run your own graph

Node IDs range from `0` to `n - 1`. Each edge is a triple
`(source, target, weight)` with a positive integer weight. Heuristic values
are nonnegative integers. Choose bounds large enough to hold them.

```python
from graph_search_transformer import GraphSearchTransformer, SearchBounds, WeightedDiGraph

model = GraphSearchTransformer(SearchBounds(n=3, max_w=4, max_h=0))
graph = WeightedDiGraph(3, ((0, 1, 1), (1, 2, 2), (0, 2, 4)))
prompt = model.encode_prompt(graph, source=0, goal=2, mode="dijkstra")
tokens = model.generate(prompt)

print(model.extract_path(tokens))  # [0, 1, 2]
trace = tokens[len(prompt):]
```

`generate` returns the prompt followed by the execution trace. Reuse the
same model for other graphs and modes within the same bounds.

## How the implementation maps to the paper

- [`graph_search_transformer.py`](graph_search_transformer.py) builds the
  embeddings, the two causal attention layers with 3 and 9 heads, the ReLU
  FFN with one hidden unit per rule, and the linear vocabulary readout.
- [`inference.py`](inference.py) caches keys and values. The model still
  applies softmax over the visible prefix and chooses each token by the
  argmax of its vocabulary logits. The default dtype is `float64`.
- [`tests/test_transformer.py`](tests/test_transformer.py) compares the
  generated traces with a reference implementation of the algorithm and
  checks the cached computation against the unfused layers and dense readout.
  The reference algorithm runs only in the tests.

```bash
python -m unittest discover -s tests -v
```
