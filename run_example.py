"""Run small graph-search examples with the fixed-weight Transformer."""

import argparse
from dataclasses import dataclass

import torch

from graph_search_transformer import (
    GraphSearchTransformer,
    SearchBounds,
    WeightedDiGraph,
    path_weight,
)


@dataclass(frozen=True)
class Example:
    description: str
    graph: WeightedDiGraph
    source: int
    goal: int
    heuristic: tuple[int, ...]
    mode: str = "dijkstra"


EXAMPLES = {
    "paper": Example(
        "The paper's three-node graph, with a cheaper route through node 1.",
        WeightedDiGraph(3, ((2, 0, 3), (2, 1, 1), (1, 0, 1))),
        source=2,
        goal=0,
        heuristic=(0, 0, 0),
    ),
    "heuristic": Example(
        "A four-node graph where A* and greedy best-first search return different paths.",
        WeightedDiGraph(4, ((0, 1, 2), (0, 2, 8), (1, 3, 2), (2, 3, 1))),
        source=0,
        goal=3,
        heuristic=(4, 2, 1, 0),
        mode="astar",
    ),
    "carry": Example(
        "A relaxation adds 8 and 7, carrying from the ones to the tens digit.",
        WeightedDiGraph(3, ((0, 1, 8), (0, 2, 19), (1, 2, 7))),
        source=0,
        goal=2,
        heuristic=(0, 0, 0),
    ),
    "unreachable": Example(
        "The goal is isolated and the decoder emits NO_PATH.",
        WeightedDiGraph(3, ((0, 1, 1),)),
        source=0,
        goal=2,
        heuristic=(0, 0, 0),
    ),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("example", nargs="?", choices=EXAMPLES, default="paper")
    parser.add_argument("--list", action="store_true", help="list the examples and exit")
    parser.add_argument("--mode", choices=("bfs", "dijkstra", "greedy", "astar"),
                        help="override the example's search mode")
    parser.add_argument("--trace", action="store_true", help="print the prompt and full trace")
    args = parser.parse_args()

    if args.list:
        for name, example in EXAMPLES.items():
            print(f"{name:12} {example.description}")
        return

    example = EXAMPLES[args.example]
    mode = args.mode or example.mode
    graph = example.graph
    bounds = SearchBounds(
        n=graph.n,
        max_w=max((weight for _, _, weight in graph.edges), default=1),
        max_h=max(example.heuristic),
    )
    # A small thread pool keeps these tiny matrix operations responsive on CPU.
    torch.set_num_threads(2)
    model = GraphSearchTransformer(bounds)
    prompt = model.encode_prompt(graph, example.source, example.goal, mode, example.heuristic)
    tokens = model.generate(prompt)
    trace = tokens[len(prompt):]
    terminal = trace[-1].kind
    if terminal not in {"STOP_PATH", "NO_PATH"}:
        parser.exit(1, f"Decoding ended at {trace[-1]} without a terminal token.\n")

    print(f"{args.example} ({mode}) | {example.description}")
    print(f"Source: {example.source} | Goal: {example.goal} | Heuristic: {example.heuristic}")
    print("Edges: " + ", ".join(f"{u} -> {v} (weight {w})" for u, v, w in graph.edges))
    path = model.extract_path(trace)
    if path is None:
        print("Path: no path exists")
    else:
        print("Path: " + " -> ".join(map(str, path)))
        print(f"Input edge-weight sum: {path_weight(graph, path)} | Hops: {len(path) - 1}")
    print(f"Generated tokens: {len(trace)} | Final token: {terminal}")

    if args.trace:
        print("\nPrompt:", " ".join(map(str, prompt)))
        print("\nExecution trace:")
        for index, token in enumerate(trace, start=1):
            print(f"  {index:3}  {token}")


if __name__ == "__main__":
    main()
