"""Check the neural decoder against the annotated steps of Algorithm 1."""
from collections import defaultdict
import unittest

import torch

from graph_search_transformer import (
    FixedDenseLMHead, GraphSearchTransformer, SearchBounds, Token, WeightedDiGraph,
)


def reference_trace(graph, bounds, source, goal, mode, heuristic):
    """Literal trace specification, used only in these tests."""
    tokens = []
    cost = {source: 0}
    parent = {}
    closed = set()
    outgoing = defaultdict(dict)
    for u, v, weight in graph.edges:
        outgoing[u][v] = weight

    def emit(kind, *args):
        tokens.append(Token(kind, args))

    def add(x, y):
        carry = 0
        for j, (a, b) in enumerate(zip(bounds.digits(x), bounds.digits(y))):
            emit("CALC", j, carry)
            carry, digit = divmod(a + b + carry, bounds.base)
            emit("RESULT", j, digit, carry)
        return x + y

    def less_than(x, y):
        state = 0
        emit("COMPARE", 0, state)
        for j, (a, b) in enumerate(zip(bounds.digits(x), bounds.digits(y)), 1):
            state = 1 if a < b else 2 if a > b else state
            emit("COMPARE", j, state)
        return x < y

    while True:
        best = priority = None
        for k in range(bounds.n):
            emit("S-NEXT", k)
            if k not in cost or k in closed:
                continue
            x = 0 if mode == "greedy" else cost[k]
            y = heuristic[k] if mode in {"greedy", "astar"} else 0
            candidate = add(x, y)
            if best is None or less_than(candidate, priority):
                best, priority = k, candidate
                emit("BESTNODE", k)
                for j, digit in enumerate(bounds.digits(candidate)):
                    emit("SET", j)
                    emit("BESTDIGIT", j, digit)
        if best is None:
            emit("NO_PATH")
            return tokens
        u = best
        emit("SELECT", u)
        if u == goal:
            emit("STOP_SEARCH")
            emit("PATHREV", u)
            while u != source:
                u = parent[u]
                emit("PATHREV", u)
            emit("STOP_PATH")
            return tokens
        for v in range(bounds.n):
            emit("E-NEXT", u, v)
            if v not in outgoing[u] or v in closed:
                continue
            weight = 1 if mode == "bfs" else outgoing[u][v]
            candidate = add(cost[u], weight)
            if v not in cost or less_than(candidate, cost[v]):
                cost[v] = candidate
                parent[v] = u
                emit("PARENT", v, u)
                for j, digit in enumerate(bounds.digits(candidate)):
                    emit("SET", j)
                    emit("g-DIGIT", v, j, digit)
        closed.add(u)
        emit("CLOSE", u)


class TransformerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_paper_example(self):
        bounds = SearchBounds(3, 3, 0)
        graph = WeightedDiGraph(3, ((2, 0, 3), (2, 1, 1), (1, 0, 1)))
        model = GraphSearchTransformer(bounds, ffn_mode="dense", dense_readout=True)
        prompt = model.encode_prompt(graph, 2, 0, "dijkstra")
        actual = model.generate(prompt, audit=True)
        expected = reference_trace(graph, bounds, 2, 0, "dijkstra", [0] * 3)
        self.assertEqual(len(prompt), 10)
        self.assertEqual(len(expected), 64)
        self.assertEqual(actual, prompt + expected)
        self.assertEqual(model.extract_path(actual), [2, 1, 0])
        self.assertEqual(model.generate(prompt, use_cache=False), actual)
        sparse = GraphSearchTransformer(bounds, ffn_mode="sparse")
        self.assertEqual(sparse.generate(prompt), actual)

    def test_four_modes_share_weights(self):
        # The graph exercises a tie, a parent replacement, and decimal carry.
        bounds = SearchBounds(6, 20, 17)
        graph = WeightedDiGraph(5, (
            (0, 1, 8), (0, 2, 8), (0, 4, 20), (1, 3, 3), (1, 4, 5), (2, 4, 2), (3, 4, 1),
        ))
        heuristic = [6, 4, 12, 17, 0]
        model = GraphSearchTransformer(bounds, ffn_mode="sparse")
        for mode in ("bfs", "dijkstra", "greedy", "astar"):
            with self.subTest(mode=mode):
                prompt = model.encode_prompt(graph, 0, 4, mode, heuristic)
                expected = reference_trace(graph, bounds, 0, 4, mode, heuristic)
                self.assertEqual(model.generate(prompt, audit=True), prompt + expected)

    def test_no_path_and_source_is_goal(self):
        bounds = SearchBounds(4, 3)
        model = GraphSearchTransformer(bounds, ffn_mode="sparse")
        graph = WeightedDiGraph(3, ((0, 1, 2),))
        for goal in (0, 2):
            with self.subTest(goal=goal):
                prompt = model.encode_prompt(graph, 0, goal, "dijkstra")
                expected = reference_trace(graph, bounds, 0, goal, "dijkstra", [0] * 3)
                actual = model.generate(prompt, audit=True)
                self.assertEqual(actual, prompt + expected)
                self.assertEqual(model.extract_path(actual), [0] if goal == 0 else None)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_sparse_decoder(self):
        bounds = SearchBounds(3, 5)
        graph = WeightedDiGraph(3, ((0, 1, 4), (0, 2, 5), (1, 2, 3)))
        model = GraphSearchTransformer(bounds, ffn_mode="sparse").to("cuda").eval()
        prompt = model.encode_prompt(graph, 0, 2, "dijkstra")
        expected = reference_trace(graph, bounds, 0, 2, "dijkstra", [0] * 3)
        self.assertEqual(model.generate(prompt, audit=True), prompt + expected)

    def test_packed_full_logits_match_unpacked_dense_logits(self):
        bounds = SearchBounds(4, 11)
        graph = WeightedDiGraph(4, ((0, 1, 9), (0, 3, 11), (1, 2, 2), (2, 3, 3)))
        model = GraphSearchTransformer(bounds, ffn_mode="sparse")
        prompt = model.encode_prompt(graph, 0, 3, "dijkstra")
        trace = reference_trace(graph, bounds, 0, 3, "dijkstra", [0] * 4)
        ids = torch.tensor(model.vocab.ids(prompt + trace[:-1]))
        unchecked = FixedDenseLMHead(model.fields, model.vocab)
        dense = GraphSearchTransformer(bounds, ffn_mode="dense", dense_readout=True)

        caches = [layer.new_cache(1) for layer in model.packed_layers]
        # Multiple prefill chunks exercise causal masking and cache growth.
        chunks = []
        for start in range(0, len(ids), 17):
            x = model.embedding(ids[start:start + 17], position_offset=start)
            for layer, cache in zip(model.packed_layers, caches):
                x = layer(x, cache)
            chunks.append(x)
        x_packed = torch.cat(chunks).unsqueeze(0)
        x_unpacked = dense.attention(dense.embedding(ids.unsqueeze(0)))
        torch.testing.assert_close(x_packed, x_unpacked, rtol=1e-8, atol=1e-9)
        actual = model.lm_head(model.logic_ffn(x_packed))
        expected = dense(ids)
        torch.testing.assert_close(actual, expected, rtol=1e-8, atol=1e-9)
        x_random = torch.randn(2, 3, model.fields.D, dtype=torch.float64,
                               generator=torch.Generator().manual_seed(7))
        torch.testing.assert_close(model.lm_head(x_random), unchecked(x_random))


if __name__ == "__main__":
    unittest.main()
