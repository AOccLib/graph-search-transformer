"""Fixed-weight, decoder-only Transformer for best-first graph search."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Literal
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from inference import FactorizedReadout, PackedAttention

# ============================================================
# Graphs and search regimes.
# ============================================================

@dataclass(frozen=True)
class SearchBounds:
    n: int
    max_w: int = 1
    max_h: int = 0
    base: int = 10

    def __post_init__(self):
        if self.n < 1 or self.max_w < 1 or self.max_h < 0:
            raise ValueError("bounds require n >= 1, max_w >= 1 and max_h >= 0")
        if self.base < 2:
            raise ValueError("base must be at least 2")

    @property
    def Dmax(self) -> int:
        return self.n * self.max_w

    @property
    def Pmax(self) -> int:
        return self.Dmax + self.max_h

    @property
    def digit_count(self) -> int:
        # Enough digits for all finite costs and all priorities.
        R = max(1, self.Pmax)
        B = 1
        p = self.base
        while p <= R:
            B += 1
            p *= self.base
        return B

    def digits(self, x: int) -> List[int]:
        if x < 0 or x > self.Pmax:
            raise ValueError(f"value {x} outside digit range 0..{self.Pmax}")
        digs = []
        y = int(x)
        for _ in range(self.digit_count):
            digs.append(y % self.base)
            y //= self.base
        if y != 0:
            raise ValueError("digit_count too small")
        return digs


@dataclass(frozen=True)
class WeightedDiGraph:
    n: int
    edges: Tuple[Tuple[int, int, int], ...]


def path_weight(G: WeightedDiGraph, path: Optional[Sequence[int]]) -> Optional[int]:
    if path is None:
        return None
    wmap: Dict[Tuple[int, int], int] = {}
    for u, v, w in G.edges:
        wmap[(u, v)] = min(w, wmap.get((u, v), w))
    total = 0
    for u, v in zip(path, path[1:]):
        if (u, v) not in wmap:
            return None
        total += wmap[(u, v)]
    return total

# ============================================================
# Token vocabulary.  All numeric values are represented by digits.
# ============================================================

TokenKind = Literal[
    "BFS", "DIJKSTRA", "GREEDY", "ASTAR",
    "SOURCE", "GOAL", "w-DIGIT", "h-DIGIT", "g-DIGIT", "PARENT",
    "BESTNODE", "BESTDIGIT",
    "S-NEXT", "E-NEXT", "SELECT", "CLOSE",
    "CALC", "RESULT", "COMPARE", "SET",
    "STOP_SEARCH", "PATHREV", "STOP_PATH", "NO_PATH",
]

@dataclass(frozen=True, order=True)
class Token:
    kind: TokenKind
    args: Tuple[int, ...] = ()

    def __str__(self) -> str:
        if not self.args:
            return self.kind
        args = self.args
        if self.kind == "COMPARE":
            args = (args[0], ("eq", "lt", "gt")[args[1]])
        return f"{self.kind}({','.join(map(str, args))})"


class SearchVocab:
    def __init__(self, bounds: SearchBounds):
        self.bounds = bounds
        n, B, q = bounds.n, bounds.digit_count, bounds.base
        toks: List[Token] = [Token("BFS"), Token("DIJKSTRA"), Token("GREEDY"), Token("ASTAR")]
        for i in range(n):
            toks += [Token("SOURCE", (i,)), Token("GOAL", (i,)),
                     Token("S-NEXT", (i,)), Token("BESTNODE", (i,)), Token("SELECT", (i,)),
                     Token("CLOSE", (i,)), Token("PATHREV", (i,))]
        # Persistent pair-indexed records.  Only records that must later be
        # retrieved by key carry the full (u,v) key.  Temporary arithmetic
        # tokens below are context-free and reuse the latest E-NEXT(u,v).
        for u in range(n):
            for v in range(n):
                toks += [Token("E-NEXT", (u, v)), Token("PARENT", (v, u))]
                for j in range(B):
                    for a in range(q):
                        toks.append(Token("w-DIGIT", (u, v, j, a)))

        # Context-free arithmetic micro-tokens, SHARED by the selection scan
        # and the relaxation scan: the latest {S-NEXT, E-NEXT} iterator, copied
        # by the context head, determines operands and write targets.
        for j in range(B):
            toks += [Token("CALC", (j, carry)) for carry in range(2)]
            toks += [Token("COMPARE", (j, st)) for st in range(3)]
            toks.append(Token("SET", (j,)))
            for a in range(q):
                toks += [Token("RESULT", (j, a, 0)), Token("RESULT", (j, a, 1))]
        # Comparison verdict token: digit index one past the end.
        toks += [Token("COMPARE", (B, st)) for st in range(3)]
        for v in range(n):
            for j in range(B):
                for a in range(q):
                    toks += [Token("h-DIGIT", (v, j, a)), Token("g-DIGIT", (v, j, a))]
        for j in range(B):
            for a in range(q):
                toks.append(Token("BESTDIGIT", (j, a)))
        toks += [Token("STOP_SEARCH"), Token("STOP_PATH"), Token("NO_PATH")]
        self.tokens = toks
        self.token_to_id = {t: i for i, t in enumerate(toks)}
        self.id_to_token = list(toks)

    def __len__(self) -> int:
        return len(self.tokens)

    def id(self, tok: Token) -> int:
        return self.token_to_id[tok]

    def token(self, idx: int) -> Token:
        return self.id_to_token[int(idx)]

    def ids(self, toks: Sequence[Token]) -> List[int]:
        return [self.id(t) for t in toks]

# ============================================================
# Field layout
# ============================================================

class FieldIndex:
    def __init__(self, bounds: SearchBounds, vocab_size: int):
        self.bounds = bounds
        self.vocab_size = vocab_size
        n, B, q = bounds.n, bounds.digit_count, bounds.base
        self.types = [
            "BFS", "DIJKSTRA", "GREEDY", "ASTAR",
            "SOURCE", "GOAL", "w-DIGIT", "h-DIGIT", "g-DIGIT", "PARENT",
            "BESTNODE", "BESTDIGIT",
            "S-NEXT", "E-NEXT", "SELECT", "CLOSE",
            "CALC", "RESULT", "COMPARE", "SET",
            "STOP_SEARCH", "PATHREV", "STOP_PATH", "NO_PATH",
        ]
        self.mode_types = ["BFS", "DIJKSTRA", "GREEDY", "ASTAR"]
        self.type_to_i = {t: i for i, t in enumerate(self.types)}
        off = 0
        def take(k: int) -> slice:
            nonlocal off
            s = slice(off, off + k)
            off += k
            return s
        # Raw token fields.
        self.sl_type = take(len(self.types))
        self.sl_node1 = take(n)
        self.sl_node2 = take(n)
        self.sl_digit = take(B + 1)  # digit indices 0..B-1, plus B for comparison verdict tokens
        self.sl_digit_val = take(q)
        self.sl_carry = take(2)
        self.sl_cmp = take(3)        # 0 eq, 1 less, 2 greater
        self.sl_parent_raw = take(n)
        self.i_one = take(1).start
        self.i_pos = take(1).start

        # No role-vector coordinates are stored.  Heads use token-type coordinates
        # plus the ordinary argument fields below.

        # Latest/global fields copied by the first attention layer.
        self.i_mode: Dict[str, int] = {m: take(1).start for m in self.mode_types}
        self.sl_latest_best_node = take(n)
        self.i_latest_best_valid = take(1).start
        self.sl_latest_scanrelax_u = take(n)
        self.sl_latest_scanrelax_v = take(n)
        # Phase flag: the S-NEXT type bit of the latest iterator (1 during
        # a selection scan, 0 during an expansion).
        self.i_phase_scan = take(1).start

        # Node and pair records copied by keyed attention.  Only fields that some
        # rule actually reads are allocated.  The focus-node record carries all
        # fields; the active source record needs only g(u); the active target
        # record needs v's discovered/closed status and g(v).
        # The focus-node record keeps only what OWN-keyed reads need: the
        # goal flag (SELECT) and the source flag / parent (PATHREV).
        # Eligibility flags and operand digits are fetched through the
        # context-keyed active heads in BOTH phases.
        self.node1 = self._alloc_node_record(take, n, q, ("source", "goal", "parent"))
        self.active_node1 = self._alloc_node_record(take, n, q, ("cost_digit",))
        self.active_node2 = self._alloc_node_record(take, n, q, ("finite_src", "finite_par", "closed", "cost_digit"))
        self.i_active_edge_exists = take(1).start
        self.sl_active_weight_digit = take(q)
        self.sl_active_heur_digit = take(q)
        # One RESULT register replaces the separate candidate-priority and
        # sum registers: RESULT tokens are context-free, and the latest
        # RESULT at digit j is always the current computation's digit j.
        self.sl_best_digit = take(q)
        self.sl_result_digit = take(q)

        # Structured next-token fields.  The FFN writes these fields and the
        # dense LM head scores a token by matching its kind and arguments.
        self.sl_next_type = take(len(self.types))
        self.sl_next_node1 = take(n)
        self.sl_next_node2 = take(n)
        self.sl_next_digit = take(B + 1)
        self.sl_next_digit_val = take(q)
        self.sl_next_carry = take(2)
        self.sl_next_cmp = take(3)
        self.D = off

    def _alloc_node_record(self, take, n: int, q: int, fields: Optional[Sequence[str]] = None) -> Dict[str, object]:
        # Allocate only the requested subfields.  The focus-node record uses all
        # of them; the active source/target records use a strict subset, so the
        # rest are never allocated and do not occupy embedding coordinates.
        if fields is None:
            fields = ("finite", "source", "goal", "closed", "parent", "cost_digit", "heur_digit")
        d: Dict[str, object] = {}
        for fld in fields:
            if fld == "parent":
                d["parent"] = take(n)
            elif fld in ("cost_digit", "heur_digit"):
                d[fld] = take(q)
            else:
                d[fld] = take(1).start
        return d

    def type_coord(self, name: str) -> int:
        return self.sl_type.start + self.type_to_i[name]



class FixedFieldEmbedding(nn.Module):
    """Fixed one-hot embedding matrix represented by its nonzero coordinates."""

    def __init__(self, vocab: SearchVocab, fields: FieldIndex, dtype: torch.dtype):
        super().__init__()
        f = fields

        def coordinates(token: Token) -> list[int]:
            c = [f.i_one, f.type_coord(token.kind)]
            kind, args = token.kind, token.args
            if kind in ("SOURCE", "GOAL", "S-NEXT", "BESTNODE", "SELECT", "CLOSE", "PATHREV"):
                c += [f.sl_node1.start + args[0], f.sl_node2.start + args[0]]
            if kind == "SOURCE":
                c.append(f.sl_parent_raw.start + args[0])
            if kind == "PARENT":
                v, u = args
                c += [f.sl_node1.start + u, f.sl_node2.start + v, f.sl_parent_raw.start + u]
            if kind in ("w-DIGIT", "E-NEXT"):
                c += [f.sl_node1.start + args[0], f.sl_node2.start + args[1]]
            if kind == "E-NEXT":
                c.append(f.sl_digit.start)
            elif kind == "w-DIGIT":
                c += [f.sl_digit.start + args[2], f.sl_digit_val.start + args[3], f.sl_carry.start]
            elif kind in ("h-DIGIT", "g-DIGIT", "BESTDIGIT"):
                c += [f.sl_digit.start + args[-2], f.sl_digit_val.start + args[-1]]
                if kind != "BESTDIGIT":
                    c += [f.sl_node1.start + args[0], f.sl_node2.start + args[0]]
            elif kind == "RESULT":
                c += [f.sl_digit.start + args[0], f.sl_digit_val.start + args[1], f.sl_carry.start + args[2]]
            elif kind == "CALC":
                c += [f.sl_digit.start + args[0], f.sl_carry.start + args[1]]
            elif kind == "COMPARE":
                c += [f.sl_digit.start + args[0], f.sl_cmp.start + args[1]]
            elif kind == "SET":
                c.append(f.sl_digit.start + args[0])
            return c

        rows = [coordinates(token) for token in vocab.tokens]
        width = max(map(len, rows))
        self.register_buffer("coordinates", torch.tensor([
            row + [f.D] * (width - len(row)) for row in rows
        ], dtype=torch.long))
        self.register_buffer("anchor", torch.empty(0, dtype=dtype))
        self.width = f.D
        self.position = f.i_pos

    def forward(self, token_ids: torch.Tensor, position_offset: int = 0) -> torch.Tensor:
        x = self.anchor.new_zeros((*token_ids.shape, self.width + 1))
        x.scatter_(-1, self.coordinates[token_ids], 1)
        count = token_ids.shape[-1]
        x[..., self.position] = torch.arange(
            position_offset + 1, position_offset + count + 1, device=x.device, dtype=x.dtype
        )
        return x[..., :self.width].contiguous()


@dataclass
class HeadSpec:
    Wq: torch.Tensor
    Wk: torch.Tensor
    Wv: torch.Tensor
    Wo: torch.Tensor
    name: str = ""


class FixedGeneralMultiHeadCausalSelfAttention(nn.Module):
    """Ordinary causal multi-head self-attention with fixed matrices.

    Heads may have different key/value dimensions. This is equivalent to a padded
    standard multi-head attention layer with some fixed zero weights.
    """
    def __init__(self, heads: Sequence[HeadSpec]):
        super().__init__()
        self.heads = list(heads)
        self.n_heads = len(self.heads)
        for i, h in enumerate(self.heads):
            self.register_buffer(f"Wq_{i}", h.Wq)
            self.register_buffer(f"Wk_{i}", h.Wk)
            self.register_buffer(f"Wv_{i}", h.Wv)
            self.register_buffer(f"Wo_{i}", h.Wo)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        B, T, D = X.shape
        Y = torch.zeros_like(X)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=X.device), diagonal=1)
        for i in range(self.n_heads):
            Wq = getattr(self, f"Wq_{i}").to(device=X.device, dtype=X.dtype)
            Wk = getattr(self, f"Wk_{i}").to(device=X.device, dtype=X.dtype)
            Wv = getattr(self, f"Wv_{i}").to(device=X.device, dtype=X.dtype)
            Wo = getattr(self, f"Wo_{i}").to(device=X.device, dtype=X.dtype)
            Q = X @ Wq
            K = X @ Wk
            V = X @ Wv
            scores = torch.matmul(Q, K.transpose(-1, -2))
            scores = scores.masked_fill(mask.view(1, T, T), -1.0e30)
            A = torch.softmax(scores, dim=-1)
            Y = Y + torch.matmul(A, V) @ Wo
        return X + Y


class FixedAttentionStack(nn.Module):
    def __init__(self, layers: Sequence[FixedGeneralMultiHeadCausalSelfAttention]):
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.n_heads = sum(x.n_heads for x in self.layers)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            X = layer(X)
        return X



class FixedPositionwiseReLUFFN(nn.Module):
    """Standard position-wise ReLU feedforward layer: relu(X W1 + b1) W2 + b2.

    The weights are fixed (not trained).  Two interchangeable implementations of
    the *same* function are provided:
      * ffn_mode="dense": materialize ordinary dense matrices W1 (D x H) and
        W2 (H x D) and compute the layer as plain matrix products.  This is the
        reference "X W + b" path.
      * ffn_mode="sparse": keep the (very sparse) weights in sparse storage to
        save memory for large instances.  Numerically identical to the dense path.
      * ffn_mode="auto": use dense when D*H is small, else sparse.
    """
    def __init__(self, D: int, H: int, W1_rows, W1_cols, W1_vals, b1: torch.Tensor, W2_rows, W2_cols, W2_vals, b2: torch.Tensor, dtype=torch.float64, ffn_mode: str = "auto", dense_max_entries: int = 60_000_000):
        super().__init__()
        self.D = int(D)
        self.hidden_width = int(H)
        if ffn_mode not in ("dense", "sparse", "auto"):
            raise ValueError("ffn_mode must be 'dense', 'sparse', or 'auto'")
        if ffn_mode == "auto":
            ffn_mode = "dense" if self.D * self.hidden_width <= dense_max_entries else "sparse"
        self.ffn_mode = ffn_mode
        self.register_buffer("b1", b1.to(dtype=dtype))
        self.register_buffer("b2", b2.to(dtype=dtype))
        self._cache = {}
        if ffn_mode == "dense":
            W1 = torch.zeros((self.D, self.hidden_width), dtype=dtype)   # X @ W1
            W2 = torch.zeros((self.hidden_width, self.D), dtype=dtype)   # H @ W2
            for r, c, val in zip(W1_rows, W1_cols, W1_vals):
                W1[int(r), int(c)] += val
            for r, c, val in zip(W2_rows, W2_cols, W2_vals):
                W2[int(r), int(c)] += val
            self.register_buffer("W1", W1)
            self.register_buffer("W2", W2)
        else:
            # transposed sparse operands for sparse.mm
            self.register_buffer("W1T_indices", torch.tensor([list(W1_cols), list(W1_rows)], dtype=torch.long))
            self.register_buffer("W1T_values", torch.tensor(list(W1_vals), dtype=dtype))
            self.register_buffer("W2T_indices", torch.tensor([list(W2_cols), list(W2_rows)], dtype=torch.long))
            self.register_buffer("W2T_values", torch.tensor(list(W2_vals), dtype=dtype))

    def _sparse_mats(self, device, dtype):
        key = (device.type, device.index, dtype)
        if key in self._cache:
            return self._cache[key]
        W1T = torch.sparse_coo_tensor(self.W1T_indices.to(device), self.W1T_values.to(device, dtype=dtype), (self.hidden_width, self.D), device=device, dtype=dtype).coalesce()
        W2T = torch.sparse_coo_tensor(self.W2T_indices.to(device), self.W2T_values.to(device, dtype=dtype), (self.D, self.hidden_width), device=device, dtype=dtype).coalesce()
        self._cache[key] = (W1T, W2T)
        return W1T, W2T

    def hidden(self, X2: torch.Tensor) -> torch.Tensor:
        """ReLU hidden activations for [N, D] inputs (audit helper; identical
        weights to forward on both the dense and the sparse path)."""
        if self.ffn_mode == "dense":
            W1 = self.W1.to(X2.device, dtype=X2.dtype)
            return F.relu(X2 @ W1 + self.b1.to(X2.device, dtype=X2.dtype))
        W1T, _ = self._sparse_mats(X2.device, X2.dtype)
        return F.relu(torch.sparse.mm(W1T, X2.t()).t() + self.b1.to(X2.device, dtype=X2.dtype))

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        B, T, D = X.shape
        X2 = X.reshape(B * T, D)
        if self.ffn_mode == "dense":
            W1 = self.W1.to(X.device, dtype=X.dtype)
            W2 = self.W2.to(X.device, dtype=X.dtype)
            H = F.relu(X2 @ W1 + self.b1.to(X.device, dtype=X.dtype))
            Y = H @ W2 + self.b2.to(X.device, dtype=X.dtype)
        else:
            W1T, W2T = self._sparse_mats(X.device, X.dtype)
            H = torch.sparse.mm(W1T, X2.t()).t() + self.b1.to(X.device, dtype=X.dtype)
            H = F.relu(H)
            Y = torch.sparse.mm(W2T, H.t()).t() + self.b2.to(X.device, dtype=X.dtype)
        return X + Y.reshape(B, T, D)


def token_output_feature_coords(fields: FieldIndex, tok: Token) -> List[int]:
    """Coordinates that describe a token in the structured next-token readout.

    These fields are separate from raw token-embedding fields.  The FFN writes
    them, and the dense output head scores each vocabulary token by averaging
    the fields that match that token.
    """
    f = fields
    coords: List[int] = [f.sl_next_type.start + f.type_to_i[tok.kind]]
    def node1(v: int):
        coords.append(f.sl_next_node1.start + v)
    def node2(v: int):
        coords.append(f.sl_next_node2.start + v)
    def digit(j: int):
        coords.append(f.sl_next_digit.start + j)
    def val(a: int):
        coords.append(f.sl_next_digit_val.start + a)
    def carry(c: int):
        coords.append(f.sl_next_carry.start + c)
    def cmp_state(st: int):
        coords.append(f.sl_next_cmp.start + st)

    if tok.kind in ("SOURCE", "GOAL", "S-NEXT", "BESTNODE", "SELECT", "CLOSE", "PATHREV"):
        v = tok.args[0]
        node1(v); node2(v)
    elif tok.kind in ("w-DIGIT", "E-NEXT"):
        u, v = tok.args[0], tok.args[1]
        node1(u); node2(v)
        if tok.kind == "w-DIGIT":
            digit(tok.args[2]); val(tok.args[3])
    elif tok.kind == "PARENT":
        v, u = tok.args
        node1(u); node2(v)
    elif tok.kind in ("h-DIGIT", "g-DIGIT"):
        v, j, a = tok.args
        node1(v); node2(v); digit(j); val(a)
    elif tok.kind == "BESTDIGIT":
        j, a = tok.args
        digit(j); val(a)
    elif tok.kind == "CALC":
        j, c = tok.args
        digit(j); carry(c)
    elif tok.kind == "RESULT":
        j, a, c = tok.args
        digit(j); val(a); carry(c)
    elif tok.kind == "COMPARE":
        j, st = tok.args
        digit(j); cmp_state(st)
    elif tok.kind == "SET":
        j = tok.args[0]
        digit(j)
    else:
        # mode tokens and STOP/NO_PATH have kind only.
        pass
    # Remove duplicates while preserving order.
    return list(dict.fromkeys(coords))


class FixedDenseLMHead(nn.Module):
    def __init__(self, fields: FieldIndex, vocab: SearchVocab, dtype=torch.float64):
        super().__init__()
        W = torch.zeros(fields.D, len(vocab), dtype=dtype)
        for j, tok in enumerate(vocab.tokens):
            coords = token_output_feature_coords(fields, tok)
            wt = 1.0 / float(len(coords))
            for c in coords:
                W[c, j] += wt
        b = torch.zeros((len(vocab),), dtype=dtype)
        self.register_buffer("W_vocab", W)
        self.register_buffer("b_vocab", b)
    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h @ self.W_vocab.to(h.device, dtype=h.dtype) + self.b_vocab.to(h.device, dtype=h.dtype)

# ============================================================
# Construction helpers
# ============================================================

@dataclass(frozen=True)
class Clause:
    # A rule is an AND of literals (pos coords ~1, neg coords ~0) emitting one
    # token.  All rules have UNIT weight; there are no score tiers.  Guards
    # partition every position, so exactly one rule fires per decision.
    pos: Tuple[int, ...]
    neg: Tuple[int, ...]
    out_token: int


def build_clause_output_ffn(fields: FieldIndex, vocab: SearchVocab, clauses: Sequence[Clause], dtype=torch.float64, ffn_mode: str = "auto") -> FixedPositionwiseReLUFFN:
    D = fields.D
    H = len(clauses)
    W1_rows: List[int] = []
    W1_cols: List[int] = []
    W1_vals: List[float] = []
    W2_rows: List[int] = []
    W2_cols: List[int] = []
    W2_vals: List[float] = []
    b1 = torch.zeros(H, dtype=dtype)
    b2 = torch.zeros(D, dtype=dtype)
    for j, cl in enumerate(clauses):
        k = len(cl.pos) + len(cl.neg)
        for idx in cl.pos:
            W1_rows.append(idx); W1_cols.append(j); W1_vals.append(1.0)
        for idx in cl.neg:
            W1_rows.append(idx); W1_cols.append(j); W1_vals.append(-1.0)
        b1[j] = len(cl.neg) - k + 0.25
        for coord in token_output_feature_coords(fields, vocab.token(cl.out_token)):
            W2_rows.append(j); W2_cols.append(coord); W2_vals.append(1.0)
    return FixedPositionwiseReLUFFN(D, H, W1_rows, W1_cols, W1_vals, b1, W2_rows, W2_cols, W2_vals, b2, dtype=dtype, ffn_mode=ffn_mode)


def make_multi_keyed_head(D: int, f: FieldIndex, query_slices: Sequence[slice], key_slices: Sequence[slice], copy_terms: Sequence[Tuple[int, int, float]], name: str, dtype, M: float, recency: float, key_type_coords: Optional[Sequence[int]] = None) -> HeadSpec:
    if len(query_slices) != len(key_slices):
        raise ValueError("query_slices and key_slices must have the same length")
    dims = [qs.stop - qs.start for qs in query_slices]
    for qs, ks in zip(query_slices, key_slices):
        if (qs.stop - qs.start) != (ks.stop - ks.start):
            raise ValueError("query/key slice sizes differ")
    use_type = bool(key_type_coords)
    qdim = sum(dims) + (1 if use_type else 0) + 2
    Wq = torch.zeros(D, qdim, dtype=dtype)
    Wk = torch.zeros(D, qdim, dtype=dtype)
    Wv = torch.zeros(D, len(copy_terms), dtype=dtype)
    Wo = torch.zeros(len(copy_terms), D, dtype=dtype)
    off = 0
    for qs, ks, dim in zip(query_slices, key_slices, dims):
        Wq[qs, off:off+dim] = torch.eye(dim, dtype=dtype)
        Wk[ks, off:off+dim] = M * torch.eye(dim, dtype=dtype)
        off += dim
    if use_type:
        Wq[f.i_one, off] = 1.0
        for tc in key_type_coords or []:
            Wk[tc, off] = M
        off += 1
    # UNIVERSAL DEFAULT: the mode token scores half a key-match below a
    # full match, so every lookup is total.  A full match beats it even
    # through softmax-copied query registers (whose leakage deficit is far
    # below M/2), and it beats every partial match (M + 5*T is far below
    # it for all relevant context lengths).  Copying the mode token yields
    # all-zero record fields: absent / false / no value.
    full = float(len(dims) + (1 if use_type else 0))
    Wq[f.i_one, off] = 1.0
    for m in f.mode_types:
        Wk[f.type_coord(m), off] = (full - 0.5) * M
    off += 1
    Wq[f.i_one, off] = 1.0
    Wk[f.i_pos, off] = recency
    for j, (src, dst, val) in enumerate(copy_terms):
        Wv[src, j] += 1.0
        Wo[j, dst] += float(val)
    return HeadSpec(Wq, Wk, Wv, Wo, name=name)


def _copy_digit_terms(src_digit_slice: slice, dst_digit_slice: slice, q: int) -> List[Tuple[int, int, float]]:
    return [(src_digit_slice.start + a, dst_digit_slice.start + a, 1.0) for a in range(q)]

# ============================================================
# Main model
# ============================================================

class GraphSearchTransformer(nn.Module):
    """Paper construction: two causal attention layers, ReLU FFN, linear readout."""

    def __init__(self, bounds: SearchBounds, dtype: torch.dtype = torch.float64,
                 ffn_mode: str = "auto", dense_readout: bool = False):
        super().__init__()
        self.bounds = bounds
        self.vocab = SearchVocab(bounds)
        self.fields = FieldIndex(bounds, len(self.vocab))
        self.embedding = FixedFieldEmbedding(self.vocab, self.fields, dtype)

        n, k = bounds.n, bounds.digit_count
        self.max_trace_tokens = n * (2 * n * (5 * k + 3) + 2) + n + 2
        max_prefix = 3 + k * (n * n + n + 1) + self.max_trace_tokens
        eta = 1e-4
        recency = math.log1p(2 / eta)
        scale = (recency * (max_prefix - 1) + math.log(2 * max_prefix / eta)) / (0.5 - 3 * eta)
        self.attention = self._build_attention(dtype, scale, recency)
        self.packed_layers = nn.ModuleList(PackedAttention(layer.heads) for layer in self.attention.layers)
        self.clauses = self._build_clauses()
        self.logic_ffn = build_clause_output_ffn(self.fields, self.vocab, self.clauses, dtype=dtype, ffn_mode=ffn_mode)
        if dense_readout:
            self.lm_head = FixedDenseLMHead(self.fields, self.vocab, dtype)
        else:
            self.lm_head = FactorizedReadout(self.fields, self.vocab, token_output_feature_coords, dtype)

    @property
    def device(self) -> torch.device:
        return self.embedding.anchor.device

    def _build_attention(self, dtype, M: float, recency: float) -> FixedAttentionStack:
        f, b, D = self.fields, self.bounds, self.fields.D
        n, B, q = b.n, b.digit_count, b.base
        mode_terms = [(f.type_coord(m), f.i_mode[m], 1.0) for m in f.mode_types]
        h_mode = make_multi_keyed_head(D, f, [], [], mode_terms, "latest_mode", dtype, M, recency, key_type_coords=[f.type_coord(m) for m in f.mode_types])
        # Incumbent register: the latest {BESTNODE, CLOSE, GOAL} token.  A
        # BESTNODE is a valid incumbent and carries its node; CLOSE and GOAL
        # are the tokens after which a selection scan begins (GOAL precedes
        # the first scan with no BESTNODE in between; CLOSE is emitted after
        # all of the previous scan's BESTNODEs), so recency alone invalidates
        # the register at every scan boundary -- no reset token is needed.
        best_terms: List[Tuple[int, int, float]] = [(f.type_coord("BESTNODE"), f.i_latest_best_valid, 1.0)]
        for v in range(n):
            best_terms.append((f.sl_node1.start + v, f.sl_latest_best_node.start + v, 1.0))
        h_best = make_multi_keyed_head(D, f, [], [], best_terms, "latest_best", dtype, M, recency, key_type_coords=[f.type_coord("BESTNODE"), f.type_coord("CLOSE"), f.type_coord("GOAL")])
        # CONTEXT REGISTER: the latest ITERATOR token {S-NEXT, E-NEXT}.  Its two
        # node fields give the active pair -- S-NEXT(k) carries k in both, so
        # the register reads (k, k) during selection and (u, v) during
        # expansion -- and its S-NEXT type bit is the phase flag.  Phase
        # non-interleaving (all of a scan's S-NEXT tokens precede SELECT; all
        # of an expansion's E-NEXT tokens precede CLOSE) guarantees that at every micro
        # token the latest iterator is the one that spawned it.
        ctx_terms: List[Tuple[int, int, float]] = []
        for u in range(n):
            ctx_terms.append((f.sl_node1.start + u, f.sl_latest_scanrelax_u.start + u, 1.0))
        for v in range(n):
            ctx_terms.append((f.sl_node2.start + v, f.sl_latest_scanrelax_v.start + v, 1.0))
        ctx_terms.append((f.type_coord("S-NEXT"), f.i_phase_scan, 1.0))
        h_ctx = make_multi_keyed_head(D, f, [], [], ctx_terms, "latest_iterator", dtype, M, recency, key_type_coords=[f.type_coord("S-NEXT"), f.type_coord("E-NEXT")])
        layer1 = FixedGeneralMultiHeadCausalSelfAttention([h_mode, h_best, h_ctx])

        heads2: List[HeadSpec] = []
        # Focus-node record for OWN-keyed reads only: the goal flag (consulted
        # at SELECT) and the source flag / parent pointer (consulted at
        # PATHREV).  At those positions the context register points at a stale
        # iterator, which is exactly why these two reads key on the token's own
        # node.  Everything else goes through the context-keyed heads below.
        upd_terms1: List[Tuple[int, int, float]] = [
            (f.type_coord("SOURCE"), f.node1["source"], 1.0),
        ]
        for pnode in range(n):
            upd_terms1.append((f.sl_parent_raw.start + pnode, f.node1["parent"].start + pnode, 1.0))  # type: ignore
        heads2.append(make_multi_keyed_head(D, f, [f.sl_node1], [f.sl_node2], upd_terms1, "node1_update", dtype, M, recency, key_type_coords=[f.type_coord("SOURCE"), f.type_coord("PARENT")]))
        heads2.append(make_multi_keyed_head(D, f, [f.sl_node1], [f.sl_node1], [(f.type_coord("GOAL"), f.node1["goal"], 1.0)], "node1_goal", dtype, M, recency, key_type_coords=[f.type_coord("GOAL")]))

        # Context-keyed ACTIVE heads, shared by both phases.  During selection
        # the context register is (k, k), so the target-status head doubles as
        # the candidate-eligibility read and the source-cost head doubles as
        # the candidate-priority operand; the heuristic head has the identical
        # schema keyed on the same register.
        active_v_status_terms: List[Tuple[int, int, float]] = [
            (f.type_coord("SOURCE"), f.active_node2["finite_src"], 1.0),
            (f.type_coord("PARENT"), f.active_node2["finite_par"], 1.0),
            (f.type_coord("CLOSE"), f.active_node2["closed"], 1.0),
        ]
        heads2.append(make_multi_keyed_head(D, f, [f.sl_latest_scanrelax_v], [f.sl_node2], active_v_status_terms, "active_v_status", dtype, M, recency, key_type_coords=[f.type_coord("SOURCE"), f.type_coord("PARENT"), f.type_coord("CLOSE")]))
        heads2.append(make_multi_keyed_head(D, f, [f.sl_latest_scanrelax_u, f.sl_digit], [f.sl_node1, f.sl_digit], _copy_digit_terms(f.sl_digit_val, f.active_node1["cost_digit"], q), "active_u_cost_digit", dtype, M, recency, key_type_coords=[f.type_coord("g-DIGIT")]))  # type: ignore
        heads2.append(make_multi_keyed_head(D, f, [f.sl_latest_scanrelax_v, f.sl_digit], [f.sl_node1, f.sl_digit], _copy_digit_terms(f.sl_digit_val, f.active_node2["cost_digit"], q), "active_v_cost_digit", dtype, M, recency, key_type_coords=[f.type_coord("g-DIGIT")]))  # type: ignore
        heads2.append(make_multi_keyed_head(D, f, [f.sl_latest_scanrelax_u, f.sl_digit], [f.sl_node1, f.sl_digit], _copy_digit_terms(f.sl_digit_val, f.sl_active_heur_digit, q), "active_heur_digit", dtype, M, recency, key_type_coords=[f.type_coord("h-DIGIT")]))
        # The weight head also carries EDGE EXISTENCE: E-NEXT(u,v) embeds digit
        # 0, so at a E-NEXT token the (u, v, digit-0) key matches w-DIGIT(u,v,0,.)
        # when the edge exists, copying its w-DIGIT type bit into the exists
        # flag; with no edge the lookup falls to the universal default
        # (exists 0, weight digits 0).  No EDGE tokens, no bespoke head.
        heads2.append(make_multi_keyed_head(D, f, [f.sl_latest_scanrelax_u, f.sl_latest_scanrelax_v, f.sl_digit], [f.sl_node1, f.sl_node2, f.sl_digit], _copy_digit_terms(f.sl_digit_val, f.sl_active_weight_digit, q) + [(f.type_coord("w-DIGIT"), f.i_active_edge_exists, 1.0)], "active_weight_digit", dtype, M, recency, key_type_coords=[f.type_coord("w-DIGIT")]))

        heads2.append(make_multi_keyed_head(D, f, [f.sl_digit], [f.sl_digit], _copy_digit_terms(f.sl_digit_val, f.sl_best_digit, q), "best_digit", dtype, M, recency, key_type_coords=[f.type_coord("BESTDIGIT")]))
        heads2.append(make_multi_keyed_head(D, f, [f.sl_digit], [f.sl_digit], _copy_digit_terms(f.sl_digit_val, f.sl_result_digit, q), "result_digit", dtype, M, recency, key_type_coords=[f.type_coord("RESULT")]))
        layer2 = FixedGeneralMultiHeadCausalSelfAttention(heads2)
        return FixedAttentionStack([layer1, layer2])

    def _next_after_scan_token_options(self, k: int) -> Tuple[Optional[Token], bool]:
        if k + 1 < self.bounds.n:
            return Token("S-NEXT", (k + 1,)), False
        return None, True

    def _next_relax_token(self, u: int, v: int) -> Token:
        if v + 1 < self.bounds.n:
            return Token("E-NEXT", (u, v + 1))
        return Token("CLOSE", (u,))

    def _cmp_next_state(self, state: int, a: int, b: int) -> int:
        # Low-to-high comparison: the state is overwritten at every digit where
        # the operands differ, so the final state reflects the most significant
        # difference (last difference wins).  0 = equal, 1 = less, 2 = greater.
        if a == b:
            return state
        return 1 if a < b else 2

    def _emit_next_after_scan(self, add, pos: List[int], neg: List[int], k: int, best_guaranteed: bool = False):
        f, b = self.fields, self.bounds
        fixed_next, final = self._next_after_scan_token_options(k)
        if not final:
            add(pos, neg, fixed_next)
        else:
            add(pos + [f.i_latest_best_valid], neg, None, select_latest_best=True)
            # The NO_PATH branch is only reachable when no candidate has been
            # recorded in this scan.  At call sites where a best is guaranteed to
            # exist (right after a comparison against it, or right after recording
            # it), that branch can never fire, so we omit its (dead) rule.
            if not best_guaranteed:
                add(pos, neg + [f.i_latest_best_valid], Token("NO_PATH"))

    def _build_clauses(self) -> List[Clause]:
        f, b, V = self.fields, self.bounds, self.vocab
        n, B, q = b.n, b.digit_count, b.base
        clauses: List[Clause] = []
        def tid(tok: Token) -> int:
            return V.id(tok)
        def t(kind: str) -> int:
            return f.type_coord(kind)
        def add(pos, neg, tok: Optional[Token], select_latest_best: bool = False):
            if select_latest_best:
                for bv in range(n):
                    clauses.append(Clause(tuple(pos + [f.sl_latest_best_node.start + bv]), tuple(neg), tid(Token("SELECT", (bv,)))))
            else:
                assert tok is not None
                clauses.append(Clause(tuple(pos), tuple(neg), tid(tok)))

        PH = f.i_phase_scan

        # ONE LOOP, TWO INSTANCES.  Both phases run: iterate an index; for
        # each eligible item, digit-compute a value (CALC/RESULT, low->high),
        # compare it to the incumbent (COMPARE, last difference wins, verdict
        # at index B), adopt iff strictly smaller (or directly if there is no
        # incumbent), and rewrite the incumbent's digits (SET + record write).
        # The phase differences live in a small table:
        #   iterator / eligibility: S-NEXT(k), finite & !closed
        #                       vs  E-NEXT(u,v),   edge   & !closed
        #   operands (CALC):    selection: g(k) [BFS/Dij] | h(k) [greedy]
        #                                  | g(k)+h(k) [A*]
        #                       expansion: g(u)+1 [BFS] | g(u)+w(u,v) [others]
        #   incumbent (COMPARE):    the best register     vs  g(v)'s record
        #   adopt marker:           BESTNODE(k)           vs  PARENT(v,u)
        #   record write (SET):     BESTDIGIT(j,d)        vs  g-DIGIT(v,j,d)
        # Phase-dependent rules carry the phase flag copied from the iterator.
        # Guards partition every position of a valid trace, so exactly one
        # rule fires (runtime-checked by the audit).

        # Start-of-scan rules.  The same boundary tokens (GOAL for the first
        # scan, CLOSE afterwards) invalidate the incumbent register.
        for kind in ("h-DIGIT", "CLOSE"):
            add([t(kind)], [], Token("S-NEXT", (0,)))

        # Iterator rules: the SAME 3-way partition on both sides
        # (ineligible-open / closed / eligible), both entering with CALC(0,0).
        # Eligibility is read through the context-keyed status head; at an
        # iterator token the context register is the token itself.
        for k in range(n):
            pos_scan = [t("S-NEXT"), f.sl_node1.start + k]
            self._emit_next_after_scan(add, pos_scan, [f.active_node2["finite_src"], f.active_node2["finite_par"], f.active_node2["closed"]], k)  # type: ignore
            self._emit_next_after_scan(add, pos_scan + [f.active_node2["closed"]], [], k)  # type: ignore
            add(pos_scan + [f.active_node2["finite_src"]], [f.active_node2["closed"]], Token("CALC", (0, 0)))  # type: ignore
            add(pos_scan + [f.active_node2["finite_par"]], [f.active_node2["closed"]], Token("CALC", (0, 0)))  # type: ignore
        for u in range(n):
            for v in range(n):
                rpos = [t("E-NEXT"), f.sl_node1.start + u, f.sl_node2.start + v]
                add(rpos, [f.i_active_edge_exists, f.active_node2["closed"]], self._next_relax_token(u, v))  # type: ignore
                add(rpos + [f.active_node2["closed"]], [], self._next_relax_token(u, v))  # type: ignore
                add(rpos + [f.i_active_edge_exists], [f.active_node2["closed"]], Token("CALC", (0, 0)))  # type: ignore

        # CALC: the mode x phase operand table -- the only place modes and
        # phases touch the arithmetic.  All operands arrive through the
        # context-keyed active registers.
        for j in range(B):
            for carry in range(2):
                apos = [t("CALC"), f.sl_digit.start + j, f.sl_carry.start + carry]
                # Selection: priority digit.
                for a in range(q):
                    for mode_name in ("BFS", "DIJKSTRA"):
                        add(apos + [PH, f.i_mode[mode_name], f.active_node1["cost_digit"].start + a], [], Token("RESULT", (j, a, 0)))  # type: ignore
                    add(apos + [PH, f.i_mode["GREEDY"], f.sl_active_heur_digit.start + a], [], Token("RESULT", (j, a, 0)))
                for a in range(q):
                    for h in range(q):
                        s = a + h + carry
                        d, co = s % q, s // q
                        add(apos + [PH, f.i_mode["ASTAR"], f.active_node1["cost_digit"].start + a, f.sl_active_heur_digit.start + h], [], Token("RESULT", (j, d, co)))  # type: ignore
                # Expansion: tentative-cost digit (BFS: +1 at digit 0).
                inc = 1 if j == 0 else 0
                for a in range(q):
                    s = a + inc + carry
                    d, co = s % q, s // q
                    add(apos + [f.i_mode["BFS"], f.active_node1["cost_digit"].start + a], [PH], Token("RESULT", (j, d, co)))  # type: ignore
                for mode_name in ("DIJKSTRA", "GREEDY", "ASTAR"):
                    for a in range(q):
                        for w in range(q):
                            s = a + w + carry
                            d, co = s % q, s // q
                            add(apos + [f.i_mode[mode_name], f.active_node1["cost_digit"].start + a, f.sl_active_weight_digit.start + w], [PH], Token("RESULT", (j, d, co)))  # type: ignore

        # RESULT interior transitions read only the carry (phase-free: both
        # phases continue the digit loop the same way).
        for j in range(B - 1):
            for carry in range(2):
                add([t("RESULT"), f.sl_digit.start + j, f.sl_carry.start + carry], [], Token("CALC", (j + 1, carry)))

        # RESULT boundary (last digit): the successor consults only the phase
        # context -- the incumbent-register flag in selection, the target's
        # finiteness (and the pair, for direct adoption) in expansion.
        bpos = [t("RESULT"), f.sl_digit.start + (B - 1)]
        add(bpos + [PH, f.i_latest_best_valid], [], Token("COMPARE", (0, 0)))
        for k in range(n):
            add(bpos + [PH, f.sl_latest_scanrelax_u.start + k], [f.i_latest_best_valid], Token("BESTNODE", (k,)))
        add(bpos + [f.active_node2["finite_src"]], [PH], Token("COMPARE", (0, 0)))  # type: ignore
        add(bpos + [f.active_node2["finite_par"]], [PH], Token("COMPARE", (0, 0)))  # type: ignore
        for u in range(n):
            for v in range(n):
                ctx = [f.sl_latest_scanrelax_u.start + u, f.sl_latest_scanrelax_v.start + v]
                add(bpos + ctx, [PH, f.active_node2["finite_src"], f.active_node2["finite_par"]], Token("PARENT", (v, u)))  # type: ignore

        # COMPARE transitions, digits LOW to HIGH (last difference wins), for
        # all indices 0..B-1; index B-1 emits the context-free VERDICT
        # COMPARE(B, st).  One shared family; the phase selects the incumbent
        # register: the best register in selection, g(v)'s record in expansion.
        for j in range(B):
            for state in range(3):
                for a in range(q):
                    for bd in range(q):
                        ns = self._cmp_next_state(state, a, bd)
                        base = [t("COMPARE"), f.sl_digit.start + j, f.sl_cmp.start + state, f.sl_result_digit.start + a]
                        add(base + [PH, f.sl_best_digit.start + bd], [], Token("COMPARE", (j + 1, ns)))
                        add(base + [f.active_node2["cost_digit"].start + bd], [PH], Token("COMPARE", (j + 1, ns)))  # type: ignore

        # COMPARE verdict successors: consult only the verdict payload plus
        # the phase context (the iterator register; at sweep end also the
        # incumbent register).
        for k in range(n):
            vsel = [t("COMPARE"), f.sl_digit.start + B, PH, f.sl_latest_scanrelax_u.start + k]
            add(vsel + [f.sl_cmp.start + 1], [], Token("BESTNODE", (k,)))
            for st in (0, 2):
                self._emit_next_after_scan(add, vsel + [f.sl_cmp.start + st], [], k, best_guaranteed=True)
        for u in range(n):
            for v in range(n):
                ctx = [f.sl_latest_scanrelax_u.start + u, f.sl_latest_scanrelax_v.start + v]
                vexp = [t("COMPARE"), f.sl_digit.start + B] + ctx
                add(vexp + [f.sl_cmp.start + 1], [PH], Token("PARENT", (v, u)))
                for st in (0, 2):
                    add(vexp + [f.sl_cmp.start + st], [PH], self._next_relax_token(u, v))

        # Adopt markers: single type-only rules on both sides.
        add([t("BESTNODE")], [], Token("SET", (0,)))
        add([t("PARENT")], [], Token("SET", (0,)))

        # Record rewrite (SET pass), digits low->high.  The write target is
        # the best register in selection and node v's cost record in
        # expansion (v from the context register).
        for j in range(B):
            for d in range(q):
                add([t("SET"), f.sl_digit.start + j, PH, f.sl_result_digit.start + d], [], Token("BESTDIGIT", (j, d)))
                for v in range(n):
                    add([t("SET"), f.sl_digit.start + j, f.sl_result_digit.start + d, f.sl_latest_scanrelax_v.start + v], [PH], Token("g-DIGIT", (v, j, d)))

        # Write-token interiors (index-only) and boundaries (context-only).
        for j in range(B - 1):
            add([t("BESTDIGIT"), f.sl_digit.start + j], [], Token("SET", (j + 1,)))
            add([t("g-DIGIT"), f.sl_digit.start + j], [], Token("SET", (j + 1,)))
        for k in range(n):
            self._emit_next_after_scan(add, [t("BESTDIGIT"), f.sl_digit.start + (B - 1), f.sl_latest_scanrelax_u.start + k], [], k, best_guaranteed=True)
        for u in range(n):
            for v in range(n):
                ctx = [f.sl_latest_scanrelax_u.start + u, f.sl_latest_scanrelax_v.start + v]
                add([t("g-DIGIT"), f.sl_digit.start + (B - 1)] + ctx, [], self._next_relax_token(u, v))

        # After SELECT: stop if goal, otherwise scan relaxations.  The goal
        # flag keys on SELECT's own node (the context register is stale here).
        for u in range(n):
            add([t("SELECT"), f.sl_node1.start + u, f.node1["goal"]], [], Token("STOP_SEARCH"))  # type: ignore
            add([t("SELECT"), f.sl_node1.start + u], [f.node1["goal"]], Token("E-NEXT", (u, 0)))  # type: ignore

        # Search stop and path reconstruction.  At STOP_SEARCH the incumbent
        # is the just-selected goal (SELECT chooses the incumbent, and no
        # boundary token intervenes before STOP_SEARCH).
        for g in range(n):
            add([t("STOP_SEARCH"), f.sl_latest_best_node.start + g], [], Token("PATHREV", (g,)))
        for v in range(n):
            add([t("PATHREV"), f.sl_node1.start + v, f.node1["source"]], [], Token("STOP_PATH"))  # type: ignore
            for p in range(n):
                add([t("PATHREV"), f.sl_node1.start + v, f.node1["parent"].start + p], [f.node1["source"]], Token("PATHREV", (p,)))  # type: ignore
        return clauses

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        if token_ids.dim() == 1:
            token_ids = token_ids.unsqueeze(0)
        X = self.embedding(token_ids)
        X = self.attention(X)
        X = self.logic_ffn(X)
        return self.lm_head(X)

    @torch.inference_mode()
    def next_logits(self, prefix_ids: Sequence[int], device: Optional[torch.device] = None) -> torch.Tensor:
        ids = torch.tensor(prefix_ids, dtype=torch.long, device=device or self.device).view(1, -1)
        x = self.attention(self.embedding(ids))[:, -1:]
        return self.lm_head(self.logic_ffn(x))[0, 0]

    def _audit_decision_position(self, x_att: torch.Tensor, logits: torch.Tensor, note: str) -> None:
        """Exclusivity audit at a decision position: EXACTLY ONE rule fires, and
        the LM head's argmax equals that rule's output token."""
        h = self.logic_ffn.hidden(x_att.reshape(1, -1))[0]
        active = (h > 1e-6).nonzero().flatten().tolist()
        if len(active) == 0:
            raise AssertionError(f"no rule fired at {note}")
        outs = {self.clauses[j].out_token for j in active}
        if len(active) != 1:
            names = sorted(str(self.vocab.token(o)) for o in outs)
            raise AssertionError(f"{len(active)} rules fired ({len(outs)} distinct outputs: {names}) at {note}")
        (want,) = outs
        got = int(torch.argmax(logits).item())
        if got != want:
            raise AssertionError(f"argmax {self.vocab.token(got)} != fired rule's {self.vocab.token(want)} at {note}")

    @torch.inference_mode()
    def generate(self, prompt: Sequence[Token], max_new_tokens: int | None = None,
                 *, use_cache: bool = True, audit: bool = False,
                 progress: Callable[[int], None] | None = None) -> list[Token]:
        """Return the prompt and the tokens generated by greedy decoding.

        The uncached route runs the individual heads for reference. It is
        intended for small examples. Audit compares each argmax against the
        firing ReLU guard; the guard never substitutes for the output head.
        """
        terminal = {"STOP_PATH", "NO_PATH"}
        limit = self.max_trace_tokens if max_new_tokens is None else max_new_tokens
        if not prompt or not 1 <= limit <= self.max_trace_tokens:
            raise ValueError("expected a prompt and a positive limit within the regime bound")
        out = self.vocab.ids(prompt)
        if not use_cache:
            if audit:
                raise ValueError("use the cached route to audit every guard")
            for step in range(limit):
                token_id = int(self.next_logits(out).argmax().item())
                out.append(token_id)
                if progress is not None:
                    progress(step + 1)
                if self.vocab.token(token_id).kind in terminal:
                    break
            return [self.vocab.token(i) for i in out]

        caches = [layer.new_cache(len(prompt)) for layer in self.packed_layers]

        def attention_chunk(ids: torch.Tensor, offset: int) -> torch.Tensor:
            x = self.embedding(ids, position_offset=offset)
            for layer, cache in zip(self.packed_layers, caches):
                x = layer(x, cache)
            return x[-1:]

        prompt_ids = torch.tensor(out, dtype=torch.long, device=self.device)
        for start in range(0, len(out), 128):
            x_att = attention_chunk(prompt_ids[start:start + 128], start)
        for step in range(limit):
            logits = self.lm_head(self.logic_ffn(x_att.unsqueeze(0)))[0, 0]
            next_id = logits.argmax()
            if audit:
                self._audit_decision_position(x_att, logits, str(self.vocab.token(out[-1])))
            token_id = int(next_id.item())
            out.append(token_id)
            if progress is not None:
                progress(step + 1)
            if self.vocab.token(token_id).kind in terminal or step + 1 == limit:
                break
            x_att = attention_chunk(next_id.view(1), len(out) - 1)
        return [self.vocab.token(i) for i in out]

    def encode_prompt(self, G: WeightedDiGraph, source: int, goal: int, mode: str, heuristic: Optional[Sequence[int]] = None) -> List[Token]:
        if not 1 <= G.n <= self.bounds.n or not (0 <= source < G.n and 0 <= goal < G.n):
            raise ValueError("graph or endpoints outside the regime")
        for u, v, weight in G.edges:
            if not (all(isinstance(x, int) for x in (u, v, weight))
                    and 0 <= u < G.n and 0 <= v < G.n and 1 <= weight <= self.bounds.max_w):
                raise ValueError(f"edge {(u, v, weight)} outside the regime")
        h = [0] * G.n if heuristic is None else list(heuristic)
        if len(h) != G.n or any(not isinstance(value, int) or not 0 <= value <= self.bounds.max_h for value in h):
            raise ValueError("provide one in-range heuristic value per node")
        h += [0] * (self.bounds.n - G.n)
        mode_tok = {
            "bfs": Token("BFS"),
            "dijkstra": Token("DIJKSTRA"),
            "greedy": Token("GREEDY"),
            "astar": Token("ASTAR"),
        }[mode]
        toks: List[Token] = [mode_tok]
        toks += [Token("SOURCE", (source,)), Token("GOAL", (goal,))]
        # Edges are listed positively as their weight digits: absent edges
        # have no token.  The weight head's universal default makes the
        # existence test total (no w-DIGIT(u,v,0) match -> exists 0).
        wmap: Dict[Tuple[int, int], int] = {}
        for u, v, w in G.edges:
            wmap[(u, v)] = min(int(w), wmap.get((u, v), int(w)))
        for u, v in sorted(wmap):
            for j, a in enumerate(self.bounds.digits(int(wmap[(u, v)]))):
                toks.append(Token("w-DIGIT", (u, v, j, a)))
        # Source cost is represented explicitly as zero digits.
        for j in range(self.bounds.digit_count):
            toks.append(Token("g-DIGIT", (source, j, 0)))
        for i, r in enumerate(h):
            for j, a in enumerate(self.bounds.digits(r)):
                toks.append(Token("h-DIGIT", (i, j, a)))
        return toks

    @staticmethod
    def extract_path(tokens: Sequence[Token]) -> Optional[List[int]]:
        if any(t.kind == "NO_PATH" for t in tokens):
            return None
        rev = [t.args[0] for t in tokens if t.kind == "PATHREV"]
        if not rev:
            return None
        return list(reversed(rev))

    def profile(self) -> dict[str, int | str]:
        return {
            "n": self.bounds.n,
            "base": self.bounds.base,
            "digits": self.bounds.digit_count,
            "vocab": len(self.vocab),
            "d_model": self.fields.D,
            "heads": self.attention.n_heads,
            "logic_units": self.logic_ffn.hidden_width,
            "ffn_mode": self.logic_ffn.ffn_mode,
        }
