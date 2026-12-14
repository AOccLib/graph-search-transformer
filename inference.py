"""Equivalent matrix layouts for inference with fixed Transformer weights."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class KVCache:
    keys: torch.Tensor
    values: torch.Tensor
    length: int = 0

    def append(self, keys: torch.Tensor, values: torch.Tensor) -> None:
        end = self.length + keys.shape[1]
        if end > self.keys.shape[1]:
            capacity = max(end, 2 * self.keys.shape[1])
            new_keys = self.keys.new_empty((self.keys.shape[0], capacity, self.keys.shape[2]))
            new_values = self.values.new_empty((self.values.shape[0], capacity, self.values.shape[2]))
            new_keys[:, :self.length].copy_(self.keys[:, :self.length])
            new_values[:, :self.length].copy_(self.values[:, :self.length])
            self.keys, self.values = new_keys, new_values
        self.keys[:, self.length:end].copy_(keys)
        self.values[:, self.length:end].copy_(values)
        self.length = end


class PackedAttention(nn.Module):
    """The same projections as the individual heads, padded and batched.

    This is full causal softmax, including the low-weight off-target tokens.
    As in the proof, Q absorbs the usual sqrt(key width) factor: the stored
    projections are for the unscaled score formula used here.
    """

    def __init__(self, heads):
        super().__init__()
        self.head_count = len(heads)
        self.key_width = max(h.Wk.shape[1] for h in heads)
        self.value_width = max(h.Wv.shape[1] for h in heads)

        def pack(name, width):
            matrices = [getattr(h, name) for h in heads]
            return torch.cat([F.pad(w, (0, width - w.shape[1])) for w in matrices], dim=1)

        self.register_buffer("qkv", torch.cat([
            pack("Wq", self.key_width), pack("Wk", self.key_width),
            pack("Wv", self.value_width),
        ], dim=1))
        self.register_buffer("out", torch.cat([
            F.pad(h.Wo, (0, 0, 0, self.value_width - h.Wo.shape[0])) for h in heads
        ], dim=0))

    def new_cache(self, capacity: int) -> KVCache:
        return KVCache(
            self.qkv.new_empty((self.head_count, capacity, self.key_width)),
            self.qkv.new_empty((self.head_count, capacity, self.value_width)),
        )

    def forward(self, x: torch.Tensor, cache: KVCache) -> torch.Tensor:
        """Process a chunk of one sequence, attending to its prefix and itself."""
        start = cache.length
        count = x.shape[0]
        key_size = self.head_count * self.key_width
        value_size = self.head_count * self.value_width
        q, k, v = (x @ self.qkv).split((key_size, key_size, value_size), dim=-1)
        q = q.reshape(count, self.head_count, self.key_width).transpose(0, 1)
        k = k.reshape(count, self.head_count, self.key_width).transpose(0, 1)
        v = v.reshape(count, self.head_count, self.value_width).transpose(0, 1)
        cache.append(k, v)
        scores = q @ cache.keys[:, :cache.length].transpose(-1, -2)
        if count > 1:
            query_positions = torch.arange(start, cache.length, device=x.device)
            key_positions = torch.arange(cache.length, device=x.device)
            scores.masked_fill_(key_positions > query_positions[:, None], -torch.inf)
        values = scores.softmax(dim=-1) @ cache.values[:, :cache.length]
        return x + values.transpose(0, 1).reshape(count, value_size) @ self.out


class FactorizedReadout(nn.Module):
    """Score every token with the paper's linear output matrix.

    The large per-edge block is a Cartesian product. Broadcasting its partial
    sums evaluates its columns without storing a dense D-by-vocabulary matrix.
    The remaining columns have at most five nonzero entries each.
    """

    def __init__(self, fields, vocab, output_coords, dtype):
        super().__init__()
        self.fields = fields
        n = fields.bounds.n
        self.digits = fields.bounds.digit_count
        self.base = fields.bounds.base
        self.pair_start = 4 + 7 * n
        self.pair_end = self.pair_start + n * n * (2 + self.digits * self.base)
        other = vocab.tokens[:self.pair_start] + vocab.tokens[self.pair_end:]
        coords = [output_coords(fields, token) for token in other]
        width = max(map(len, coords))
        self.register_buffer("other_coords", torch.tensor([
            row + [fields.D] * (width - len(row)) for row in coords
        ], dtype=torch.long))
        self.register_buffer("other_scale", torch.tensor([1 / len(row) for row in coords], dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.fields
        node_sum = x[..., f.sl_next_node1, None] + x[..., None, f.sl_next_node2]
        types = x[..., f.sl_next_type]
        iterator = ((node_sum + types[..., f.type_to_i["E-NEXT"], None, None]) / 3).unsqueeze(-1)
        parent = ((node_sum + types[..., f.type_to_i["PARENT"], None, None]) / 3).unsqueeze(-1)
        digits = x[..., f.sl_next_digit][..., :self.digits]
        digit_sum = digits[..., :, None] + x[..., None, f.sl_next_digit_val]
        edge_sum = node_sum + types[..., f.type_to_i["w-DIGIT"], None, None]
        weights = (edge_sum[..., None, None] + digit_sum[..., None, None, :, :]) / 5
        pairs = torch.cat((iterator, parent, weights.flatten(-2)), dim=-1).flatten(-3)
        other = F.pad(x, (0, 1))[..., self.other_coords].sum(dim=-1) * self.other_scale
        return torch.cat((other[..., :self.pair_start], pairs, other[..., self.pair_start:]), dim=-1)
