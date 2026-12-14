#!/usr/bin/env python3
"""Inspect the fixed-weight search Transformer one decoding step at a time.

The default is the paper's three-node Dijkstra example, from source 2 to
goal 0. For each requested step the script shows:

  1. what every attention head copies: the position/token it attends to
     (actual softmax weights), and the workspace fields it writes, with the
     values actually written (heads that match nothing fall to the default
     and copy zeros);
  2. the FFN rule that fires (pre-activation z > 0, exactly one on valid
     traces) and the runner-up rules closest to firing, with their scores
     and the guard literals that failed;
  3. the resulting workspace of the last position (nonzero fields, named),
     plus the next-token fields the fired rule writes;
  4. the top logits and the emitted token.

Everything is read off the model's own tensors (embeddings, Wq/Wk/Wv/Wo,
W1/b1/W2, LM head); nothing is simulated.  At the end the inspected steps
are cross-checked against model.generate(audit=True).

Usage examples:
  python3 inspect_step.py                          # default example, 4 steps
  python3 inspect_step.py --steps 12
  python3 inspect_step.py --all                    # every step until STOP
  python3 inspect_step.py --start 20 --steps 3     # steps 20..22
  python3 inspect_step.py --mode dijkstra --edges 0-1:2,0-2:12,1-2:3 \
      --source 0 --goal 2 --heur 0,0,0
"""
from __future__ import annotations

import argparse
from typing import Dict, List, Sequence, Tuple

import torch

from graph_search_transformer import (
    GraphSearchTransformer as Model,
    SearchBounds, WeightedDiGraph, Token,
)

TOL = 1e-6


# ------------------------------------------------------------------
# Coordinate names: one readable label per embedding coordinate.
# ------------------------------------------------------------------
def coord_names(f) -> List[str]:
    """One label per coordinate, in the PAPER's vocabulary: static token
    fields TYPE/N1/N2/DIG/VAL/CARRY/CMP/PAR (Table `layout'), workspace
    fields ws_* (Table 2 / tab:heads), next-token fields NEXT_*."""
    names = ["?"] * f.D
    def put(c: int, s: str):
        names[c] = s
    def put_sl(sl: slice, fmt, labels=None):
        for i, c in enumerate(range(sl.start, sl.stop)):
            put(c, fmt.format(labels[i] if labels else i))
    B = f.bounds.digit_count
    digl = [str(j) for j in range(B)] + ["B=verdict"]
    put_sl(f.sl_type, "TYPE[{}]", f.types)
    put_sl(f.sl_node1, "N1[{}]")
    put_sl(f.sl_node2, "N2[{}]")
    put_sl(f.sl_digit, "DIG[{}]", digl)
    put_sl(f.sl_digit_val, "VAL[{}]")
    put_sl(f.sl_carry, "CARRY[{}]")
    put_sl(f.sl_cmp, "CMP[{}]", ["eq", "lt", "gt"])
    put_sl(f.sl_parent_raw, "PAR[{}]")
    put(f.i_one, "ONE")
    put(f.i_pos, "POS")
    for m, c in f.i_mode.items():
        put(c, f"ws_mode[{m.replace('MODE_', '')}]")
    put_sl(f.sl_latest_best_node, "ws_best[{}]")
    put(f.i_latest_best_valid, "ws_hasbest")
    put_sl(f.sl_latest_scanrelax_u, "ws_u[{}]")
    put_sl(f.sl_latest_scanrelax_v, "ws_v[{}]")
    put(f.i_phase_scan, "ws_phase")
    put(f.node1["source"], "ws_source")
    put(f.node1["goal"], "ws_goal")
    put_sl(f.node1["parent"], "ws_parent[{}]")
    put_sl(f.active_node1["cost_digit"], "ws_gu[{}]")
    put(f.active_node2["finite_src"], "ws_v_source")
    put(f.active_node2["finite_par"], "ws_v_parent")
    put(f.active_node2["closed"], "ws_v_closed")
    put_sl(f.active_node2["cost_digit"], "ws_gv[{}]")
    put(f.i_active_edge_exists, "ws_exists")
    put_sl(f.sl_active_weight_digit, "ws_w[{}]")
    put_sl(f.sl_active_heur_digit, "ws_h[{}]")
    put_sl(f.sl_best_digit, "ws_bestdig[{}]")
    put_sl(f.sl_result_digit, "ws_result[{}]")
    put_sl(f.sl_next_type, "NEXT_TYPE[{}]", f.types)
    put_sl(f.sl_next_node1, "NEXT_N1[{}]")
    put_sl(f.sl_next_node2, "NEXT_N2[{}]")
    put_sl(f.sl_next_digit, "NEXT_DIG[{}]", digl)
    put_sl(f.sl_next_digit_val, "NEXT_VAL[{}]")
    put_sl(f.sl_next_carry, "NEXT_CARRY[{}]")
    put_sl(f.sl_next_cmp, "NEXT_CMP[{}]", ["eq", "lt", "gt"])
    return names


# ------------------------------------------------------------------
# Field layout: the paper's FIELDS (Table `layout' / Table 2), each a
# scalar coordinate or a one-hot slice.  The inspector reports at field
# level -- e.g. writing ws_best means writing all n coordinates of the
# one-hot (zeros included).  Notation: e[k] = one-hot at k.
# ------------------------------------------------------------------
def field_layout(f):
    B = f.bounds.digit_count
    digl = [str(j) for j in range(B)] + ["B"]   # index B = comparison verdict
    out = []
    def add(name, sl, section, kind="onehot", labels=None):
        coords = (list(range(sl.start, sl.stop)) if isinstance(sl, slice)
                  else [sl])
        out.append((name, coords, labels, kind, section))
    add("TYPE", f.sl_type, "tok", "named", f.types)
    add("N1", f.sl_node1, "tok"); add("N2", f.sl_node2, "tok")
    add("DIG", f.sl_digit, "tok", "onehot", digl)
    add("VAL", f.sl_digit_val, "tok")
    add("CARRY", f.sl_carry, "tok")
    add("CMP", f.sl_cmp, "tok", "named", ["eq", "lt", "gt"])
    add("PAR", f.sl_parent_raw, "tok")
    mode_coords = [f.i_mode[m] for m in f.mode_types]
    out.append(("ws_mode", mode_coords,
                [m.replace("MODE_", "") for m in f.mode_types], "named", "l1"))
    add("ws_hasbest", f.i_latest_best_valid, "l1", "scalar")
    add("ws_best", f.sl_latest_best_node, "l1")
    add("ws_u", f.sl_latest_scanrelax_u, "l1")
    add("ws_v", f.sl_latest_scanrelax_v, "l1")
    add("ws_phase", f.i_phase_scan, "l1", "scalar")
    add("ws_source", f.node1["source"], "l2", "scalar")
    add("ws_goal", f.node1["goal"], "l2", "scalar")
    add("ws_parent", f.node1["parent"], "l2")
    add("ws_gu", f.active_node1["cost_digit"], "l2")
    add("ws_v_source", f.active_node2["finite_src"], "l2", "scalar")
    add("ws_v_parent", f.active_node2["finite_par"], "l2", "scalar")
    add("ws_v_closed", f.active_node2["closed"], "l2", "scalar")
    add("ws_gv", f.active_node2["cost_digit"], "l2")
    add("ws_exists", f.i_active_edge_exists, "l2", "scalar")
    add("ws_w", f.sl_active_weight_digit, "l2")
    add("ws_h", f.sl_active_heur_digit, "l2")
    add("ws_bestdig", f.sl_best_digit, "l2")
    add("ws_result", f.sl_result_digit, "l2")
    add("NEXT_TYPE", f.sl_next_type, "next", "named", f.types)
    add("NEXT_N1", f.sl_next_node1, "next")
    add("NEXT_N2", f.sl_next_node2, "next")
    add("NEXT_DIG", f.sl_next_digit, "next", "onehot", digl)
    add("NEXT_VAL", f.sl_next_digit_val, "next")
    add("NEXT_CARRY", f.sl_next_carry, "next")
    add("NEXT_CMP", f.sl_next_cmp, "next", "named", ["eq", "lt", "gt"])
    return out


def render_field(field, get) -> str:
    """One field as the paper reads it: scalar value, label of a pure
    one-hot (e[k] / type name), or the explicit mixture if leaky."""
    name, coords, labels, kind, _ = field
    if kind == "scalar":
        return f"{name}={fmt_val(get(coords[0]))}"
    nz = [(i, get(c)) for i, c in enumerate(coords) if abs(get(c)) > 1e-3]
    if not nz:
        return f"{name}=0"
    def lbl(i):
        return labels[i] if labels else str(i)
    if len(nz) == 1 and abs(nz[0][1] - 1.0) <= 0.011:
        return f"{name}={lbl(nz[0][0])}" if kind == "named" \
            else f"{name}=e[{lbl(nz[0][0])}]"
    return name + "=" + "+".join(f"{v:.3f}·e[{lbl(i)}]" for i, v in nz)


# ------------------------------------------------------------------
# Recover each head's copy channels (src coord -> dst coord, weight)
# from its Wv / Wo matrices.
# ------------------------------------------------------------------
def head_channels(layer, i: int) -> List[Tuple[int, int, float]]:
    Wv = getattr(layer, f"Wv_{i}")
    Wo = getattr(layer, f"Wo_{i}")
    chans = []
    for j in range(Wv.shape[1]):
        srcs = torch.nonzero(Wv[:, j]).flatten().tolist()
        dsts = torch.nonzero(Wo[j, :]).flatten().tolist()
        for s in srcs:
            for d in dsts:
                chans.append((s, d, float(Wv[s, j] * Wo[j, d])))
    return chans


# ------------------------------------------------------------------
# One full forward pass with instrumentation at the last position.
# Identical math to the model's forward (same tensors, same masking).
# ------------------------------------------------------------------
def instrumented_forward(model, ids: List[int]):
    X = model.embedding(torch.tensor([ids], dtype=torch.long))
    T = len(ids)
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    head_reports = []   # (global_idx, name, A_last[T], contrib[D], dst_coords)
    g = 0
    for layer in model.attention.layers:
        Y = torch.zeros_like(X)
        for i in range(layer.n_heads):
            Wq, Wk = getattr(layer, f"Wq_{i}"), getattr(layer, f"Wk_{i}")
            Wv, Wo = getattr(layer, f"Wv_{i}"), getattr(layer, f"Wo_{i}")
            Q, K, V = X @ Wq, X @ Wk, X @ Wv
            scores = (Q @ K.transpose(-1, -2)).masked_fill(mask, -1.0e30)
            A = torch.softmax(scores, dim=-1)
            Y = Y + (A @ V) @ Wo
            g += 1
            dsts = list(dict.fromkeys(
                d for _, d, _ in head_channels(layer, i)))  # every field it writes
            head_reports.append((g, layer.heads[i].name, A[0, -1].clone(),
                                 ((A[0, -1:] @ V[0]) @ Wo).squeeze(0), dsts))
        X = X + Y
    x_att = X[0, -1].clone()                     # workspace after attention
    Xf = model.logic_ffn(X)
    x_ffn = Xf[0, -1].clone()
    logits = model.lm_head(Xf)[0, -1]
    return head_reports, x_att, x_ffn, logits


def ffn_preactivations(model, x: torch.Tensor) -> torch.Tensor:
    """z = x @ W1 + b1 (before ReLU), on either the dense or sparse path."""
    ffn = model.logic_ffn
    if ffn.ffn_mode == "dense":
        return x @ ffn.W1 + ffn.b1
    W1T, _ = ffn._sparse_mats(x.device, x.dtype)
    return torch.sparse.mm(W1T, x.view(-1, 1)).flatten() + ffn.b1


# ------------------------------------------------------------------
# Pretty printing
# ------------------------------------------------------------------
def fmt_val(v: float) -> str:
    return f"{v:.4f}".rstrip("0").rstrip(".") if abs(v) >= 5e-5 else "0"


def clause_str(model, names, cl) -> str:
    pos = " & ".join(names[c] for c in cl.pos)
    neg = "".join(f" & !{names[c]}" for c in cl.neg)
    return f"{pos}{neg}  ->  {model.vocab.token(cl.out_token)}"


def print_heads(model, fields, ids, head_reports, verbose_default: bool):
    print("  attention heads (numbered as in Table 2; what each one copies):")
    coord2field = {c: fl for fl in fields for c in fl[1]}
    for g, hname, A, contrib, dsts in head_reports:
        top = torch.topk(A, k=min(2, A.numel()))
        p0, w0 = int(top.indices[0]), float(top.values[0])
        tok0 = model.vocab.token(ids[p0])
        att = f"attends {str(tok0):<18s} @pos {p0:<3d} (weight {w0:.4f}"
        if top.indices.numel() > 1 and float(top.values[1]) > 5e-4:
            p1 = int(top.indices[1])
            att += f"; next {model.vocab.token(ids[p1])} @{p1} {float(top.values[1]):.4f}"
        att += ")"
        # the head's target FIELDS, in the from->to order of Table 2;
        # writing a field sets all its coordinates (zeros included)
        hfields = list(dict.fromkeys(id(coord2field[d]) for d in dsts))
        byid = {id(fl): fl for fl in fields}
        rendered = ", ".join(
            render_field(byid[fi], lambda c: float(contrib[c])) for fi in hfields)
        if not any(abs(float(contrib[d])) > 1e-3 for d in dsts):
            if verbose_default:
                print(f"    h{g:<2d} {hname:<20s} {att}   no match -> default: {rendered}")
            else:
                print(f"    h{g:<2d} {hname:<20s} no match -> default: {rendered}")
        else:
            print(f"    h{g:<2d} {hname:<20s} {att}")
            print(f"        writes: {rendered}")


def print_rules(model, names, x_att, z, near: int):
    fired = torch.nonzero(z > TOL).flatten().tolist()
    print(f"  FFN rule bank ({len(model.clauses)} units): {len(fired)} fired")
    for j in fired:
        cl = model.clauses[j]
        print(f"    FIRED  #{j:<5d} z=+{float(z[j]):.4f}   {clause_str(model, names, cl)}")
    order = torch.argsort(z, descending=True).tolist()
    shown = 0
    print(f"  closest non-fired rules (top {near} by score; fire needs z>0):")
    for j in order:
        if j in fired:
            continue
        cl = model.clauses[j]
        fails = []
        for c in cl.pos:
            if float(x_att[c]) < 0.5:
                fails.append(f"needs {names[c]} (={fmt_val(float(x_att[c]))})")
        for c in cl.neg:
            if float(x_att[c]) > 0.5:
                fails.append(f"needs !{names[c]} (={fmt_val(float(x_att[c]))})")
        why = "; ".join(fails[:3]) if fails else "guard nearly met"
        print(f"    #{j:<5d} z={float(z[j]):+.4f}   {clause_str(model, names, cl)}")
        print(f"           fails: {why}")
        shown += 1
        if shown >= near:
            break


def print_workspace(model, fields, f, x_att, x_ffn):
    labels = {"tok": "token's own fields ", "l1": "layer-1 registers  ",
              "l2": "layer-2 records    ", "next": "FFN wrote          "}
    print(f"  workspace of the last position (nonzero fields; "
          f"pos={int(x_att[f.i_pos])}; e[k] = one-hot at k):")
    for sec in ("tok", "l1", "l2", "next"):
        x = (x_ffn - x_att) if sec == "next" else x_att
        rend = [render_field(fl, lambda c: float(x[c]))
                for fl in fields if fl[4] == sec
                and any(abs(float(x[c])) > 1e-3 for c in fl[1])]
        if rend:
            print(f"    {labels[sec]}: " + ", ".join(rend))


def print_logits(model, logits, topk: int) -> int:
    top = torch.topk(logits, k=min(topk, logits.numel()))
    lead = " | ".join(f"{model.vocab.token(int(i))} {float(v):.4f}"
                      for i, v in zip(top.indices, top.values))
    nxt = int(torch.argmax(logits))
    print(f"  logits (top {min(topk, logits.numel())}): {lead}")
    print(f"  emitted: {model.vocab.token(nxt)}")
    return nxt


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
def parse_edges(s: str) -> List[Tuple[int, int, int]]:
    out = []
    for part in s.split(","):
        uv, w = part.split(":")
        u, v = uv.split("-")
        out.append((int(u), int(v), int(w)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--base", type=int, default=10)
    ap.add_argument("--edges", default="2-0:3,2-1:1,1-0:1",
                    help="u-v:w comma-separated")
    ap.add_argument("--source", type=int, default=2)
    ap.add_argument("--goal", type=int, default=0)
    ap.add_argument("--heur", default="0,0,0", help="h(v) comma-separated")
    ap.add_argument("--mode", default="dijkstra",
                    choices=["bfs", "dijkstra", "greedy", "astar"])
    ap.add_argument("--start", type=int, default=0,
                    help="first decoding step to inspect (0 = first generated token)")
    ap.add_argument("--steps", type=int, default=4, help="steps to inspect")
    ap.add_argument("--all", action="store_true", help="inspect every step")
    ap.add_argument("--near", type=int, default=4, help="runner-up rules to show")
    ap.add_argument("--topk", type=int, default=6, help="logits to show")
    ap.add_argument("--show-default-attn", action="store_true",
                    help="also print where zero-copying heads attend")
    args = ap.parse_args()

    edges = parse_edges(args.edges)
    heur = [int(x) for x in args.heur.split(",")]
    max_w = max((w for _, _, w in edges), default=1)
    bounds = SearchBounds(n=args.n, max_w=max_w, max_h=max(max(heur), 0),
                          base=args.base)
    G = WeightedDiGraph(args.n, tuple(edges))
    model = Model(bounds)
    f, names = model.fields, coord_names(model.fields)
    fields = field_layout(f)
    prompt = model.encode_prompt(G, args.source, args.goal, args.mode, heur)

    print(f"model profile: {model.profile()}")
    print(f"prompt ({len(prompt)} tokens): " + " ".join(str(t) for t in prompt))
    print()

    # Ground truth for cross-checking, with the model's own runtime audit on.
    full = model.generate(prompt, audit=True)
    gen = full[len(prompt):]

    ids = model.vocab.ids(prompt)
    last = args.start + args.steps if not args.all else len(gen)
    inspected: List[int] = []
    for step in range(min(last, len(gen))):
        ids_now = ids + [model.vocab.id(t) for t in gen[:step]]
        if step < args.start:
            continue
        print("=" * 78)
        print(f"STEP {step}: sequence length {len(ids_now)}, last token "
              f"{model.vocab.token(ids_now[-1])}")
        print("=" * 78)
        heads, x_att, x_ffn, logits = instrumented_forward(model, ids_now)
        print_heads(model, fields, ids_now, heads, args.show_default_attn)
        print_workspace(model, fields, f, x_att, x_ffn)
        z = ffn_preactivations(model, x_att)
        print_rules(model, names, x_att, z, args.near)
        nxt = print_logits(model, logits, args.topk)
        assert model.vocab.token(nxt) == gen[step], \
            f"inspector disagrees with generate() at step {step}"
        inspected.append(nxt)
        print()

    print("=" * 78)
    print(f"cross-check: all {len(inspected)} inspected steps match "
          f"model.generate(audit=True)  [OK]")
    print(f"full trace ({len(gen)} generated tokens): "
          + " ".join(str(t) for t in gen))
    path = model.extract_path(full)
    print(f"decoded path: {path}")


if __name__ == "__main__":
    main()
