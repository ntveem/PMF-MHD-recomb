"""Batching for the GPU stages (briefs/common.md, "Batching"): work items, cost keys, memory-budget chunks, padding to
a few bucket sizes, scatter back by original index.

Work items of the first-order stages are (bind, kind) units; each unit carries the 17 angles, so a unit is 17 ODE
instances.  Cost key: the stiffness, which is set by the Alfven frequency ~ k * Btild(B0) (the measured step counts
fall monotonically with it).  Units are sorted by the key and cut into contiguous chunks, so a chunk moves at the pace
of members like its stiffest one.

Padding: a chunk of n units is padded to the smallest bucket >= n by repeating its first unit.  The ODE instances are
independent rows (no reduction across the batch inside the integrator), so a repeated row cannot change any other row;
its outputs are dropped before scatter.  A repeated row also adds no integrator steps (it needs exactly the steps of
the row it copies).  Chunk sizes and buckets are recorded in the run metadata.
"""
import numpy as np


def buckets_upto(nmax, base=64, ratio=2.0):
    """Geometric bucket sizes base, base*ratio, ... up to the first >= nmax."""
    b = [int(base)]
    while b[-1] < nmax:
        b.append(int(np.ceil(b[-1] * ratio)))
    return b


def bucket_for(n, buckets):
    for b in buckets:
        if b >= n:
            return b
    return n


def plan(cost, bytes_per_unit, budget_bytes, max_units=None):
    """Sort units by cost (descending) and cut into contiguous chunks of <= budget // bytes_per_unit units (at least one).
    Returns a list of int arrays of unit indices (original order indices)."""
    order = np.argsort(-np.asarray(cost), kind="stable")
    per = max(1, int(budget_bytes // bytes_per_unit))
    if max_units:
        per = min(per, int(max_units))
    return [order[i:i + per] for i in range(0, len(order), per)]


def pad(idx, size):
    """Pad an index array to `size` by repeating its first entry; returns (padded, n_real)."""
    n = len(idx)
    if size <= n:
        return idx, n
    return np.concatenate([idx, np.full(size - n, idx[0], dtype=idx.dtype)]), n


def stiffness_cost(karr, Btild, kinds, binds):
    """Cost key per (bind, kind) unit: k * Btild(B0) (Alfven frequency scale)."""
    return np.asarray(karr)[kinds] * np.asarray(Btild)[binds]
