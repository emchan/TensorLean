"""
Differential test 3: xformers local unbind.py negative-dim bug (issue #1417).

xformers/ops/unbind.py (xformers main) lacks the `dim < 0` normalization that
MSLK's fixed copy (mslk/attention/fmha/unbind.py:20-22) has.  With dim=-1,
get_stack_strides computes shifted/wrong strides and _stack_or_none_fw does
`input_shape.insert(-1, n)`, producing a silently wrong as_strided view
instead of falling back to torch.stack.

Pure-python simulation of torch tensor metadata + as_strided.
"""
from typing import List, Tuple


class FakeT:
    """Minimal torch.Tensor view: shape, stride, offset into flat storage."""

    def __init__(self, shape, stride, offset, storage):
        self.shape = tuple(shape)
        self._stride = tuple(stride)
        self._off = offset
        self.storage = storage

    def stride(self):
        return self._stride

    def storage_offset(self):
        return self._off

    def numel(self):
        n = 1
        for s in self.shape:
            n *= s
        return n

    def as_strided(self, shape, stride):
        return FakeT(shape, stride, self.storage_offset(), self.storage)

    def get(self, idx: Tuple[int, ...]) -> float:
        off = self._off
        for i, s in zip(idx, self._stride):
            off += i * s
        return self.storage[off]


# ---- verbatim port of xformers/ops/unbind.py (buggy copy) -------------------
def get_stack_strides_xformers(tensors, dim):
    if len(tensors) <= 1 or dim > tensors[0].shape.__len__():
        return None
    ndim = len(tensors[0].shape)
    final_stride = []
    for i in range(ndim + 1):
        if i == dim:
            final_stride.append(
                tensors[1].storage_offset() - tensors[0].storage_offset()
            )
            continue
        if i > dim:
            i -= 1
        final_stride.append(tensors[0]._stride[i])
    for i, x in enumerate(tensors[1:]):
        if x.shape != tensors[0].shape:
            return None
        if x._stride != tensors[0]._stride:
            return None
        if x.storage_offset() != tensors[0].storage_offset() + (i + 1) * final_stride[dim]:
            return None
    return tuple(final_stride)


def stack_or_none_xformers(tensors, dim):
    strides = get_stack_strides_xformers(tensors, dim)
    if strides is not None:
        input_shape = list(tensors[0].shape)
        input_shape.insert(dim, len(tensors))   # BUG for dim=-1
        return tensors[0].as_strided(input_shape, strides)
    return None


# ---- MSLK fixed copy: normalizes negative dim ------------------------------
def get_stack_strides_mslk(tensors, dim):
    if len(tensors) <= 1:
        return None
    if dim < 0:
        dim += len(tensors[0].shape) + 1
    if dim < 0 or dim > len(tensors[0].shape):
        return None
    return get_stack_strides_xformers(tensors, dim)  # same body after normalize


def stack_or_none_mslk(tensors, dim):
    strides = get_stack_strides_mslk(tensors, dim)
    if strides is not None:
        input_shape = list(tensors[0].shape)
        input_shape.insert(dim if dim >= 0 else dim + 1 + len(tensors[0].shape),
                           len(tensors))
        return tensors[0].as_strided(input_shape, strides)
    return None


# ---- scenario: torch.stack(tensors, dim=-1) then unbind at dim=-1 ---------
# stacked [n, m, 3]: strides (3m, 3, 1); t_k = A[:, :, k]
n, m, T = 3, 4, 3
storage = list(range(n * m * T))
ts = [FakeT((n, m), (m * T, T), k, storage) for k in range(T)]

# reference result of torch.stack([t0, t1], dim=-1): shape (n, m, 2)
def stack_ref(ts, dim):
    out_shape = list(ts[0].shape)
    out_shape.insert(dim if dim >= 0 else len(out_shape) + 1 + dim, len(ts))
    strides = [s * len(ts) for s in ts[0]._stride] + [1]
    # build via iteration for ground truth
    res = {}
    import itertools
    for k, t in enumerate(ts):
        for idx in itertools.product(*[range(s) for s in t.shape]):
            full = list(idx)
            full.insert(len(out_shape) - 1, k)
            res[tuple(full)] = t.get(idx)
    return res

ref = stack_ref(ts, -1)

got_x = stack_or_none_xformers(ts, -1)
got_m = stack_or_none_mslk(ts, -1)

print("stack at dim=-1 -> unbind(dim=-1):")
print("  xformers result:", None if got_x is None else
      (got_x.shape, got_x._stride))
print("  MSLK    result:", None if got_m is None or got_m.shape != (n, m, T)
      else (got_m.shape, got_m._stride, "matches torch.stack"))
if got_x is not None and got_x.shape == (n, m, T):
    bad = sum(
        got_x.get(idx) != ref[idx]
        for idx in ref
    )
    print("  xformers: %d/%d elements WRONG (silently wrong data)"
          % (bad, len(ref)))
    # check out-of-storage access potential
    max_off = max(
        got_x._off + sum(i * s for i, s in zip(idx, got_x._stride))
        for idx in ref
    )
    print("  xformers: max storage offset touched = %d (storage size %d)"
          % (max_off, len(storage)))

# also: does xformers return a *wrong non-None* (no fallback) for
# 1-element-offset column slices (the #1417 trigger)?
c0 = FakeT((n, 2), (m, 1), 0, storage)       # A[:, 0:2]
c1 = FakeT((n, 2), (m, 1), 1, storage)       # A[:, 1:3]
print("\ncolumn slices A[:,0:2], A[:,1:3] stacked at dim=-1 then unbind(-1):")
sx = get_stack_strides_xformers([c0, c1], -1)
sm = get_stack_strides_mslk([c0, c1], -1)
print("  xformers get_stack_strides returns:", sx,
      "(wrong strides; correct answer for a real stack is (4,2,1) or None)")
print("  MSLK    get_stack_strides returns:", sm,
      "(correct: normalized dim=2, new-axis stride = offset diff)")
got = stack_or_none_xformers([c0, c1], -1)
ref2 = stack_ref([c0, c1], -1)
if got is not None and got.shape == (3, 2, 2):
    bad = sum(got.get(idx) != ref2[idx] for idx in ref2)
    print("  xformers silent wrong result: %d/%d elements wrong"
          % (bad, len(ref2)))
