#!/usr/bin/env python3
"""BUGS.md A4 — xFormers unbind/stack_or_none negative-dim bug (xformers#1417).

xformers/ops/unbind.py guards `dim > ndim` but never normalizes negative dims:
  (a) backward of unbind(x, -1) on a 1-D tensor raises IndexError
      (torch.unbind works);
  (b) stack_or_none(views, -1) returns the wrong shape ([3,2] vs [2,3]);
  (c) get_stack_strides accepts non-stackable column-slice views at dim=-1
      and returns scrambled strides -> silent wrong values vs torch.stack.

CPU-only (runs on any device). Uses the VENDORED audited copy (xformers
@a2944949717bcc6831d853f072f3be4276790a09): vendor/xformers/ops/{unbind,common}.py.
Markers: [REPRODUCED] / [NOT OBSERVED].
"""
import pathlib
import sys
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "vendor"))          # exact audited xformers files
from xformers.ops.unbind import unbind, stack_or_none, get_stack_strides  # noqa: E402

def main() -> int:
    reproduced = 0

    # (a) backward IndexError (upstream #419 repro style, CPU)
    try:
        x = torch.ones(2, requires_grad=True)
        sum(unbind(x, -1)).backward()
        got = x.grad
        ok = got is not None and torch.equal(got, torch.ones(2))
        print(f"[{'NOT OBSERVED' if ok else 'CHECK'}] A4a unbind(-1) backward: "
              f"grad={got} (torch.unbind-compatible expected [1,1])")
    except IndexError as e:
        reproduced += 1
        print(f"[REPRODUCED] A4a unbind(-1) backward: IndexError: {e}")

    # (b) stack_or_none wrong shape (upstream #1417 repro)
    views = torch.arange(4.0).unfold(0, 3, 1).unbind(-1)
    got_shape = tuple(stack_or_none(views, -1).shape)
    want_shape = tuple(torch.stack(views, -1).shape)
    bug_b = got_shape != want_shape
    reproduced += bug_b
    print(f"[{'REPRODUCED' if bug_b else 'NOT OBSERVED'}] A4b stack_or_none(dim=-1): "
          f"got shape {got_shape}, torch.stack gives {want_shape}")

    # (c) silent wrong values: column slices are not a stack -> correct answer is
    # None (or values equal to torch.stack); audited code returns scrambled strides
    A = torch.arange(24.0).reshape(4, 6)
    cols = [A[:, 0:2], A[:, 1:3]]
    strides = get_stack_strides(cols, -1)
    expected_stack = torch.stack(cols, -1)
    if strides is None:
        print("[NOT OBSERVED] A4c get_stack_strides(dim=-1): correctly returned None")
    else:
        as_strided = cols[0].as_strided((4, 2, 2), strides)
        wrong = not torch.equal(as_strided, expected_stack)
        reproduced += wrong
        nwrong = (as_strided != expected_stack).sum().item()
        print(f"[{'REPRODUCED' if wrong else 'NOT OBSERVED'}] A4c get_stack_strides(dim=-1): "
              f"returned {strides}, as_strided differs from torch.stack in "
              f"{nwrong}/{expected_stack.numel()} elements")

    print(f"-> A4: {reproduced}/3 reproduced")
    return reproduced

if __name__ == "__main__":
    sys.exit(main())
