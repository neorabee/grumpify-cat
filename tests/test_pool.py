"""Check ImagePool shapes and history mixing."""
from __future__ import annotations

import torch

from src.utils import ImagePool, set_seed


def main() -> None:
    """Pass 100 batches through size-5 pool; assert shapes and older values appear."""
    set_seed(42)
    pool = ImagePool(5)
    saw_older = False
    for i in range(100):
        inp = torch.full((2, 3, 8, 8), float(i))
        out = pool.query(inp)
        assert out.shape == inp.shape, (out.shape, inp.shape)
        assert float(out.max()) <= float(i)
        if bool((out < i).any()):
            saw_older = True
    print("saw older values in pooled output:", saw_older)
    assert saw_older, "pool never returned an older stored image"

    x = torch.randn(2, 3, 8, 8)
    same = ImagePool(0).query(x)
    assert same.shape == x.shape and torch.equal(same, x)
    print("ImagePool checks passed")


if __name__ == "__main__":
    main()
