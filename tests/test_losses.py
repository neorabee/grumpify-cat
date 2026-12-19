"""Check LSGAN, cycle and identity losses give exact expected values."""
from __future__ import annotations

import torch

from src.losses import cycle_loss, gan_loss, identity_loss


def main() -> None:
    """Verify exact zero/one loss values on trivial inputs."""
    pred = torch.ones(1, 1, 30, 30)
    real_loss = gan_loss(pred, True)
    fake_loss = gan_loss(pred, False)
    x = torch.randn(2, 3, 16, 16)
    cyc = cycle_loss(x, x)
    ident = identity_loss(x, x)
    print("gan real:", float(real_loss), "gan fake:", float(fake_loss))
    print("cycle x,x:", float(cyc), "identity x,x:", float(ident))
    assert float(real_loss) == 0.0
    assert float(fake_loss) == 1.0
    assert float(cyc) == 0.0
    assert float(ident) == 0.0
    print("loss checks passed")


if __name__ == "__main__":
    main()
