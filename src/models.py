"""CycleGAN networks: ResNet generator and PatchGAN discriminator."""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as grad_checkpoint


class ResBlock(nn.Module):
    """Residual block preserving shape CxHxW with values in R."""

    def __init__(self, c: int, use_checkpoint: bool = False) -> None:
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1), nn.Conv2d(c, c, 3), nn.InstanceNorm2d(c), nn.ReLU(True),
            nn.ReflectionPad2d(1), nn.Conv2d(c, c, 3), nn.InstanceNorm2d(c))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return x + block(x), same shape as x."""
        if self.use_checkpoint and self.training and torch.is_grad_enabled():
            return x + grad_checkpoint(self.block, x, use_reentrant=False)
        return x + self.block(x)


class ResnetGenerator(nn.Module):
    """ResNet generator mapping 3xHxW in [-1,1] to 3xHxW in [-1,1]."""

    def __init__(self, n_blocks: int = 9, ngf: int = 64, use_checkpoint: bool = False) -> None:
        super().__init__()
        layers = [nn.ReflectionPad2d(3), nn.Conv2d(3, ngf, 7), nn.InstanceNorm2d(ngf), nn.ReLU(True),
                  nn.Conv2d(ngf, ngf * 2, 3, 2, 1), nn.InstanceNorm2d(ngf * 2), nn.ReLU(True),
                  nn.Conv2d(ngf * 2, ngf * 4, 3, 2, 1), nn.InstanceNorm2d(ngf * 4), nn.ReLU(True)]
        layers += [ResBlock(ngf * 4, use_checkpoint=use_checkpoint) for _ in range(n_blocks)]
        layers += [nn.Upsample(scale_factor=2, mode='nearest'), nn.Conv2d(ngf * 4, ngf * 2, 3, 1, 1),
                   nn.InstanceNorm2d(ngf * 2), nn.ReLU(True),
                   nn.Upsample(scale_factor=2, mode='nearest'), nn.Conv2d(ngf * 2, ngf, 3, 1, 1),
                   nn.InstanceNorm2d(ngf), nn.ReLU(True),
                   nn.ReflectionPad2d(3), nn.Conv2d(ngf, 3, 7), nn.Tanh()]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return generated image in [-1,1] with the same shape as x."""
        return self.net(x)


class PatchDiscriminator(nn.Module):
    """70x70 PatchGAN: 3x256x256 in R -> (B,1,30,30) patch logits."""

    def __init__(self, ndf: int = 64) -> None:
        super().__init__()

        def block(i: int, o: int, stride: int) -> list[nn.Module]:
            return [nn.Conv2d(i, o, 4, stride, 1), nn.InstanceNorm2d(o), nn.LeakyReLU(0.2, True)]

        self.net = nn.Sequential(
            nn.Conv2d(3, ndf, 4, 2, 1), nn.LeakyReLU(0.2, True),
            *block(ndf, ndf * 2, 2), *block(ndf * 2, ndf * 4, 2), *block(ndf * 4, ndf * 8, 1),
            nn.Conv2d(ndf * 8, 1, 4, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return patch logits of shape (B, 1, H/8-2, W/8-2)."""
        return self.net(x)


def init_weights(m: nn.Module) -> None:
    """Initialise Conv2d weights with N(0, 0.02) and zero biases."""
    if isinstance(m, nn.Conv2d):
        nn.init.normal_(m.weight, 0.0, 0.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)


def build_models(
    device: torch.device | str, n_blocks: int = 9, ngf: int = 64, use_checkpoint: bool = False
) -> tuple[nn.Module, nn.Module, nn.Module, nn.Module]:
    """Return initialised (G_AB, G_BA, D_A, D_B) with n_blocks ResBlocks on device."""
    g_ab = ResnetGenerator(n_blocks=n_blocks, ngf=ngf, use_checkpoint=use_checkpoint).apply(init_weights).to(device)
    g_ba = ResnetGenerator(n_blocks=n_blocks, ngf=ngf, use_checkpoint=use_checkpoint).apply(init_weights).to(device)
    d_a = PatchDiscriminator().apply(init_weights).to(device)
    d_b = PatchDiscriminator().apply(init_weights).to(device)
    return g_ab, g_ba, d_a, d_b
