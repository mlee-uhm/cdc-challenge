"""Small trainable convolutional image downsampler for RF-DETR experiments."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class ConvDownsampler(nn.Module):
    """Learn a channel-mixing, stride-2 reduction from 1408 to 704 pixels."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 3, kernel_size=4, stride=2, padding=1, bias=True)
        with torch.no_grad():
            self.conv.weight.zero_()
            self.conv.bias.zero_()
            # Start as a per-channel 2x2 average-pool downsampler, then let the
            # detection loss learn spatial filtering and cross-channel mixing.
            for channel in range(3):
                self.conv.weight[channel, channel, 1:3, 1:3] = 0.25

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        result = self.conv(images)
        if result.shape[-2:] != (704, 704):
            raise ValueError(
                "ConvDownsampler expects 1408x1408 images and must output 704x704; "
                f"received {tuple(images.shape[-2:])} -> {tuple(result.shape[-2:])}."
            )
        return result


class TwoLayerConvDownsampler(nn.Module):
    """Learn a residual 1408-to-704 image transform with a two-conv branch.

    The output starts exactly as 2x2 average-pooled RGB. A zero-initialized
    final convolution lets training learn a correction without replacing the
    pretrained detector's natural-image input distribution at initialization.
    """

    def __init__(self, hidden_channels: int = 16) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, hidden_channels, kernel_size=3, stride=2, padding=1)
        self.activation = nn.GELU()
        self.conv2 = nn.Conv2d(hidden_channels, 3, kernel_size=3, stride=1, padding=1)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.shape[-2:] != (1408, 1408):
            raise ValueError(
                "TwoLayerConvDownsampler expects 1408x1408 images; "
                f"received {tuple(images.shape[-2:])}."
            )
        base = F.avg_pool2d(images, kernel_size=2, stride=2)
        correction = self.conv2(self.activation(self.conv1(images)))
        result = base + correction
        if result.shape[-2:] != (704, 704):
            raise RuntimeError(f"Expected 704x704 output, received {tuple(result.shape[-2:])}.")
        return result
