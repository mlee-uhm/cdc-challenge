"""RF-DETR Large construction and checkpoint loading."""

from pathlib import Path

import rfdetr


def create_model(gradient_checkpointing: bool = False):
    return rfdetr.RFDETRLarge(gradient_checkpointing=gradient_checkpointing)


def load_checkpoint(checkpoint: str | Path):
    checkpoint = str(Path(checkpoint).expanduser().resolve())
    if hasattr(rfdetr, "RFDETR") and hasattr(rfdetr.RFDETR, "from_checkpoint"):
        return rfdetr.RFDETR.from_checkpoint(checkpoint)
    return rfdetr.RFDETRLarge(pretrain_weights=checkpoint)
