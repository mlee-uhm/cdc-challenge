"""Validation callback for the CDC pooled-F1 competition metric."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from pytorch_lightning import Callback

from fishdet.metrics.competition import IOU_THRESHOLDS, iou_matrix, match_counts


class CompetitionMetricCallback(Callback):
    """Select a score threshold and checkpoint by pooled competition F1."""

    def __init__(
        self,
        confidence_thresholds: tuple[float, ...] | None = None,
        *,
        save_checkpoint: bool = True,
        report_path: Path | None = None,
        selection_description: str = (
            "competition score; confidence optimized on internal validation"
        ),
    ):
        self.confidence_thresholds = confidence_thresholds or tuple(
            round(value, 2) for value in np.arange(0.05, 1.0, 0.05)
        )
        self.best_score = -1.0
        self.best_epoch = -1
        self.best_confidence_threshold = 0.25
        self._totals: np.ndarray | None = None
        self.save_checkpoint = save_checkpoint
        self.report_path = report_path
        self.selection_description = selection_description
        self._image_count = 0

    def on_validation_epoch_start(self, trainer, pl_module) -> None:
        self._totals = np.zeros(
            (len(self.confidence_thresholds), len(IOU_THRESHOLDS), 3), dtype=np.int64
        )
        self._image_count = 0

    @staticmethod
    def _cpu(value) -> np.ndarray:
        if isinstance(value, torch.Tensor):
            value = value.detach()
            if value.is_floating_point():
                # NumPy has no bfloat16; mixed-precision outputs may be bf16/fp16.
                value = value.float()
            value = value.cpu().numpy()
        return np.asarray(value)

    def on_validation_batch_end(
        self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0
    ) -> None:
        if not outputs or dataloader_idx != 0:
            return
        results, targets = outputs["results"], outputs["targets"]
        if len(results) != len(targets):
            raise ValueError("RF-DETR validation results and targets have different lengths")
        self._image_count += len(results)

        for result, target in zip(results, targets):
            pred_boxes = self._cpu(result["boxes"]).reshape(-1, 4).astype(np.float64)
            scores = self._cpu(result["scores"]).reshape(-1).astype(np.float64)
            boxes = self._cpu(target["boxes"]).reshape(-1, 4).astype(np.float64)
            size = self._cpu(target["orig_size"]).reshape(-1).astype(np.float64)
            height, width = size[:2]

            # RF-DETR validation targets use normalized COCO cx, cy, w, h;
            # postprocessed predictions use pixel xyxy coordinates.
            centers = boxes[:, :2]
            half_sizes = boxes[:, 2:] / 2.0
            gt_boxes = np.concatenate((centers - half_sizes, centers + half_sizes), axis=1)
            gt_boxes *= np.asarray([width, height, width, height])
            ious = iou_matrix(gt_boxes, pred_boxes)

            for conf_index, confidence in enumerate(self.confidence_thresholds):
                keep = scores >= confidence
                filtered_ious = ious[:, keep]
                n_pred = int(keep.sum())
                for iou_index, iou_threshold in enumerate(IOU_THRESHOLDS):
                    tp, fp, fn = match_counts(filtered_ious, iou_threshold)
                    self._totals[conf_index, iou_index] += (tp, fp, fn)

    def on_validation_epoch_end(self, trainer, pl_module) -> None:
        if self._totals is None:
            return
        totals = torch.as_tensor(self._totals, dtype=torch.long, device=pl_module.device)
        if trainer.world_size > 1:
            totals = trainer.strategy.reduce(totals, reduce_op="sum")
        totals = totals.cpu().numpy()

        scores = []
        f1_by_confidence = []
        for conf_index in range(len(self.confidence_thresholds)):
            per_iou = []
            for tp, fp, fn in totals[conf_index]:
                denominator = 2 * tp + fp + fn
                per_iou.append(float(2 * tp / denominator) if denominator else 0.0)
            scores.append(float(np.mean(per_iou)))
            f1_by_confidence.append(per_iou)

        max_score = max(scores)
        tied = [index for index, value in enumerate(scores) if np.isclose(value, max_score)]
        best_index = max(tied, key=lambda index: self.confidence_thresholds[index])
        score = scores[best_index]
        best_per_iou = f1_by_confidence[best_index]
        confidence = self.confidence_thresholds[best_index]
        score_tensor = torch.tensor(score, dtype=torch.float32, device=pl_module.device)
        pl_module.log("val/cdc_score", score_tensor, prog_bar=True, logger=True, sync_dist=False)
        pl_module.log(
            "val/cdc_confidence_threshold",
            torch.tensor(confidence, dtype=torch.float32, device=pl_module.device),
            logger=True,
            sync_dist=False,
        )

        if trainer.is_global_zero:
            output_dir = Path(pl_module.train_config.output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            current = {
                "epoch": int(trainer.current_epoch),
                "score": score,
                "confidence_threshold": confidence,
                "f1_by_iou": {
                    f"{iou:.2f}": float(value)
                    for iou, value in zip(IOU_THRESHOLDS, best_per_iou)
                },
                "images": self._image_count,
                "selection": self.selection_description,
            }
            report_path = self.report_path or output_dir / "competition_validation.json"
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(json.dumps(current, indent=2) + "\n")
            if score > self.best_score:
                self.best_score = score
                self.best_epoch = int(trainer.current_epoch)
                self.best_confidence_threshold = confidence
                if self.save_checkpoint:
                    trainer.save_checkpoint(str(output_dir / "checkpoint_best_competition.ckpt"))
                    (output_dir / "competition_best.json").write_text(
                        json.dumps({**current, "best_epoch": self.best_epoch}, indent=2) + "\n"
                    )
