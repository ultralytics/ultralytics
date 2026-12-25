# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch

from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils import LOGGER, ops
from ultralytics.utils.metrics import OBBMetrics
from ultralytics.utils.nms import nms_boxes


class OBBValidator(DetectionValidator):
    """A class extending the DetectionValidator class for validation based on an Oriented Bounding Box (OBB) model.

    This validator specializes in evaluating models that predict rotated bounding boxes, commonly used for aerial and
    satellite imagery where objects can appear at various orientations.

    Attributes:
        args (dict): Configuration arguments for the validator.
        metrics (OBBMetrics): Metrics object for evaluating OBB model performance.
        is_dota (bool): Flag indicating whether the validation dataset is in DOTA format.

    Methods:
        init_metrics: Initialize evaluation metrics for YOLO.
        postprocess: Postprocess OBB predictions by concatenating angles to bounding boxes.
        _prepare_batch: Prepare batch data for OBB validation.
        plot_predictions: Plot predicted bounding boxes on input images.
        pred_to_json: Serialize YOLO predictions to COCO json format.
        save_one_txt: Save YOLO detections to a txt file in normalized coordinates.
        scale_preds: Scale predictions to the original image size.
        eval_json: Evaluate YOLO output in JSON format and return performance statistics.

    Examples:
        >>> from ultralytics.models.yolo.obb import OBBValidator
        >>> args = dict(model="yolo26n-obb.pt", data="dota8.yaml")
        >>> validator = OBBValidator(args=args)
        >>> validator(model=args["model"])
    """

    task = "obb"
    metrics_cls = OBBMetrics

    def init_metrics(self, model: torch.nn.Module) -> None:
        """Initialize evaluation metrics for YOLO obb validation.

        Args:
            model (torch.nn.Module): Model to validate.
        """
        super().init_metrics(model)
        val = self.data.get(self.args.split, "")  # validation path
        self.is_dota = isinstance(val, str) and "DOTA" in val  # check if dataset is DOTA format
        self.confusion_matrix.task = "obb"  # set confusion matrix task to 'obb'

    def postprocess(self, preds: torch.Tensor) -> list[dict[str, torch.Tensor]]:
        """Postprocess OBB predictions.

        Args:
            preds (torch.Tensor): Raw predictions from the model.

        Returns:
            (list[dict[str, torch.Tensor]]): Processed predictions with angle information concatenated to bboxes.
        """
        preds = super().postprocess(preds)
        for pred in preds:
            pred["bboxes"] = torch.cat([pred["bboxes"], pred.pop("extra")], dim=-1)  # concatenate angle
        return preds

    def _prepare_batch(self, batch: dict[str, Any]) -> Iterator[dict[str, Any]]:
        """Prepare each image's annotations for OBB validation, scaling rotated boxes to model input pixels.

        Args:
            batch (dict[str, Any]): Batch data containing images and annotations, with `bboxes` in normalized xywhr.

        Returns:
            (Iterator[dict[str, Any]]): Prepared annotations of each image in the batch.
        """
        h, w = batch["img"].shape[2:]
        return super()._prepare_batch(batch, bboxes=batch["bboxes"] * batch["bboxes"].new_tensor((w, h, w, h, 1)))

    def pred_to_json(self, predn: dict[str, torch.Tensor], pbatch: dict[str, Any]) -> None:
        """Convert YOLO predictions to COCO JSON format with rotated bounding box information.

        Args:
            predn (dict[str, torch.Tensor]): Prediction dictionary containing 'bboxes', 'conf', and 'cls' keys with
                bounding box coordinates, confidence scores, and class predictions.
            pbatch (dict[str, Any]): Batch dictionary containing 'imgsz', 'ori_shape', 'ratio_pad', and 'im_file'.

        Notes:
            This method processes rotated bounding box predictions and converts them to both rbox format
            (x, y, w, h, angle) and polygon format (x1, y1, x2, y2, x3, y3, x4, y4) before adding them
            to the JSON dictionary.
        """
        path = Path(pbatch["im_file"])
        stem = path.stem
        image_id = int(stem) if stem.isnumeric() else stem
        rbox = predn["bboxes"]
        poly = ops.xywhr2xyxyxyxy(rbox).view(-1, 8)
        for r, b, s, c in zip(rbox.tolist(), poly.tolist(), predn["conf"].tolist(), predn["cls"].tolist()):
            self.jdict.append(
                {
                    "image_id": image_id,
                    "file_name": path.name,
                    "category_id": self.class_map[int(c)],
                    "score": round(s, 5),
                    "rbox": [round(x, 3) for x in r],
                    "poly": [round(x, 3) for x in b],
                }
            )

    def eval_json(self, stats: dict[str, Any]) -> dict[str, Any]:
        """Evaluate YOLO output in JSON format and save predictions in DOTA format.

        Args:
            stats (dict[str, Any]): Performance statistics dictionary.

        Returns:
            (dict[str, Any]): Updated performance statistics.
        """
        if self.args.save_json and self.is_dota and len(self.jdict):
            import re
            from collections import defaultdict

            for f in self.save_dir.glob("predictions*_txt/Task1_*.txt"):  # appended below, drop a previous run's
                f.unlink()
            pred_txt = self.save_dir / "predictions_txt"  # predictions
            pred_txt.mkdir(parents=True, exist_ok=True)
            lines = defaultdict(list)  # (folder, class name) -> Task1 lines, each file written once below
            # Save split results
            LOGGER.info(f"Saving predictions with DOTA format to {pred_txt}...")
            for d in self.jdict:
                classname = self.names[d["category_id"] - 1].replace(" ", "-")
                p = " ".join(map(str, d["poly"]))
                lines[pred_txt, classname].append(f"{d['image_id']} {d['score']} {p}\n")
            # Save merged results, this could result slightly lower map than using official merging script,
            # because of the probiou calculation.
            pred_merged_txt = self.save_dir / "predictions_merged_txt"  # predictions
            pred_merged_txt.mkdir(parents=True, exist_ok=True)
            merged_results = defaultdict(list)
            LOGGER.info(f"Saving merged predictions with DOTA format to {pred_merged_txt}...")
            pattern = re.compile(r"\d+___\d+")
            for d in self.jdict:
                image_id = str(d["image_id"])
                tile = pattern.search(image_id)
                image_id = image_id.split("__", 1)[0] if tile else image_id
                x, y = map(int, tile[0].split("___")) if tile else (0, 0)  # untiled images have no offset
                r = d["rbox"]
                merged_results[image_id].append([r[0] + x, r[1] + y, *r[2:], d["score"], d["category_id"] - 1])
            for image_id, bbox in merged_results.items():
                bbox = torch.tensor(bbox)
                max_wh = (bbox[:, :2].clamp(min=0) + bbox[:, 2:4]).max().item() * 2
                c = bbox[:, 6:7] * max_wh  # classes
                scores = bbox[:, 5]  # scores
                b = bbox[:, :5].clone()
                b[:, :2].add_(c)
                # 0.3 could get results close to the ones from official merging script, even slightly better.
                i = nms_boxes(b, scores, 0.3, rotated=True)
                bbox = bbox[i]

                b = ops.xywhr2xyxyxyxy(bbox[:, :5]).view(-1, 8)
                for x in torch.cat([b, bbox[:, 5:7]], dim=-1).tolist():
                    classname = self.names[int(x[-1])].replace(" ", "-")
                    p = " ".join([str(round(i, 3)) for i in x[:-2]])  # poly
                    lines[pred_merged_txt, classname].append(f"{image_id} {round(x[-2], 3)} {p}\n")
            for (folder, classname), file_lines in lines.items():
                with open(folder / f"Task1_{classname}.txt", "a", encoding="utf-8") as f:
                    f.writelines(file_lines)

        return stats
