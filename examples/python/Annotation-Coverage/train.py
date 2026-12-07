# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

"""Compare stock YOLO26 training with annotation-coverage masking on a COCO128 split."""

import argparse
import csv
import os
import shutil
from pathlib import Path

import torch
from torch import nn

from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import ROOT, SETTINGS, YAML
from ultralytics.utils.loss import E2ELoss, v8DetectionLoss


class CoverageBCE(nn.BCEWithLogitsLoss):
    """Mask unknown negative targets while keeping assigned positives."""

    coverage = None

    def forward(self, logits, targets):
        """Return unreduced classification loss."""
        loss = super().forward(logits, targets)
        if self.coverage is None:
            return loss
        keep = self.coverage[:, None, :] | (targets > 0)
        return loss.masked_fill(~keep, 0)


class CoverageDetectionLoss(v8DetectionLoss):
    """Reuse stock assignment and box losses with coverage-aware classification."""

    def __init__(self, *args, **kwargs):
        """Install the unreduced classification loss."""
        super().__init__(*args, **kwargs)
        self.bce = CoverageBCE(reduction="none")

    def get_assigned_targets_and_loss(self, preds, batch, **assign_kwargs):
        """Scope coverage to the current batch, including when the loss raises."""
        self.bce.coverage = batch.get("class_coverage")
        try:
            return super().get_assigned_targets_and_loss(preds, batch, **assign_kwargs)
        finally:
            self.bce.coverage = None


class CoverageModel(DetectionModel):
    """Build the coverage-aware criterion for either detection head."""

    def init_criterion(self):
        """Use the same mask in both end-to-end branches."""
        if getattr(self.model[-1], "one2one_cv2", None) is not None:
            return E2ELoss(self, CoverageDetectionLoss)
        return CoverageDetectionLoss(self)


class CoverageTrainer(DetectionTrainer):
    """Add image-level annotation coverage after normal detection preprocessing."""

    uncovered = frozenset()
    withheld_class = 0

    def get_model(self, cfg=None, weights=None, verbose=True):
        """Load the custom model using the dataset's class names."""
        model = self.set_model_names_for_load(
            CoverageModel(cfg, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose)
        )
        if weights:
            model.load(weights)
        return model

    def preprocess_batch(self, batch):
        """Mark the withheld class as uncovered for the selected training images."""
        batch = super().preprocess_batch(batch)
        covered = torch.ones((len(batch["im_file"]), self.data["nc"]), device=self.device, dtype=torch.bool)
        covered[:, self.withheld_class] = torch.tensor(
            [Path(path).name not in self.uncovered for path in batch["im_file"]], device=self.device
        )
        batch["class_coverage"] = covered
        return batch


def prepare_split(source, destination):
    """Hold out every fifth image in each stratum and withhold person labels on alternating train positives."""
    config = YAML.load(ROOT / "cfg/datasets/coco128.yaml")
    images = source / "images/train2017"
    labels = source / "labels/train2017"
    groups = {False: [], True: []}
    for image in sorted(images.glob("*.jpg")):
        label = labels / image.with_suffix(".txt").name
        rows = label.read_text().splitlines() if label.exists() else []
        rows = [row for row in rows if row.strip()]
        people = [row for row in rows if row.split()[0] == "0"]
        groups[bool(people)].append((image, rows))
    if len(groups[True]) < 5 or not groups[False]:
        raise ValueError(f"Expected the COCO128 archive extracted under {source}")

    destination.mkdir(parents=True, exist_ok=False)
    uncovered = set()
    for has_person, group in groups.items():
        for index, (image, rows) in enumerate(group):
            split = "val" if index % 5 == 0 else "train"
            if split == "train" and has_person and index % 2 == 1:
                uncovered.add(image.name)
                rows = [row for row in rows if row.split()[0] != "0"]
            image_dir, label_dir = (destination / kind / split for kind in ("images", "labels"))
            image_dir.mkdir(parents=True, exist_ok=True)
            label_dir.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(image, image_dir / image.name)
            (label_dir / image.with_suffix(".txt").name).write_text("\n".join(rows))
    (destination / "uncovered.txt").write_text("\n".join(sorted(uncovered)) + "\n")
    data = destination / "data.yaml"
    YAML.save(data, {"path": str(destination), "train": "images/train", "val": "images/val", "names": config["names"]})
    return data, uncovered


def main():
    """Train both variants and report class-level validation metrics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Extracted COCO128 directory")
    parser.add_argument("output", type=Path, help="New directory for the generated split and runs")
    parser.add_argument("--model", default="yolo26n.pt", help="Weights or model YAML shared by both variants")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--device", default="cpu", help="Single CPU or GPU device")
    args = parser.parse_args()
    if "," in args.device:
        parser.error("--device must select one device")
    if os.getenv("ULTRALYTICS_API_KEY") or SETTINGS.get("api_key"):
        parser.error("Use a fresh YOLO_CONFIG_DIR and unset ULTRALYTICS_API_KEY to keep benchmark output local")
    output = args.output.resolve()
    data, CoverageTrainer.uncovered = prepare_split(args.source, output / "dataset")
    common = {
        "data": str(data),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "device": args.device,
        "seed": 42,
        "deterministic": True,
        "batch": 8,
        "workers": 0,
        "mosaic": 0,
        "mixup": 0,
        "cutmix": 0,
        "copy_paste": 0,
        "close_mosaic": 0,
        "amp": False,
        "project": str(output),
        "plots": False,
    }
    with (output / "per_class.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("variant", "class", "precision", "recall", "AP50", "AP50-95"))
        for name, trainer in (("stock", DetectionTrainer), ("masked", CoverageTrainer)):
            detector = YOLO(args.model)
            detector.train(trainer=trainer, name=name, **common)
            metrics = detector.val(
                data=str(data),
                device=args.device,
                imgsz=args.imgsz,
                batch=8,
                workers=0,
                plots=False,
                project=str(output),
                name=f"{name}-val",
            )
            for index, class_id in enumerate(metrics.ap_class_index):
                writer.writerow((name, metrics.names[int(class_id)], *metrics.box.class_result(index)))


if __name__ == "__main__":
    main()
