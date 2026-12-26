# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import torch

from ultralytics.data.utils import check_det_dataset
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils.torch_utils import select_device, smart_inference_mode


class WorldValidator(DetectionValidator):
    """A validator for YOLO-World models that sets dataset class names before validation.

    Open-vocabulary YOLO-World models default to 80 COCO classes, so validating on a dataset with different classes
    (e.g. LVIS) fails or yields zero metrics. This validator generates text embeddings for the dataset's class names so
    standalone `model.val()` works. During training, classes are set via the `on_pretrain_routine_end` callback instead.
    """

    @smart_inference_mode(False)
    def get_model(self, model=None, trainer=None):
        """Prepare a YOLO-World model with dataset class embeddings for standalone validation."""
        model = super().get_model(model, trainer)
        if trainer is None:  # standalone val; training sets classes via on_pretrain_routine_end callback
            self.device = select_device(self.args.device, verbose=False)
            if not isinstance(model, torch.nn.Module):
                from ultralytics.nn.tasks import load_checkpoint

                model = load_checkpoint(model or self.args.model, device=self.device)[0]
            model.eval().to(self.device)
            names = [
                name.split("/", 1)[0]
                for name in check_det_dataset(self.args.data, split=self.args.split)["names"].values()
            ]
            current = model.names.values() if isinstance(model.names, dict) else model.names  # names may be a list
            if list(current) != names:  # regenerate prompts only if class order differs from dataset
                model.set_classes(names)
                model.names = dict(enumerate(names))  # set_classes updates embeddings/nc but not names
        return model
