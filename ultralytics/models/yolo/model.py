# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from ultralytics.cfg import _handle_deprecation
from ultralytics.data.build import load_inference_source
from ultralytics.engine.model import Model
from ultralytics.models import yolo
from ultralytics.nn.autobackend import check_class_names
from ultralytics.nn.backends.base import BaseBackend
from ultralytics.nn.tasks import (
    ClassificationModel,
    DepthModel,
    DetectionModel,
    OBBModel,
    PoseModel,
    SegmentationModel,
    SemanticSegmentationModel,
    WorldModel,
    YOLOEModel,
    YOLOESegModel,
)


class YOLO(Model):
    """YOLO (You Only Look Once) object detection model.

    This class provides a unified interface for YOLO models, automatically switching to specialized model types
    (YOLOWorld, YOLOE or RTDETR) based on the loaded model, or on the filename for YAML builds. It supports various
    computer vision tasks including object detection, instance segmentation, semantic segmentation, depth estimation,
    classification, pose estimation, and oriented bounding box detection.

    Attributes:
        model: The loaded YOLO model instance.
        task: The task type (detect, segment, semantic, depth, classify, pose, obb).
        overrides: Configuration overrides for the model.

    Methods:
        __init__: Initialize a YOLO model with automatic type detection.
        task_map: Map tasks to their corresponding model, trainer, validator, and predictor classes.

    Examples:
        Load a pretrained YOLO26n detection model
        >>> model = YOLO("yolo26n.pt")

        Load a pretrained YOLO26n segmentation model
        >>> model = YOLO("yolo26n-seg.pt")

        Initialize from a YAML configuration
        >>> model = YOLO("yolo26n.yaml")
    """

    def __init__(self, model: str | Path | Model = "yolo26n.pt", task: str | None = None, verbose: bool = False):
        """Initialize a YOLO model.

        This constructor initializes a YOLO model, automatically switching to specialized model types (YOLOWorld,
        YOLOE or RTDETR) based on the loaded model, or on the filename for YAML builds.

        Args:
            model (str | Path | Model): Model name or path to model file, e.g. 'yolo26n.pt', 'yolo26n.yaml', or an
                already initialized Model instance.
            task (str, optional): YOLO task specification, e.g. 'detect', 'segment', 'semantic', 'depth', 'classify',
                'pose', 'obb'. Defaults to auto-detection based on model.
            verbose (bool): Display model info on load.
        """
        from ultralytics import RTDETR

        path, new_instance = Path(model if isinstance(model, (str, Path)) else ""), None
        yaml = path.suffix.lower() in {".yaml", ".yml"}
        if yaml and "-world" in path.stem:  # if YOLOWorld YAML
            new_instance = YOLOWorld(path, verbose=verbose)
        elif yaml and "yoloe" in path.stem:  # if YOLOE YAML
            new_instance = YOLOE(path, task=task, verbose=verbose)
        elif yaml and "rtdetr" in path.stem:  # if RT-DETR YAML
            new_instance = RTDETR(path)
        else:
            # Continue with default YOLO initialization
            super().__init__(model=model, task=task, verbose=verbose)
            head = self.model.model[-1]._get_name() if hasattr(self.model, "model") else ""
            if not head and isinstance(self.model, (str, Path)):  # an exported model keeps its head name in metadata
                head = BaseBackend.read_metadata(self.model).get("head", "")
            if "RTDETR" in head:  # if RTDETR head
                new_instance = RTDETR(self)
            elif isinstance(self.model, (WorldModel, YOLOEModel)):  # route checkpoints by model, not filename
                new_instance = (YOLOWorld if isinstance(self.model, WorldModel) else YOLOE)(self)
        if new_instance is not None:
            self.__class__ = type(new_instance)
            self.__dict__ = new_instance.__dict__

    @property
    def task_map(self) -> dict[str, dict[str, Any]]:
        """Map head to model, trainer, validator, and predictor classes."""
        return {
            "detect": {
                "model": DetectionModel,
                "trainer": yolo.detect.DetectionTrainer,
                "validator": yolo.detect.DetectionValidator,
                "predictor": yolo.detect.DetectionPredictor,
            },
            "segment": {
                "model": SegmentationModel,
                "trainer": yolo.segment.SegmentationTrainer,
                "validator": yolo.segment.SegmentationValidator,
                "predictor": yolo.segment.SegmentationPredictor,
            },
            "semantic": {
                "model": SemanticSegmentationModel,
                "trainer": yolo.semantic.SemanticSegmentationTrainer,
                "validator": yolo.semantic.SemanticSegmentationValidator,
                "predictor": yolo.semantic.SemanticSegmentationPredictor,
            },
            "depth": {
                "model": DepthModel,
                "trainer": yolo.depth.DepthTrainer,
                "validator": yolo.depth.DepthValidator,
                "predictor": yolo.depth.DepthPredictor,
            },
            "classify": {
                "model": ClassificationModel,
                "trainer": yolo.classify.ClassificationTrainer,
                "validator": yolo.classify.ClassificationValidator,
                "predictor": yolo.classify.ClassificationPredictor,
            },
            "pose": {
                "model": PoseModel,
                "trainer": yolo.pose.PoseTrainer,
                "validator": yolo.pose.PoseValidator,
                "predictor": yolo.pose.PosePredictor,
            },
            "obb": {
                "model": OBBModel,
                "trainer": yolo.obb.OBBTrainer,
                "validator": yolo.obb.OBBValidator,
                "predictor": yolo.obb.OBBPredictor,
            },
            "ocr": {
                "model": yolo.ocr.OCRModel,
                "predictor": yolo.ocr.OCRPredictor,
            },
            # Stereo 3D detection
            "s3d": {
                "model": yolo.s3d.Stereo3DDetModel,
                "trainer": yolo.s3d.Stereo3DDetTrainer,
                "validator": yolo.s3d.Stereo3DDetValidator,
                "predictor": yolo.s3d.Stereo3DDetPredictor,
            },
        }


class YOLOWorld(Model):
    """YOLO-World object detection model.

    YOLO-World is an open-vocabulary object detection model that can detect objects based on text descriptions without
    requiring training on specific classes. It extends the YOLO architecture to support real-time open-vocabulary
    detection.

    Attributes:
        model: The loaded YOLO-World model instance.
        task: Always set to 'detect' for object detection.
        overrides: Configuration overrides for the model.

    Methods:
        __init__: Initialize YOLOv8-World model with a pre-trained model file.
        task_map: Map tasks to their corresponding model, trainer, validator, and predictor classes.
        set_classes: Set the model's class names for detection.

    Examples:
        Load a YOLOv8-World model
        >>> model = YOLOWorld("yolov8s-world.pt")

        Set custom classes for detection
        >>> model.set_classes(["person", "car", "bicycle"])
    """

    def __init__(self, model: str | Path | Model = "yolov8s-world.pt", verbose: bool = False) -> None:
        """Initialize YOLOv8-World model with a pre-trained model file.

        Args:
            model (str | Path | Model): Path to a *.pt, *.yaml or exported model file, a Triton Server URL, or an
                already initialized Model instance.
            verbose (bool): If True, prints additional information during initialization.
        """
        super().__init__(model=model, task="detect", verbose=verbose)

    @property
    def task_map(self) -> dict[str, dict[str, Any]]:
        """Map head to model, trainer, validator, and predictor classes."""
        validator = yolo.detect.DetectionValidator if isinstance(self.model, str) else yolo.world.WorldValidator
        return {
            "detect": {
                "model": WorldModel,
                "validator": validator,
                "predictor": yolo.detect.DetectionPredictor,
                "trainer": yolo.world.WorldTrainer,
            }
        }

    def set_classes(self, classes: list[str]) -> None:
        """Set the model's class names for detection.

        Args:
            classes (list[str]): A list of categories, e.g. ["person"].
        """
        self.model.set_classes(classes)
        self.model.names = list(classes)

        self.predictor = None


class YOLOE(Model):
    """YOLOE object detection and segmentation model.

    YOLOE is an enhanced YOLO model that supports both object detection and instance segmentation tasks with improved
    performance and additional features like visual and text prompt embeddings.

    Attributes:
        model: The loaded YOLOE model instance.
        task: The task type (detect or segment).
        overrides: Configuration overrides for the model.

    Methods:
        __init__: Initialize YOLOE model with a pre-trained model file.
        task_map: Map tasks to their corresponding model, trainer, validator, and predictor classes.
        get_text_pe: Get text prompt embeddings for the given texts.
        get_visual_pe: Get visual prompt embeddings for the given image and visual features.
        set_vocab: Set vocabulary and class names for the YOLOE model.
        get_vocab: Get the vocabulary for the given class names, which become the model's classes as the head is fused.
        set_classes: Set the model's class names and embeddings for detection.
        save_prompt_embeddings: Save the current prompt embeddings and class names to an NPZ file.
        load_prompt_embeddings: Load prompt embeddings and class names from an NPZ file.
        val: Validate the model using text or visual prompts.
        predict: Run prediction on images, videos, directories, streams, etc.

    Examples:
        Load a YOLOE segmentation model
        >>> model = YOLOE("yoloe-11s-seg.pt")

        Predict with visual prompts, whose 'cls' holds one class index per box
        >>> prompts = {"bboxes": np.array([[10, 20, 100, 200]]), "cls": np.array([0])}
        >>> results = model.predict("image.jpg", visual_prompts=prompts)

        Re-parameterize into a prompt-free model, which no longer accepts prompts
        >>> names = ["person", "car", "dog"]
        >>> model.set_vocab(model.get_vocab(names), names)
    """

    def __init__(
        self, model: str | Path | Model = "yoloe-11s-seg.pt", task: str | None = None, verbose: bool = False
    ) -> None:
        """Initialize YOLOE model with a pre-trained model file.

        Args:
            model (str | Path | Model): Path to a *.pt, *.yaml or exported model file, a Triton Server URL, or an
                initialized Model.
            task (str, optional): Task type for the model. Auto-detected if None.
            verbose (bool): If True, prints additional information during initialization.
        """
        super().__init__(model=model, task=task, verbose=verbose)

    @property
    def task_map(self) -> dict[str, dict[str, Any]]:
        """Map head to model, trainer, validator, and predictor classes."""
        exported = isinstance(self.model, str)
        return {
            "detect": {
                "model": YOLOEModel,
                "validator": yolo.detect.DetectionValidator if exported else yolo.yoloe.YOLOEDetectValidator,
                "predictor": yolo.detect.DetectionPredictor,
                "trainer": yolo.yoloe.YOLOETrainer,
            },
            "segment": {
                "model": YOLOESegModel,
                "validator": yolo.segment.SegmentationValidator if exported else yolo.yoloe.YOLOESegValidator,
                "predictor": yolo.segment.SegmentationPredictor,
                "trainer": yolo.yoloe.YOLOESegTrainer,
            },
        }

    def get_text_pe(self, texts):
        """Get text prompt embeddings for the given texts.

        Args:
            texts (list[str]): Text prompts (e.g. class names) to embed.

        Returns:
            (torch.Tensor): Text prompt embeddings with shape (1, len(texts), embed_dim).
        """
        assert isinstance(self.model, YOLOEModel)
        return self.model.get_text_pe(texts)

    def get_visual_pe(self, img, visual):
        """Get visual prompt embeddings for the given image and visual features.

        This method extracts prompt embeddings from visual features based on the input image. It requires that the
        model is an instance of YOLOEModel.

        Args:
            img (torch.Tensor): Input image tensor.
            visual (torch.Tensor): Visual features extracted from the image.

        Returns:
            (torch.Tensor): Visual prompt embeddings.

        Examples:
            >>> model = YOLOE("yoloe-11s-seg.pt")
            >>> img = torch.rand(1, 3, 640, 640)
            >>> visual_features = torch.rand(1, 1, 80, 80)
            >>> pe = model.get_visual_pe(img, visual_features)
        """
        assert isinstance(self.model, YOLOEModel)
        return self.model.get_visual_pe(img, visual)

    def set_vocab(
        self, vocab: torch.nn.ModuleList, names: list[str], one2one_vocab: torch.nn.ModuleList | None = None
    ) -> None:
        """Re-parameterize the model into a prompt-free one over the given class names.

        The vocabulary is the fused classification layer `get_vocab` returns for the same names, not the names
        themselves. The model must be an instance of YOLOEModel.

        Args:
            vocab (torch.nn.ModuleList): One-to-many fused classification layers returned by `get_vocab` for `names`.
            names (list[str]): List of class names that the model can detect or classify.
            one2one_vocab (torch.nn.ModuleList | None): One-to-one fused classification layers. When provided, both
                heads are built and `nms` keeps selecting between them; otherwise only the current head is built.

        Raises:
            AssertionError: If the model is not an instance of YOLOEModel.

        Examples:
            >>> model = YOLOE("yoloe-11s-seg.pt")
            >>> names = ["person", "car", "dog"]
            >>> model.set_vocab(model.get_vocab(names), names)
        """
        assert isinstance(self.model, YOLOEModel)
        names = check_class_names(names)
        self.predictor = None  # the delegate destructively re-parameterizes the head
        self.model.set_vocab(vocab, names=names, one2one_vocab=one2one_vocab)

    def get_vocab(self, names):
        """Get the vocabulary for the given class names, which become the model's classes as the head is fused.

        Args:
            names (list[str]): Class names to build the vocabulary for.

        Returns:
            (torch.nn.ModuleList): Fused classification layers to pass to `set_vocab` with the same names.
        """
        assert isinstance(self.model, YOLOEModel)
        self.predictor = None  # the delegate destructively fuses the promptable head
        return self.model.get_vocab(names)

    def set_classes(self, classes: list[str], embeddings: torch.Tensor | None = None) -> None:
        """Set the model's class names and embeddings for detection.

        Args:
            classes (list[str]): A list of categories, e.g. ["person"].
            embeddings (torch.Tensor, optional): Embeddings corresponding to the classes.
        """
        # Verify no background class is present
        assert " " not in classes
        assert isinstance(self.model, YOLOEModel)
        names = list(self.model.names.values()) if isinstance(self.model.names, dict) else list(self.model.names)
        if embeddings is not None or names != list(classes):
            if embeddings is None:
                embeddings = self.get_text_pe(classes)  # generate text embeddings if not provided
            self.model.set_classes(classes, embeddings)
            self.predictor = None

    def _prompt_embedding_model(self) -> str:
        """Return the checkpoint identifier used to bind prompt embeddings to this model."""
        source = getattr(self.model, "pt_path", None) or self.ckpt_path
        source = source if isinstance(source, (str, Path)) else self.model.yaml["yaml_file"]
        model = Path(source).stem
        return model[:-4] if model.endswith("-seg") else model

    def save_prompt_embeddings(self, file: str | Path) -> Path:
        """Save the current prompt embeddings and class names to an NPZ file.

        Args:
            file (str | Path): Destination NPZ file path.

        Returns:
            (Path): Path to the saved NPZ file.

        Raises:
            ValueError: If prompt embeddings have not been set or are invalid.
        """
        assert isinstance(self.model, YOLOEModel)
        embeddings = getattr(self.model, "pe", None)
        if not isinstance(embeddings, torch.Tensor) or embeddings.ndim != 3 or embeddings.shape[0] != 1:
            raise ValueError("Prompt embeddings must be set before they can be saved.")
        names = list(self.model.names.values()) if isinstance(self.model.names, dict) else list(self.model.names)
        if embeddings.shape[1] != len(names) or not torch.isfinite(embeddings).all():
            raise ValueError("Prompt embeddings must be finite and match the number of class names.")

        file = Path(file)
        if file.suffix.lower() != ".npz":
            raise ValueError(f"Prompt embedding file must have an '.npz' suffix, not '{file.suffix}'.")
        with open(file, "wb") as f:  # pass file handle so NumPy does not append '.npz' to uppercase '.NPZ' paths
            np.savez_compressed(
                f,
                embeddings=embeddings.detach().cpu().float().numpy(),
                names=np.asarray(names, dtype=np.str_),
                model=np.asarray(self._prompt_embedding_model(), dtype=np.str_),
            )
        return file

    def load_prompt_embeddings(self, file: str | Path) -> None:
        """Load prompt embeddings and class names from a model-bound NPZ file.

        Args:
            file (str | Path): Source NPZ file path created by :meth:`save_prompt_embeddings`.

        Raises:
            ValueError: If the file is invalid or belongs to a different YOLOE architecture.
        """
        assert isinstance(self.model, YOLOEModel)
        with np.load(file, allow_pickle=False) as data:
            if set(data.files) != {"embeddings", "names", "model"}:
                raise ValueError("Prompt embedding file must contain 'embeddings', 'names', and 'model'.")
            embeddings, names, model = data["embeddings"], data["names"], data["model"]

        if model.ndim != 0 or model.dtype.kind != "U":
            raise ValueError("Prompt embedding model identifier must be a scalar string.")
        model_name = str(model.item())
        if model_name != self._prompt_embedding_model():
            raise ValueError(
                f"Prompt embeddings for model '{model_name}' cannot be loaded into '{self._prompt_embedding_model()}'."
            )
        if names.ndim != 1 or names.dtype.kind != "U":
            raise ValueError("Prompt embedding class names must be a one-dimensional string array.")
        if embeddings.dtype != np.float32 or embeddings.ndim != 3 or embeddings.shape[0] != 1:
            raise ValueError("Prompt embeddings must be a float32 array with shape (1, classes, dimensions).")
        if embeddings.shape[1] != len(names) or embeddings.shape[2] != self.model.model[-1].embed:
            raise ValueError("Prompt embedding shape does not match the class names or model embedding dimension.")
        if not np.isfinite(embeddings).all():
            raise ValueError("Prompt embeddings must contain only finite values.")
        self.set_classes(names.tolist(), torch.from_numpy(embeddings.copy()).to(next(self.model.parameters()).device))

    def val(
        self,
        validator=None,
        load_vp: bool = False,
        refer_data: str | None = None,
        **kwargs,
    ):
        """Validate the model using text or visual prompts.

        Args:
            validator (type, optional): Validator class to instantiate. If None, the task's default validator is used.
            load_vp (bool): Whether to load visual prompts. If False, text prompts are used. Native models only.
            refer_data (str, optional): Path to the reference data for visual prompts. Native models only.
            **kwargs (Any): Additional keyword arguments to override default settings.

        Returns:
            (DetMetrics | SegmentMetrics): Validation metrics computed by the validator.
        """
        if isinstance(self.model, str):  # exports have a fixed vocabulary and validate like any YOLO export
            return super().val(validator, **kwargs)
        custom = {"rect": not load_vp}  # method defaults
        if kwargs.get("data") is None:
            kwargs["data"] = self._val_data()
        args = {**self.overrides, **custom, **kwargs, "mode": "val"}  # highest priority args on the right

        validator = (validator or self._smart_load("validator"))(args=args, _callbacks=self.callbacks)
        validator(model=self.model, load_vp=load_vp, refer_data=refer_data)
        self.metrics = validator.metrics
        return validator.metrics

    def predict(
        self,
        source=None,
        stream: bool = False,
        visual_prompts: dict[str, np.ndarray | list[np.ndarray]] | None = None,
        refer_image=None,
        predictor: type | None = None,
        **kwargs,
    ):
        """Run prediction on images, videos, directories, streams, etc.

        Args:
            source (str | int | PIL.Image | np.ndarray, optional): Source for prediction. Accepts image paths, directory
                paths, URL/YouTube streams, PIL images, numpy arrays, or webcam indices.
            stream (bool): Whether to stream the prediction results. If True, results are yielded as a generator as they
                are computed.
            visual_prompts (dict[str, np.ndarray | list[np.ndarray]], optional): Dictionary containing visual prompts
                for the model. Must include 'bboxes' and 'cls' keys when non-empty, holding either flat arrays or one
                array per image for an explicit list, tuple, or 4-D tensor. They describe refer_image if given,
                else source.
            refer_image (str | PIL.Image | np.ndarray | torch.Tensor | list, optional): Reference image for visual
                prompts, or several that share class IDs, with each class averaged over the images that show it.
            predictor (type, optional): Visual-prompt predictor class. Defaults to the predictor matching the model
                task.
            **kwargs (Any): Additional keyword arguments passed to the predictor. Calls with `visual_prompts` default to
                `conf=0.05`.

        Returns:
            (list | generator): List of Results objects or generator of Results objects if stream=True.

        Examples:
            >>> model = YOLOE("yoloe-11s-seg.pt")
            >>> results = model.predict("path/to/image.jpg")
            >>> # With visual prompts, whose 'cls' holds one class index per box
            >>> prompts = {"bboxes": np.array([[10, 20, 100, 200]]), "cls": np.array([0])}
            >>> results = model.predict("path/to/image.jpg", visual_prompts=prompts)
        """
        if visual_prompts:
            kwargs.setdefault("conf", 0.05)
            assert not self.model.model[-1].is_fused, "Visual prompts need an unfused YOLOE model."
            assert "bboxes" in visual_prompts and "cls" in visual_prompts, (
                f"Expected 'bboxes' and 'cls' in visual prompts, but got {visual_prompts.keys()}"
            )
            bboxes, classes = visual_prompts["bboxes"], visual_prompts["cls"]
            assert all(hasattr(x, "__len__") and getattr(x, "ndim", 1) > 0 for x in (bboxes, classes)), (
                "Expected non-scalar 'bboxes' and 'cls' visual prompts"
            )
            assert len(bboxes) == len(classes) > 0, "Expected an equal, non-zero number of boxes and classes"
            nested = yolo.yoloe.YOLOEVPDetectPredictor.is_per_image(visual_prompts)  # one prompt array per image
            assert not isinstance(source, np.ndarray) or source.ndim != 4, "4-D NumPy sources are not supported"
            images = source if refer_image is None else refer_image  # images that the prompts describe
            images = images.split(1) if isinstance(images, torch.Tensor) and images.ndim == 4 else images
            assert not nested or (isinstance(images, (list, tuple)) and len(images) == len(bboxes)), (
                f"Expected a list of {len(bboxes)} images for {len(bboxes)} prompt arrays, or flat arrays for one image"
            )
            pairs = list(zip(bboxes, classes)) if nested else [(bboxes, classes)]
            assert all(
                getattr(b, "ndim", 2) == 2
                and (not nested or b.shape[1:] == (4,))
                and getattr(c, "ndim", 1) == 1
                and len(b) == len(c)
                and all(np.isscalar(x) and not isinstance(x, (str, bytes)) for x in c)
                for b, c in pairs
            ), "Expected non-string scalar class indices for each bounding box"
            assert all(len(c) for _, c in pairs), "Expected at least one class per image"
            overrides = {"verbose": refer_image is None, **self.overrides, **_handle_deprecation(kwargs), "batch": 1}
            predictor = predictor or (
                yolo.yoloe.YOLOEVPSegPredictor if self.model.task == "segment" else yolo.yoloe.YOLOEVPDetectPredictor
            )
            if refer_image is None and (
                isinstance(source, (str, int, Path)) or getattr(source, "mode", None) in {"video", "stream"}
            ):
                dataset = load_inference_source(source)
                if dataset.mode in {"video", "stream"}:
                    # NOTE: set the first frame as refer image for videos/streams inference
                    refer_image = next(iter(dataset))[1][0]
                    if dataset is not source and hasattr(dataset, "close"):  # prediction reuses a caller's loader
                        dataset.close()
            if refer_image is not None:
                vp = predictor(overrides=overrides, _callbacks=self.callbacks)
                vp.setup_model(model=self.model, verbose=vp.args.verbose)
                pe = {}  # embeddings of each class, summed over the images that show it
                for image, (b, c) in zip(images if nested else [refer_image], pairs):  # one by one to bound memory
                    vp.set_prompts({"bboxes": b, "cls": c})
                    for i, vpe in zip(np.unique(c), vp.get_vpe(image)[0]):
                        pe[i] = pe.get(i, 0) + vpe
                vp.set_prompts({"cls": list(pe)})  # name the classes of all images
                pe = torch.stack([pe[i] for i in sorted(pe)])[None]  # from one image, already unit length
                for model in (self.model, vp.model.model):  # the predictor below takes over the fused copy
                    model.set_classes(vp.model.names, torch.nn.functional.normalize(pe, dim=-1) if nested else pe)
                self.task = "segment" if isinstance(vp, yolo.segment.SegmentationPredictor) else "detect"
                current = self._smart_load("predictor")(overrides=overrides, _callbacks=self.callbacks)
                current.model, current.device, self.predictor = vp.model, vp.device, current  # publish when ready
            else:  # Model.predict owns the predictor, rebuilding it only when a setup arg changes
                kwargs.update(predictor=predictor, prompts=visual_prompts.copy())
        elif isinstance(self.predictor, yolo.yoloe.YOLOEVPDetectPredictor):
            self.predictor = None  # reset predictor if no visual prompts
        kwargs.setdefault("agnostic_nms", True)  # use agnostic nms for YOLOE predict default

        return super().predict(source, stream, **kwargs)
