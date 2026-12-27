# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import math
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

from ultralytics.utils import LOGGER

from .base import BaseBackend


class HailoBackend(BaseBackend):
    """HailoRT inference backend for Ultralytics Hailo HEF models."""

    def load_model(self, weight: str | Path) -> None:
        """Load a Hailo export directory and its Ultralytics metadata.

        Args:
            weight (str | Path): Path to the Hailo model directory containing the .hef file.

        Raises:
            ImportError: If HailoRT (`hailo_platform`) is not installed.
            FileNotFoundError: If no .hef file is found in the given directory.
            ValueError: If the model task is not supported by the Hailo backend.
        """
        try:
            from hailo_platform import (
                HEF,
                ConfigureParams,
                FormatType,
                HailoStreamInterface,
                InferVStreams,
                InputVStreamParams,
                OutputVStreamParams,
                VDevice,
            )
        except ImportError as e:
            raise ImportError(
                "Hailo inference requires HailoRT. "
                "See https://docs.ultralytics.com/integrations/hailo#run-inference-on-hailo-hardware"
            ) from e

        w = Path(weight)
        hef_file = next(w.rglob("*.hef"), None)
        if hef_file is None or not hef_file.is_file():
            raise FileNotFoundError(f"No .hef file found in: {w}")

        LOGGER.info(f"Loading {hef_file} for Hailo inference...")
        self.apply_metadata(self.read_metadata(hef_file))
        if self.task and self.task not in {"detect", "segment", "semantic", "depth", "classify", "pose", "obb"}:
            raise ValueError(
                f"Hailo inference only supports detect, segment, semantic, depth, classify, pose, and obb tasks, "
                f"not task='{self.task}'."
            )

        self.hef = HEF(str(hef_file))
        self.input_info = self.hef.get_input_vstream_infos()[0]
        self.output_infos = self.hef.get_output_vstream_infos()
        
        arch = str(self.metadata.get("hailo_arch", "")).lower()
        self._use_infer_model = arch in {"hailo10h", "hailo15h", "hailo15l"}        
        
        with ExitStack() as stack:
            target = stack.enter_context(VDevice())
            if self._use_infer_model:
                im_api = target.create_infer_model(str(hef_file))
                im_api.set_batch_size(1)
                im_api.input().set_format_type(FormatType.UINT8)
                for out_node in im_api.outputs:
                    out_node.set_format_type(FormatType.FLOAT32)
                self.model = stack.enter_context(im_api.configure())
            else:
                configure_params = ConfigureParams.create_from_hef(self.hef, interface=HailoStreamInterface.PCIe)
                network_group = target.configure(self.hef, configure_params)[0]
                stack.enter_context(network_group.activate(network_group.create_params()))
                input_params = InputVStreamParams.make(network_group, format_type=FormatType.UINT8)
                output_params = OutputVStreamParams.make(network_group, format_type=FormatType.FLOAT32)
                self.model = stack.enter_context(InferVStreams(network_group, input_params, output_params))
            self._stack = stack.pop_all()
        self._anchors = None
        if self.task in {"segment", "pose", "obb"}:
            from ultralytics.nn.modules import DFL

            self._dfl = DFL()
        self.end2end = self.end2end or self.metadata.get("nms", False)  # head selection or HailoRT NMS

    def __del__(self):
        """Release the Hailo pipeline and device."""
        if stack := getattr(self, "_stack", None):
            stack.close()

    def forward(self, im: torch.Tensor) -> np.ndarray | torch.Tensor | list[torch.Tensor]:
        """Run Hailo inference and decode the raw outputs on the host into the predictor's expected format.

        Args:
            im (torch.Tensor): Input image tensor in BCHW format, normalized to [0, 1].

        Returns:
            (np.ndarray | torch.Tensor | list[torch.Tensor]): Decoded detections, dense outputs (plus prototypes for
                segmentation), semantic logits or class map, depth map, or class probabilities, depending on task.
        """
        im = im.mul(255).clamp_(0, 255).to(torch.uint8).permute(0, 2, 3, 1).contiguous().cpu().numpy()
        if self._use_infer_model:
            batch_outs = [[] for _ in self.output_infos]
            for frame in im:
                bind = self.model.create_bindings()
                bind.input().set_buffer(np.ascontiguousarray(frame))
                frame_bufs = []
                for idx, info in enumerate(self.output_infos):
                    arr = np.empty(info.shape, dtype=np.float32)
                    bind.output(info.name).set_buffer(arr)
                    frame_bufs.append(arr)
                self.model.run([bind], timeout=10000)
                for idx, arr in enumerate(frame_bufs):
                    batch_outs[idx].append(arr)
            outputs = [np.stack(items, axis=0) for items in batch_outs]
        else:
            results = self.model.infer({self.input_info.name: im})
            outputs = [results[x.name] for x in self.output_infos]
        if self.task == "segment":
            return self._decode_segment(outputs)
        if self.task == "pose":
            return self._decode_pose(outputs)
        if self.task == "obb":
            return self._decode_obb(outputs)
        if self.task == "classify":
            return torch.from_numpy(outputs[0]).reshape(outputs[0].shape[0], -1)  # on-chip softmax or sigmoid scores
        if self.task == "semantic":
            out = torch.from_numpy(outputs[0])
            if self.metadata.get("semantic_baked"):
                # Multi-class Hailo-10/15 baked the upsample and argmax on chip; return the class map.
                return out.reshape(out.shape[0], out.shape[1], out.shape[2])
            # Hailo-8/8L and single-class heads return raw stride-8 logits; hand them to the predictor's existing
            # bilinear upsample, letterbox removal, and class reduction so results match the PyTorch model exactly.
            return out.permute(0, 3, 1, 2)
        if self.task == "depth":
            return self._decode_depth(outputs[0])
        return self._decode_raw(outputs) if not self.metadata.get("nms", False) else self._decode_nms(outputs[0])

    def _decode_nms(self, output: list) -> np.ndarray:
        """Convert Hailo per-class NMS output from normalized ``yxyx`` to pixel ``xyxy`` coordinates."""
        height, width = self.input_info.shape[:2]
        scale = np.array([width, height, width, height], dtype=np.float32)
        frames = []
        for detections in output:
            rows = []
            for class_id, class_detections in enumerate(detections):
                if len(class_detections):
                    class_detections = np.asarray(class_detections)
                    boxes = class_detections[:, [1, 0, 3, 2]] * scale
                    classes = np.full((len(boxes), 1), class_id, dtype=np.float32)
                    rows.append(np.concatenate((boxes, class_detections[:, 4:5], classes), axis=1))
            frame = np.concatenate(rows) if rows else np.empty((0, 6), dtype=np.float32)
            frames.append(frame[np.argsort(-frame[:, 4])[:300]])
        predictions = np.zeros((len(frames), 300, 6), dtype=np.float32)
        for i, frame in enumerate(frames):
            predictions[i, : len(frame)] = frame
        return predictions

    def _decode_boxes(
        self, reg_maps: list[torch.Tensor], angle: torch.Tensor | None = None, xywh: bool = True
    ) -> torch.Tensor:
        """Run optional DFL and box decoding on cached anchors, returning (B, A, 4) boxes (rotated if angle given)."""
        from ultralytics.utils.tal import dist2bbox, dist2rbox, make_anchors

        if self._anchors is None:
            strides = [self.input_info.shape[0] / m.shape[2] for m in reg_maps]
            self._anchors = make_anchors(reg_maps, strides)
        anchors, stride_tensor = self._anchors
        dist = torch.cat([m.flatten(2) for m in reg_maps], 2)
        if hasattr(self, "_dfl"):
            dist = self._dfl(dist)
        dist = dist.transpose(1, 2)
        if angle is not None:
            return dist2rbox(dist, angle, anchors) * stride_tensor
        return dist2bbox(dist, anchors, xywh=xywh) * stride_tensor

    def _decode_segment(self, outputs: list[np.ndarray]) -> list[torch.Tensor]:
        """Decode raw segmentation tensors (reg, cls, coeff per scale + prototypes) for the predictor's NMS."""
        proto = torch.from_numpy(outputs[-1]).permute(0, 3, 1, 2)
        maps = [torch.from_numpy(x).permute(0, 3, 1, 2) for x in outputs[:-1]]
        reg_maps, cls_maps, cof_maps = maps[0::3], maps[1::3], maps[2::3]
        boxes = self._decode_boxes(reg_maps)
        cls = torch.cat([x.flatten(2) for x in cls_maps], 2).transpose(1, 2)  # sigmoid baked in at export
        cof = torch.cat([x.flatten(2) for x in cof_maps], 2).transpose(1, 2)
        return [torch.cat((boxes, cls, cof), 2).transpose(1, 2), proto]

    def _decode_pose(self, outputs: list[np.ndarray]) -> torch.Tensor:
        """Decode raw pose tensors (reg, cls, kpt per scale) into the dense output the predictor's NMS expects."""
        maps = [torch.from_numpy(x).permute(0, 3, 1, 2) for x in outputs]
        reg_maps, cls_maps, kpt_maps = maps[0::3], maps[1::3], maps[2::3]
        boxes = self._decode_boxes(reg_maps)
        anchors, stride_tensor = self._anchors
        cls = torch.cat([m.flatten(2) for m in cls_maps], 2).transpose(1, 2)  # sigmoid baked in at export
        kpts = torch.cat([m.flatten(2) for m in kpt_maps], 2).transpose(1, 2)  # (B, A, nk) raw
        n_kpt, ndim = self.kpt_shape
        b, a, _ = kpts.shape
        y = kpts.view(b, a, n_kpt, ndim)
        # Pose.kpts_decode: xy = (raw * 2 + (anchor - 0.5)) * stride; visibility sigmoid is applied on the host
        xy = (y[..., :2] * 2.0 + (anchors.view(a, 1, 2) - 0.5)) * stride_tensor.view(a, 1, 1)
        kpts = torch.cat((xy, y[..., 2:3].sigmoid()), -1) if ndim == 3 else xy
        return torch.cat((boxes, cls, kpts.view(b, a, -1)), 2).transpose(1, 2)

    def _decode_obb(self, outputs: list[np.ndarray]) -> torch.Tensor:
        """Decode raw OBB tensors (reg, cls, angle per scale) into the dense output the rotated NMS expects."""
        maps = [torch.from_numpy(x).permute(0, 3, 1, 2) for x in outputs]
        reg_maps, cls_maps, ang_maps = maps[0::3], maps[1::3], maps[2::3]
        angle = torch.cat([m.flatten(2) for m in ang_maps], 2).transpose(1, 2)  # (B, A, 1) raw
        angle = (angle.sigmoid() - 0.25) * math.pi  # OBB head angle squash, applied on the host
        boxes = self._decode_boxes(reg_maps, angle)  # rotated xywh
        cls = torch.cat([m.flatten(2) for m in cls_maps], 2).transpose(1, 2)  # sigmoid baked in at export
        return torch.cat((boxes, cls, angle), 2).transpose(1, 2)

    def _decode_raw(self, outputs: list[np.ndarray]) -> np.ndarray:
        """Decode branch-first YOLO26 regression and class outputs."""
        split = len(outputs) // 2
        box_maps = [torch.from_numpy(x).permute(0, 3, 1, 2) for x in outputs[:split]]
        cls_maps = [torch.from_numpy(x).permute(0, 3, 1, 2) for x in outputs[split:]]
        boxes = self._decode_boxes(box_maps, xywh=not self.end2end)
        scores = torch.cat([x.flatten(2) for x in cls_maps], 2).transpose(1, 2).sigmoid()
        if not self.end2end:
            return torch.cat((boxes, scores), 2).transpose(1, 2).numpy()
        classes = scores.shape[2]
        anchor_index = scores.amax(-1).topk(min(300, scores.shape[1]), dim=1).indices[..., None]
        boxes = boxes.gather(1, anchor_index.expand(-1, -1, 4))
        scores = scores.gather(1, anchor_index.expand(-1, -1, classes))
        scores, index = scores.flatten(1).topk(min(300, scores.shape[1] * classes), dim=1)
        boxes = boxes.gather(1, (index // classes)[..., None].expand(-1, -1, 4))
        return torch.cat((boxes, scores[..., None], (index % classes)[..., None].float()), 2).numpy()

    def _decode_depth(self, output: np.ndarray) -> torch.Tensor:
        """Decode the raw depth logit into a metric depth map, mirroring ``Depth.forward`` on the host.

        The HEF is cut at the head's final logit conv, so the clamp/exp and learned log-affine calibration that
        follow it in the head run here. The map stays at head resolution (H/4, W/4); ``DepthPredictor.postprocess``
        resizes it to the image the same way it resizes the PyTorch model's output at inference.
        """
        logit = torch.from_numpy(output).permute(0, 3, 1, 2)  # (B, H/4, W/4, 1) -> (B, 1, H/4, W/4)
        depth = logit.clamp(-4.0, 5.0).exp()
        return depth.pow(self.metadata.get("cal_a", 1.0)) * math.exp(self.metadata.get("cal_b", 0.0))
