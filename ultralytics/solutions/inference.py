# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import base64
import json
import socket
import tempfile
from collections.abc import Iterator
from contextlib import closing, suppress
from functools import lru_cache, partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qsl, urlsplit
from uuid import uuid4

import cv2
import numpy as np

from ultralytics import YOLO
from ultralytics.cfg import TRACK_TASKS
from ultralytics.data.utils import IMG_FORMATS, VID_FORMATS
from ultralytics.utils import LOGGER, PREDICT_IOU, WINDOWS
from ultralytics.utils.patches import imread

MAX_UPLOAD = 200 << 20  # bytes per file
LOOPBACK = {"127.0.0.1", "localhost"}


class Inference:
    """Serve a local web page that runs Ultralytics YOLO models of any task on webcam, video and image sources.

    Examples:
        >>> inf = Inference(model="path/to/model.pt")
        >>> inf.inference()
    """

    def __init__(
        self,
        model: str | None = None,
        imgsz: int = 640,
        conf: float = 0.25,
        iou: float = PREDICT_IOU,
        host: str = "127.0.0.1",
        port: int = 8501,
    ) -> None:
        """Collect the offered models and bind the web server.

        Args:
            model (str, optional): Custom model path offered first in the model list.
            imgsz (int): Inference image size.
            conf (float): Initial confidence threshold.
            iou (float): Initial NMS IoU threshold.
            host (str): Address to listen on, reachable from this machine only by default.
            port (int): Port to listen on, replaced by a free port if it is taken.
        """
        self.imgsz = imgsz
        self.models = {str(model): str(model)} if model else {}  # page name to weights, custom model first
        for size in "nsmlx":
            for task in ("", "-seg", "-sem", "-depth", "-pose", "-obb", "-cls"):
                self.models[f"YOLO26{size}{task}"] = f"yolo26{size}{task}.pt"
        self.load = lru_cache(maxsize=1)(YOLO)
        self.lock = Lock()  # one model loads or runs at a time
        self.uploads = tempfile.TemporaryDirectory()

        config = {"models": list(self.models), "conf": conf, "iou": iou, "max_upload": MAX_UPLOAD}
        config.update(image=sorted(IMG_FORMATS), video=sorted(VID_FORMATS))
        page = (Path(__file__).parent / "templates/inference.html").read_text(encoding="utf-8")
        self.page = page.replace("{ config }", json.dumps(config).replace("<", "\\u003c"))  # no early </script>
        try:
            self.server = Server((host, port), Handler)
        except OSError:  # port in use
            self.server = Server((host, 0), Handler)
        self.server.app = self

    def inference(self) -> None:
        """Serve the web page until interrupted."""
        url = "http://{}:{}".format(*self.server.server_address)
        LOGGER.info(f"💡 Live inference app running at {url} (press CTRL+C to quit)")
        with self.server, suppress(KeyboardInterrupt):
            self.server.serve_forever()

    def run(self, params: dict[str, str], path: str) -> Iterator[dict]:
        """Yield the classes of a model if no source is given, else the frames predicted on the source.

        Args:
            params (dict[str, str]): Page settings: model, source, conf, iou, classes and track.
            path (str): Uploaded image or video.
        """
        weights, source = self.models[params["model"]], params.get("source")
        if not source:
            model = self.load(weights)
            yield {"names": model.names, "track": model.task in TRACK_TASKS}
            return
        args = {"conf": float(params["conf"]), "iou": float(params["iou"]), "imgsz": self.imgsz}
        args["classes"] = [int(x) for x in params.get("classes", "").split(",") if x]
        if source == "image":
            if (image := imread(path)) is None:
                raise ValueError("Could not load the uploaded image.")
            yield self.encode(image, self.load(weights)(image, **args)[0].plot())
            return

        cap = cv2.VideoCapture(0 if source == "webcam" else path)
        try:
            success, frame = cap.read()
            if not success:
                raise ValueError(f"Could not open the {source}.")
            self.load.cache_clear()  # hold one model in memory
            model = YOLO(weights)  # new instance, so tracks never carry over from an earlier run
            predict = partial(model.track, persist=True) if params.get("track") == "true" else model
            while success:
                yield self.encode(frame, predict(frame, **args)[0].plot())
                success, frame = cap.read()
            if source == "webcam":
                raise ValueError("Failed to read a frame from the webcam. Please verify it is connected properly.")
        finally:
            cap.release()  # also on Stop or a closed page, which close this generator

    @staticmethod
    def encode(frame: np.ndarray, annotated: np.ndarray) -> dict[str, str]:
        """Encode the original and annotated frames side by side, at most 1280 pixels each."""
        pair = cv2.hconcat([frame, annotated])
        if (scale := 1280 / max(frame.shape[:2])) < 1:
            pair = cv2.resize(pair, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return {"image": base64.b64encode(cv2.imencode(".jpg", pair)[1]).decode()}


class Server(ThreadingHTTPServer):
    """Threaded web server that never shares its port with another server."""

    allow_reuse_address = not WINDOWS  # Windows would let two servers use one port


class Handler(BaseHTTPRequestHandler):
    """Serve the page on GET and stream results to it on POST, one JSON object per line."""

    timeout = 60  # seconds before a stalled client is dropped, which releases its camera or video

    def log_message(self, *args) -> None:
        """Silence request logs."""

    def accept(self, valid: bool, content_type: str) -> bool:
        """Send the response headers, rejecting foreign host names that DNS rebinding points at a loopback server."""
        local = urlsplit(f"//{self.headers['Host']}").hostname in LOOPBACK
        if not valid or (self.server.server_address[0] in LOOPBACK and not local):
            self.send_error(403)
            return False
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("X-Frame-Options", "DENY")  # no clicks through another site's frame
        self.end_headers()
        return True

    def do_GET(self) -> None:
        """Serve the web page."""
        if self.accept(self.path == "/", "text/html; charset=utf-8"):
            self.wfile.write(self.server.app.page.encode())

    def do_POST(self) -> None:
        """Store the upload and stream the results, for requests from the page itself only."""
        size, app = int(self.headers["Content-Length"] or 0), self.server.app
        params = dict(parse_qsl(urlsplit(self.path).query))
        origin = urlsplit(self.headers["Origin"] or "").netloc
        if not self.accept(origin == self.headers["Host"] and 0 <= size <= MAX_UPLOAD, "application/x-ndjson"):
            return
        suffix = params.get("name", "").rpartition(".")[2].lower()  # selects the image decoder
        path = Path(app.uploads.name) / f"{uuid4().hex}.{suffix if suffix in IMG_FORMATS | VID_FORMATS else 'bin'}"
        try:
            with suppress(ConnectionError, socket.timeout), open(path, "wb") as f:
                while size and (chunk := self.rfile.read(min(size, 1 << 20))):
                    size -= f.write(chunk)
            if size:  # client stalled or gone during the upload
                return
            with app.lock, closing(app.run(params, str(path))) as messages:
                for message in messages:
                    if not self.reply(message):  # Stop pressed or page closed
                        return
        except Exception as e:
            LOGGER.error(f"Live inference: {e}")
            self.reply({"error": str(e)})
        finally:
            path.unlink(missing_ok=True)

    def reply(self, message: dict) -> bool:
        """Send one message to the page and return whether the client received it."""
        with suppress(ConnectionError, socket.timeout):
            self.wfile.write(json.dumps(message).encode() + b"\n")
            return True
        return False
