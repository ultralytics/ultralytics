# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

import asyncio
import json
import os
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from functools import partial
from http.server import SimpleHTTPRequestHandler
from socketserver import ThreadingTCPServer

import cv2
import numpy as np
import pytest

from ultralytics.data.converter import convert_ndjson_to_yolo
from ultralytics.data.dataset import ClassificationDataset
from ultralytics.data.utils import check_cls_dataset, load_depth, save_depth_png
from ultralytics.utils import DEFAULT_CFG, YAML


class _QuietHandler(SimpleHTTPRequestHandler):
    """Serve converter fixtures without writing requests to the test log."""

    def do_GET(self):
        self.server.counts[self.path] += 1
        if self.path == "/resume-val.jpg" and self.server.counts[self.path] == 1:
            self.send_error(404)
        else:
            super().do_GET()

    def log_message(self, _format, *args):
        pass


def _write_manifest(path, base_url, *, missing_depth=False, depth_scale=None):
    records = [
        {"type": "dataset", "task": "depth", **({"depth_scale": depth_scale} if depth_scale else {})},
        {
            "type": "image",
            "file": "camera/train.jpg",
            "url": f"{base_url}/train.jpg?signature=image",
            "split": "train",
            "depth": {
                "url": f"{base_url}/train.png?signature=depth",
                "hash": "depth-train",
                "shape": [3, 4],
            },
        },
        {
            "type": "image",
            "file": "val.jpg",
            "url": f"{base_url}/test.jpg?signature=image",
            "split": "val",
            "depth": {
                "url": f"{base_url}/missing.png" if missing_depth else f"{base_url}/test.png?signature=depth",
                "hash": "depth-test",
                "shape": [3, 4],
            },
        },
    ]
    path.write_text("\n".join(json.dumps(record) for record in records))


@pytest.fixture
def image_server(tmp_path):
    """Serve paired image and depth fixtures over HTTP."""
    source = tmp_path / "source"
    source.mkdir()
    depth = np.arange(12, dtype=np.float32).reshape(3, 4)
    for split, value in (("train", 0), ("test", 255)):
        cv2.imwrite(str(source / f"{split}.jpg"), np.full((3, 4, 3), value, dtype=np.uint8))
        save_depth_png(source / f"{split}.png", depth)
    # ThreadingHTTPServer resolves its own FQDN on bind, which stalls ~35 s on GitHub macOS runners
    server = ThreadingTCPServer(("127.0.0.1", 0), partial(_QuietHandler, directory=source))
    server.counts = Counter()
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}", depth, server.counts
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_convert_depth_ndjson_downloads_image_target_pairs(tmp_path, image_server):
    """Download depth targets beside images using matching indexed stems and the default scale."""
    base_url, depth, _ = image_server
    manifest = tmp_path / "depth.ndjson"
    _write_manifest(manifest, base_url)

    yaml_path = asyncio.run(convert_ndjson_to_yolo(manifest, tmp_path / "datasets"))

    data = YAML.load(yaml_path)
    assert data["task"] == "depth"
    assert data["nc"] == 1
    assert data["names"] == {0: "depth"}
    assert data["depth_scale"] == 1000
    assert data["train"] == "images/train"
    assert data["val"] == "images/val"
    assert not (yaml_path.parent / "labels").exists()
    for index, split in enumerate(("train", "val"), 1):
        assert (yaml_path.parent / "images" / split / f"{index}.jpg").is_file()
        np.testing.assert_allclose(load_depth(yaml_path.parent / "depth" / split / f"{index}.png"), depth, atol=1e-3)


def test_convert_depth_ndjson_preserves_scale(tmp_path, image_server):
    """Copy a dataset-level PNG scale into the generated training YAML."""
    base_url, _, _ = image_server
    manifest = tmp_path / "depth.ndjson"
    _write_manifest(manifest, base_url, depth_scale=256)

    data = YAML.load(asyncio.run(convert_ndjson_to_yolo(manifest, tmp_path / "datasets")))

    assert data["depth_scale"] == 256


def test_convert_depth_ndjson_reuses_existing_conversion(tmp_path, image_server, monkeypatch):
    """Reuse a complete subset and reconvert when its completion marker is invalidated."""
    base_url, _, _ = image_server
    manifest = tmp_path / "depth.ndjson"
    _write_manifest(manifest, base_url)
    yaml_path = asyncio.run(convert_ndjson_to_yolo(manifest, tmp_path / "datasets", fraction=[1, 1]))

    monkeypatch.setattr(YAML, "save", lambda *_args, **_kwargs: pytest.fail("cache missed"))
    assert asyncio.run(convert_ndjson_to_yolo(manifest, tmp_path / "datasets", fraction=[1.0, 1.0])) == yaml_path

    monkeypatch.undo()
    depth_path = yaml_path.parent / "depth" / "val" / "2.png"
    depth_path.unlink()
    data = YAML.load(yaml_path)
    data.pop("complete")
    YAML.save(yaml_path, data)
    assert asyncio.run(convert_ndjson_to_yolo(manifest, tmp_path / "datasets", fraction=[1, 1])) == yaml_path
    assert depth_path.is_file()


def test_convert_depth_ndjson_removes_incomplete_pair(tmp_path, image_server):
    """Fail depth conversion without leaving an image whose paired target failed to download."""
    base_url, _, _ = image_server
    manifest = tmp_path / "incomplete.ndjson"
    _write_manifest(manifest, base_url, missing_depth=True)

    with pytest.raises(RuntimeError, match=r"Downloaded 1/2 images"):
        asyncio.run(convert_ndjson_to_yolo(manifest, tmp_path / "datasets"))

    dataset_dir = next(p for p in (tmp_path / "datasets").iterdir() if p.is_dir())
    assert not (dataset_dir / "images" / "val" / "2.jpg").exists()
    assert not (dataset_dir / "depth" / "val" / "2.png").exists()
    assert not (dataset_dir / "data.yaml").exists()


def test_convert_depth_ndjson_rejects_missing_url(tmp_path):
    """Reject a missing depth URL before issuing downloads."""
    manifest = tmp_path / "invalid.ndjson"
    records = [
        {"type": "dataset", "task": "depth"},
        {
            "type": "image",
            "file": "train.jpg",
            "url": "http://127.0.0.1:1/train.jpg",
            "split": "train",
            "depth": {},
        },
    ]
    manifest.write_text("\n".join(json.dumps(record) for record in records))

    with pytest.raises(ValueError, match=r"missing depth\.url"):
        asyncio.run(convert_ndjson_to_yolo(manifest, tmp_path / "datasets"))


def test_convert_ndjson_selects_split_fractions(tmp_path, image_server):
    """Select requested splits while preserving full metadata and two-item list behavior."""
    base_url, _, _ = image_server
    records = [
        {"type": "dataset", "task": "detect", "name": "数据集"},
        *[
            {
                "type": "image",
                "file": f"{index}.jpg",
                "url": f"{base_url}/train.jpg?signature={index}",
                "split": "test" if index == 9 else "train",
                "annotations": {"boxes": [[2 if index == 9 else 0, 0.5, 0.5, 1, 1]]},
            }
            for index in range(10)
        ],
    ]
    manifest = tmp_path / "detect.ndjson"
    manifest.write_text("\n".join(json.dumps(record, ensure_ascii=False) for record in records), encoding="utf-8")

    for fraction, split, expected_test in (
        ([0.25, 1], None, {"10.jpg"}),
        ([0.25, 1, 0], None, set()),
        ([0.25, 1], "val", set()),
        ([0.25, 1], "test", {"10.jpg"}),
    ):
        yaml_path = asyncio.run(convert_ndjson_to_yolo(manifest, tmp_path / "datasets", fraction=fraction, split=split))
        files = [
            {p.name for p in (yaml_path.parent / "images" / split).glob("*")} for split in ("train", "val", "test")
        ]
        assert files == [{"1.jpg", "9.jpg"}, {"8.jpg"}, expected_test]
        assert YAML.load(yaml_path)["nc"] == 3
        assert YAML.load(yaml_path)["name"] == records[0]["name"]

    yaml_path = asyncio.run(convert_ndjson_to_yolo(manifest, tmp_path / "datasets", fraction=0.05))
    train = {p.name for p in (yaml_path.parent / "images" / "train").glob("*")}
    assert train == {"1.jpg"}  # round(9 * 0.05) == 0, yet a nonzero fraction must never write an empty split


def test_convert_ndjson_refreshes_edited_local_image(tmp_path):
    """Refresh the conversion when a local image changes size or modification time."""
    manifest = tmp_path / "local.ndjson"
    records = [{"type": "dataset", "path": "source", "class_names": {"0": "item"}}]
    for split in ("train", "val"):
        folder = tmp_path / "source" / "images" / split
        folder.mkdir(parents=True)
        assert cv2.imwrite(str(folder / "input.bmp"), np.zeros((16, 16, 3), dtype=np.uint8))
        records.append({"type": "image", "file": "input.bmp", "split": split})
    manifest.write_text("\n".join(map(json.dumps, records)), encoding="utf-8")
    output = tmp_path / "converted"
    before = asyncio.run(convert_ndjson_to_yolo(manifest, output))

    source = tmp_path / "source" / "images" / "train" / "input.bmp"
    stat = source.stat()
    updated = np.full((16, 16, 3), 255, dtype=np.uint8)
    assert cv2.imwrite(str(source), updated) and source.stat().st_size == stat.st_size
    os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns + 2_000_000_000))
    after = asyncio.run(convert_ndjson_to_yolo(manifest, output))
    assert before != after == asyncio.run(convert_ndjson_to_yolo(manifest, output))
    np.testing.assert_array_equal(cv2.imread(str(after.parent / "images" / "train" / "1.bmp")), updated)


@pytest.mark.parametrize("task", ["detect", "classify"])
def test_ndjson_conversion_concurrency_and_resume(tmp_path, task, image_server):
    """Test concurrent conversions share work and interrupted conversions resume before publishing completion."""
    base_url, _, counts = image_server
    for name in ("concurrent", "resume"):
        for split in ("train", "val"):
            cv2.imwrite(str(tmp_path / "source" / f"{name}-{split}.jpg"), np.zeros((16, 16, 3), dtype=np.uint8))
    annotations = {"classification": [7]} if task == "classify" else {"boxes": [[0, 0.5, 0.5, 1, 1]]}

    def write_ndjson(name):
        path = tmp_path / f"{name}.ndjson"
        records = [
            {"type": "dataset", "task": task, "class_names": {"7": "item", "8": "rare"}},
            {
                "file": "train.jpg",
                "url": f"{base_url}/{name}-train.jpg",
                "split": "train",
                "annotations": annotations,
            },
            {
                "file": "val.jpg",
                "url": f"{base_url}/{name}-val.jpg",
                "split": "val",
                "annotations": {"classification": [8]} if task == "classify" else annotations,
            },
        ]
        path.write_text("\n".join(json.dumps(record) for record in records))
        return path

    concurrent = write_ndjson("concurrent")
    jobs = 2
    barrier = threading.Barrier(jobs)

    def convert(path):
        barrier.wait()
        return asyncio.run(convert_ndjson_to_yolo(path, tmp_path))

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        results = list(pool.map(convert, [concurrent] * jobs))
    assert len(set(results)) == 1
    assert sum(counts.values()) == 2
    if task == "classify":
        assert check_cls_dataset(results[0])["nc"] == 2
        args = copy(DEFAULT_CFG)
        train = ClassificationDataset(results[0] / "train", args)
        val = ClassificationDataset(results[0] / "val", args)
        assert train.samples[0][1] == 0
        assert val.samples[0][1] == 1
        assert ClassificationDataset(results[0] / "val", args).samples[0][1] == 1

    resume = write_ndjson("resume")
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(convert, resume) for _ in range(jobs)]
        errors, results = [], []
        for future in futures:
            try:
                results.append(future.result())
            except RuntimeError as error:
                errors.append(str(error))
    assert len(errors) == len(results) == 1 and "Downloaded 1/2 images" in errors[0]
    result = results[0]
    marker = result / ".ndjson.yaml" if task == "classify" else result
    assert YAML.load(marker)["complete"] is True
    assert counts["/resume-train.jpg"] == 1
    assert counts["/resume-val.jpg"] == 2
    request_count = sum(counts.values())
    asyncio.run(convert_ndjson_to_yolo(resume, tmp_path))
    assert sum(counts.values()) == request_count
