# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""X09: immutable publication and canonical media decoding."""

import io
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tarfile import open as open_tar

import numpy as np
import pytest
from PIL import Image

from examples.jepa.media import ClipDataset, ImageDataset
from examples.jepa.prepare_media import prepare_images, prepare_video
from examples.timeseries.data import digest
from megatron.temporal_data.schema import SchemaError


def source_root():
    path = os.environ.get("MEGATRON_JEPA_INPUT_ROOT")
    if not path:
        pytest.fail("X09 requires MEGATRON_JEPA_INPUT_ROOT")
    return Path(path)


def test_release_round_trip(tmp_path):
    root = source_root()
    images = prepare_images(root / "imagenette.tgz", tmp_path / "image")
    datasets = [ImageDataset(images, split) for split in ("train", "validation", "test")]
    assert [len(dataset) for dataset in datasets] == [8516, 953, 3925]
    identity, rgb, label = datasets[-1][0]
    assert isinstance(label, int)
    with open_tar(root / "imagenette.tgz") as archive:
        name = next(name for name in archive.getnames() if name.endswith("/" + identity))
        with Image.open(io.BytesIO(archive.extractfile(name).read())) as original:
            np.testing.assert_array_equal(rgb, np.asarray(original.convert("RGB")))
    ffmpeg = os.environ.get("MEGATRON_JEPA_FFMPEG", "ffmpeg")
    source = root / "trailer.mp4"
    clips = prepare_video(source, tmp_path / "video", ffmpeg=ffmpeg)
    video = [
        ClipDataset(clips, split, frames=16, start_step=16)
        for split in ("train", "validation", "test")
    ]
    assert [len(dataset) for dataset in video] == [20, 6, 6]
    labels = json.loads((clips.parent / "labels.json").read_text())
    assert labels["source_manifest_sha256"] == digest(clips)
    assert len(labels["labels"]) == 32
    counts = []
    for dataset in video:
        keys = (dataset.key(i) for i in range(len(dataset)))
        split_labels = [labels["labels"][f"{ep}/{ordinal}"] for ep, ordinal in keys]
        counts.append(np.bincount(split_labels, minlength=2).tolist())
    assert counts == [[3, 17], [0, 6], [3, 3]]
    (episode, origin), frames, pts = video[-1][0]
    assert origin == 416 and len(pts) == len(frames) == 16
    assert labels["labels"][f"{episode}/{origin}"] == int(frames.mean() >= 128)
    ref = subprocess.check_output(
        [
            ffmpeg,
            "-v",
            "error",
            "-nostdin",
            "-threads",
            "1",
            "-i",
            str(source),
            "-vf",
            "select=eq(n\\,416)",
            "-frames:v",
            "1",
            "-fps_mode",
            "passthrough",
            "-pix_fmt",
            "rgb24",
            "-threads",
            "1",
            "-f",
            "rawvideo",
            "-",
        ]
    )
    assert frames[0].tobytes() == ref
    with pytest.raises(ValueError, match="split boundary"):
        video[-1].read(episode, 510)


@pytest.mark.parametrize("modality", ["image", "video"])
def test_publication_faults(tmp_path, modality):
    ffmpeg = os.environ.get("MEGATRON_JEPA_FFMPEG", "ffmpeg")
    if modality == "image":
        source = tmp_path / "images"
        for split in ("train", "validation"):
            folder = source / split / "class"
            folder.mkdir(parents=True)
            exif = Image.Exif()
            exif[274] = 6
            Image.fromarray(np.arange(15, dtype=np.uint8).reshape(3, 5)).save(
                folder / "gray.jpg", exif=exif
            )
        recipe = "lejepa_image"
    else:
        movie = source_root() / "trailer.mp4"
        source = tmp_path / "episodes.json"
        source.write_text(
            json.dumps(
                [
                    {
                        "id": str(i),
                        "sha256": digest(movie),
                        "path": str(movie),
                        "split": "train",
                        "frames": 3,
                    }
                    for i in (0, 1)
                ]
            )
        )
        recipe = "levjepa_video_v2"
    output = tmp_path / "recovery"
    args = ["--source", str(source), "--recipe", recipe, "--ffmpeg", ffmpeg, "--output"]
    script = """
import os, runpy, sys
def stop(event, args):
    if event == 'os.link' and str(args[1]).endswith('/manifest.json'):
        os._exit(77)
sys.addaudithook(stop)
runpy.run_module('examples.jepa.prepare', run_name='__main__')
"""
    interrupted = subprocess.run([sys.executable, "-c", script, *args, str(output)], check=False)
    assert interrupted.returncode == 77
    assert not (output / "manifest.json").exists()
    command = [sys.executable, "-m", "examples.jepa.prepare", *args]
    with ThreadPoolExecutor(2) as pool:
        futures = [
            pool.submit(subprocess.run, [*command, str(output)], check=True) for _ in range(2)
        ]
        for future in futures:
            future.result()
    duplicate = tmp_path / "dupe"
    subprocess.run([*command, str(duplicate)], check=True)
    manifest = output / "manifest.json"
    assert manifest.read_bytes() == (duplicate / "manifest.json").read_bytes()
    if modality == "image":
        ds = ImageDataset(manifest, "train")
        _, gray, _ = ds[0]
        assert gray.shape == (5, 3, 3)
        np.testing.assert_array_equal(gray[:, :, 0], gray[:, :, 2])
        factory = lambda path: ImageDataset(path, "train")
    else:
        ds = ClipDataset(manifest, "train", frames=2, start_step=3)
        assert [ds.key(i) for i in range(len(ds))] == [("0", 0), ("1", 0)]
        np.testing.assert_array_equal(ds[0][1], ds[1][1])
        factory = lambda path: ClipDataset(path, "train", frames=2)
    bad = tmp_path / "bad"
    shutil.copytree(output, bad)
    with next((bad / "objects").iterdir()).open("r+b") as stream:
        stream.write(b"damaged")
    with pytest.raises(SchemaError, match="hash mismatch"):
        factory(bad / "manifest.json")[0]
