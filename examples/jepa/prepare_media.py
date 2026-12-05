# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Stream image and clip releases into immutable training objects."""

import hashlib
import io
import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path, PurePosixPath
from tarfile import open as open_tar
from tempfile import TemporaryFile

import numpy as np
from PIL import Image, ImageOps
from PIL import __version__ as pillow_version

from examples.jepa.dataset import DatasetPublication
from examples.timeseries.data import digest, json_bytes

FIXTURES = json.loads((Path(__file__).parent / "fixtures/sources.json").read_text())["files"]
IMAGE_EXTENSIONS = {".jpeg", ".jpg", ".png"}


def _is_image(name):
    return name.suffix.lower() in IMAGE_EXTENSIONS and not name.name.startswith("._")


def _decoded_image(source):
    with Image.open(source) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def _register_image(publication, source):
    image = _decoded_image(source)
    source.seek(0)
    return {**publication.write_object(source, ".image"), "size": list(image.size)}


def _image_objects(source, publication):
    inventory = {}
    if source.is_dir():
        for path in sorted(source.rglob("*")):
            relative = path.relative_to(source)
            if path.is_file() and _is_image(relative) and len(relative.parts) == 3:
                with path.open("rb") as stream:
                    inventory[PurePosixPath(relative)] = _register_image(publication, stream)
    else:
        with open_tar(source, mode="r|*") as archive:
            for member in archive:
                path = PurePosixPath(member.name)
                if not member.isfile() or not _is_image(path):
                    continue
                if path.is_absolute() or ".." in path.parts or len(path.parts) not in (3, 4):
                    raise ValueError(f"invalid image archive entry {member.name}")
                key = PurePosixPath(*path.parts[-3:])
                if key in inventory:
                    raise ValueError(f"duplicate image identity {key}")
                with archive.extractfile(member) as stream:
                    # Tar streaming objects are not seekable. Buffer one compressed image.
                    contents = stream.read(32 * 1024 * 1024 + 1)
                if len(contents) > 32 * 1024 * 1024:
                    raise ValueError(f"image exceeds the 32 MiB input limit: {key}")
                inventory[key] = _register_image(publication, io.BytesIO(contents))
    return inventory


def prepare_images(source, output):
    """Prepare train/class/image plus optional validation and locked test directories."""
    source = Path(source)
    source_digest = None if source.is_dir() else digest(source)
    with DatasetPublication(output) as pub:
        inventory = _image_objects(source, pub)
        if not inventory:
            raise ValueError("no images in a split/class/image directory")
        grouped = defaultdict(list)
        for path in sorted(inventory):
            split, label, _ = path.parts
            if split not in ("train", "validation", "test", "val"):
                raise ValueError(f"unknown image split {split!r}")
            grouped[split, label].append(path)
        explicit_validation = any(split == "validation" for split, _ in grouped)
        classes = sorted({label for split, label in grouped if split == "train"})
        if not classes or {label for _, label in grouped} - set(classes):
            raise ValueError("all image classes must be represented in training")
        labels = {name: i for i, name in enumerate(classes)}
        records = []
        for (split, label), paths in sorted(grouped.items()):
            for i, path in enumerate(paths):
                owned = "test" if split == "val" else split
                if split == "train" and not explicit_validation and i % 10 == 0:
                    owned = "validation"
                records.append(
                    {
                        "id": path.as_posix(),
                        "split": owned,
                        "label": labels[label],
                        **inventory[path],
                    }
                )
        known = FIXTURES["imagenette.tgz"]
        attribution = known["attribution"] if source_digest == known["sha256"] else None
        return pub.publish(
            {
                "format": "jepa_media",
                "version": 1,
                "modality": "image",
                "source_sha256": source_digest,
                "attribution": attribution,
                "decoder": f"Pillow {pillow_version}, EXIF transpose, RGB",
                "classes": classes,
                "records": records,
            }
        )


_FRAME = re.compile(
    rb"showinfo[^\n]*?\bn:\s*(\d+)\s+pts:\s*(-?\d+)\s+pts_time:[^\n]*?\bs:(\d+)x(\d+)"
)
_TIMEBASE = re.compile(rb"showinfo[^\n]*?config in time_base:\s*(\d+/\d+)")


def _decoder_args(ffmpeg, source):
    return [
        ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-v",
        "info",
        "-noautorotate",
        "-threads",
        "1",
        "-i",
        str(source),
        "-map",
        "0:v:0",
        "-filter_threads",
        "1",
        "-vf",
        "showinfo",
        "-fps_mode",
        "passthrough",
        "-threads",
        "1",
    ]


def _decode_episode(publication, path, *, ffmpeg, limit, shard_frames):
    command = _decoder_args(ffmpeg, path)
    output = ["-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    probe = subprocess.run(
        command + ["-frames:v", "1"] + output,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        check=True,
    )
    first, timebase = _FRAME.search(probe.stderr), _TIMEBASE.search(probe.stderr)
    if first is None or timebase is None:
        raise ValueError("decoder did not report video dimensions and timebase")
    width, height = int(first[3]), int(first[4])
    if not 0 < width * height <= 3840 * 2160:
        raise ValueError("video frames require positive dimensions up to 4K")
    size = width * height * 3
    if limit is not None:
        command += ["-frames:v", str(limit)]
    command += output
    shards = []
    ordinal = 0
    with TemporaryFile(dir=publication.stage) as logs:
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=logs) as proc:
            try:
                while True:
                    with TemporaryFile(dir=publication.stage) as raw:
                        n = 0
                        for _ in range(shard_frames):
                            frame = proc.stdout.read(size)
                            if not frame:
                                break
                            if len(frame) != size:
                                raise ValueError("truncated RGB frame")
                            raw.write(frame)
                            n += 1
                        if not n:
                            break
                        raw.seek(0)
                        shard = publication.write_object(raw, ".rgb24")
                        shards.append({"start": ordinal, "count": n, **shard})
                        ordinal += n
                if proc.wait():
                    raise ValueError(
                        f"video decode failed for {path.name} (exit {proc.returncode})"
                    )
            except BaseException:
                proc.kill()
                raise
        logs.seek(0)
        rows = (match for line in logs if (match := _FRAME.search(line)) is not None)
        for shard in shards:
            timestamps = []
            for expected in range(shard["start"], shard["start"] + shard.pop("count")):
                row = next(rows, None)
                if row is None or (int(row[1]), int(row[3]), int(row[4])) != (
                    expected,
                    width,
                    height,
                ):
                    raise ValueError("decoder frame inventory changed geometry or ordinal")
                timestamps.append(int(row[2]))
            shard["pts"] = timestamps
        # showinfo can log one frame of filter lookahead when an output limit was requested.
        if limit is None and next(rows, None) is not None:
            raise ValueError("decoded pixel and timestamp counts differ")
    if ordinal == 0 or limit is not None and ordinal != limit:
        raise ValueError("video ended before its declared final frame")
    metadata = {"width": width, "height": height, "time_base": timebase[1].decode("ascii")}
    return metadata, shards, ordinal


def prepare_video(source, output, *, ffmpeg="ffmpeg", shard_frames=32):
    """Prepare RGB shards from a trailer or attributed episode list with owned splits."""
    if type(shard_frames) is not int or shard_frames < 1:
        raise ValueError("shard-frames must be a positive integer")
    source = Path(source)
    known = FIXTURES["trailer.mp4"]
    if source.suffix == ".json":
        specs = json.loads(source.read_text())
    else:
        actual = digest(source)
        fixture = actual == known["sha256"]
        specs = [{"id": source.stem, "path": source.name, "sha256": actual, "split": "train"}]
        if fixture:
            specs[0].update(frames=512, attribution=known["attribution"])
    version = subprocess.check_output([ffmpeg, "-version"], text=True).splitlines()[0]
    episodes = []
    brightness = {}
    with DatasetPublication(output) as pub:
        for spec in sorted(specs, key=lambda spec: spec["id"]):
            if not spec["id"] or any(e["id"] == spec["id"] for e in episodes):
                raise ValueError("video episode IDs must be unique and nonempty")
            path = source.parent / spec["path"]
            actual = digest(path)
            if actual != spec["sha256"]:
                raise ValueError(f"video source digest mismatch: {spec['id']}")
            limit = spec.get("frames")
            if limit is not None and (type(limit) is not int or limit < 1):
                raise ValueError("video frame limit must be a positive integer")
            metadata, shards, total = _decode_episode(
                pub, path, ffmpeg=ffmpeg, limit=limit, shard_frames=shard_frames
            )
            if actual == known["sha256"] and total == 512:
                fixture_digest = hashlib.sha256()
                frame_size = metadata["width"] * metadata["height"] * 3
                total_rgb, frame_id = 0, 0
                for shard in shards:
                    with (pub.root / shard["path"]).open("rb") as raw:
                        for _ in shard["pts"]:
                            frame = raw.read(frame_size)
                            fixture_digest.update(frame)
                            total_rgb += int(np.frombuffer(frame, dtype=np.uint8).sum())
                            frame_id += 1
                            if frame_id % 16 == 0:
                                brightness[f"{spec['id']}/{frame_id - 16}"] = int(
                                    total_rgb >= 128 * 16 * frame_size
                                )
                                total_rgb = 0
                if fixture_digest.hexdigest() != known["rgb24_sha256"]:
                    raise ValueError("video decoder produced unexpected pinned trailer bytes")
                splits = {"train": [0, 320], "validation": [320, 416], "test": [416, 512]}
            else:
                if spec["split"] not in ("train", "validation", "test"):
                    raise ValueError("unknown episode split")
                splits = {spec["split"]: [0, total]}
            episodes.append(
                {
                    "id": spec["id"],
                    "source_sha256": actual,
                    "attribution": spec.get("attribution"),
                    "stream": metadata,
                    "splits": splits,
                    "shards": shards,
                }
            )
        if not episodes:
            raise ValueError("video manifest contains no episodes")
        manifest = {
            "format": "jepa_media",
            "version": 1,
            "modality": "video",
            "episodes": episodes,
            "decoder": version,
            "rgb": "rgb24, no autorotate, display-order, native geometry",
        }
        if brightness:
            pub.publish(
                {
                    "format": "jepa_video_labels",
                    "version": 1,
                    "source_manifest_sha256": hashlib.sha256(json_bytes(manifest)).hexdigest(),
                    "task": "public_trailer_brightness",
                    "classes": 2,
                    "labels": brightness,
                },
                filename="labels.json",
            )
        return pub.publish(manifest)
