# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Read admitted images and video windows with bounded per-sample allocation."""

import json
from bisect import bisect_right
from itertools import groupby
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from examples.jepa.dataset import checked_object
from examples.timeseries.data import digest

SPLITS = {"train", "validation", "test"}


class MediaReader:
    """Local image and episode handles opened lazily for a single data owner."""

    def __init__(self, manifest, modality):
        self.manifest = Path(manifest)
        self.document = json.loads(self.manifest.read_text())
        if (
            self.document.get("format") != "jepa_media"
            or type(self.document.get("version")) is not int
            or self.document["version"] != 1
            or self.document.get("modality") != modality
        ):
            raise ValueError(f"expected a version-one JEPA {modality} manifest")
        self.version = digest(self.manifest)
        self.verified_objects = {}

    def path(self, descriptor):
        """Check an object once on the worker that first owns a corresponding sample."""
        key = (descriptor["path"], descriptor["sha256"], descriptor["bytes"])
        if key not in self.verified_objects:
            self.verified_objects[key] = checked_object(self.manifest, descriptor)
        return self.verified_objects[key]


class ImageDataset(MediaReader):
    """Read a labeled or unlabeled JPEG/PNG inventory in stable sample order."""

    def __init__(self, manifest, split):
        super().__init__(manifest, "image")
        if split not in SPLITS:
            raise ValueError("unknown image split")
        records = self.document["records"]
        if len({r["id"] for r in records}) != len(records):
            raise ValueError("duplicate image identities")
        self.records = sorted((r for r in records if r["split"] == split), key=lambda r: r["id"])

    def __len__(self):
        return len(self.records)

    def key(self, index):
        """Return the scheduled object identity without decoding pixels."""
        return self.records[index]["id"]

    def __getitem__(self, index):
        record = self.records[index]
        with Image.open(self.path(record)) as image:
            decoded = ImageOps.exif_transpose(image).convert("RGB")
        if list(decoded.size) != record["size"]:
            raise ValueError(f"decoded image dimensions differ for {record['id']}")
        return record["id"], np.asarray(decoded), record.get("label")


class ClipDataset(MediaReader):
    """Read any legal clip by source episode and absolute display ordinal."""

    def __init__(
        self,
        manifest,
        split,
        *,
        frames,
        stride=1,
        start_step=1,
        max_clip_bytes=512 << 20,
        reuse_shard_handle=False,
    ):
        super().__init__(manifest, "video")
        if split not in SPLITS or any(
            type(x) is not int or x < 1 for x in (frames, stride, start_step, max_clip_bytes)
        ):
            raise ValueError("clip split and geometry must be valid")
        self.split, self.frames, self.stride, self.start_step = split, frames, stride, start_step
        self.max_clip_bytes = max_clip_bytes
        self.reuse_shard_handle = reuse_shard_handle
        self.episodes = {}
        self.starts = {}
        self.index_episodes = []
        self.index_offsets = [0]
        for episode in sorted(self.document["episodes"], key=lambda e: e["id"]):
            key = episode["id"]
            if key in self.episodes:
                raise ValueError("duplicate video episode identity")
            width, height = (episode["stream"][axis] for axis in ("width", "height"))
            if any(type(x) is not int or x < 1 for x in (width, height)):
                raise ValueError("invalid RGB dimensions")
            if width * height * 3 * frames > max_clip_bytes:
                raise ValueError("RGB clip exceeds the configured byte limit")
            cursor = 0
            for shard in episode["shards"]:
                pts = shard["pts"]
                if (
                    not pts
                    or shard["start"] != cursor
                    or any(type(value) is not int for value in pts)
                    or shard["bytes"] != len(pts) * width * height * 3
                ):
                    raise ValueError("invalid video shard frame inventory")
                cursor += len(pts)
            previous = 0
            for start, stop in sorted(episode["splits"].values()):
                if (
                    type(start) is not int
                    or type(stop) is not int
                    or not previous <= start < stop <= cursor
                ):
                    raise ValueError("overlapping or invalid video split")
                previous = stop
            self.episodes[key] = episode
            self.starts[key] = [shard["start"] for shard in episode["shards"]]
            if split in episode["splits"]:
                start, stop = episode["splits"][split]
                count = len(range(start, stop - (frames - 1) * stride, start_step))
                if count:
                    self.index_episodes.append(key)
                    self.index_offsets.append(self.index_offsets[-1] + count)

    def __len__(self):
        return self.index_offsets[-1]

    def key(self, index):
        """Map a compact index to a real episode and independent original start ordinal."""
        if not 0 <= index < len(self):
            raise IndexError("clip index outside the split")
        slot = bisect_right(self.index_offsets, index) - 1
        episode = self.index_episodes[slot]
        start = self.episodes[episode]["splits"][self.split][0]
        return episode, start + (index - self.index_offsets[slot]) * self.start_step

    def read(self, episode, start, *, frames=None, stride=None):
        """Return canonical RGB and original PTS for a requested in-split clip."""
        frames = self.frames if frames is None else frames
        stride = self.stride if stride is None else stride
        if any(type(x) is not int or x < 1 for x in (frames, stride)):
            raise ValueError("clip geometry must be positive integers")
        entry = self.episodes[episode]
        start_bound, stop_bound = entry["splits"][self.split]
        if (
            type(start) is not int
            or not start_bound <= start <= start + (frames - 1) * stride < stop_bound
        ):
            raise ValueError("clip crosses its split boundary")
        width, height = entry["stream"]["width"], entry["stream"]["height"]
        size = width * height * 3
        if size * frames > self.max_clip_bytes:
            raise ValueError("RGB clip exceeds the configured byte limit")
        buffer = np.empty((frames, height, width, 3), dtype=np.uint8)
        pts = []

        def read_frame(stream, shard, i, ordinal):
            offset = ordinal - shard["start"]
            stream.seek(offset * size)
            received = stream.readinto(memoryview(buffer[i]).cast("B"))
            if received != size:
                raise ValueError("RGB shard was truncated after its integrity check")
            pts.append(shard["pts"][offset])

        ordinals = range(start, start + frames * stride, stride)
        shard_index = self.starts[episode]
        if self.reuse_shard_handle:
            for index, rows in groupby(
                enumerate(ordinals), key=lambda row: bisect_right(shard_index, row[1]) - 1
            ):
                shard = entry["shards"][index]
                with self.path(shard).open("rb") as stream:
                    for i, ordinal in rows:
                        read_frame(stream, shard, i, ordinal)
        else:
            for i, ordinal in enumerate(ordinals):
                shard = entry["shards"][bisect_right(shard_index, ordinal) - 1]
                with self.path(shard).open("rb") as stream:
                    read_frame(stream, shard, i, ordinal)
        return buffer, tuple(pts)

    def __getitem__(self, index):
        key = self.key(index)
        return key, *self.read(*key)
