# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Content-addressed publication and verification for JEPA datasets."""

import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from examples.timeseries.data import _checked_path, _describe, _fsync_dir, _link, json_bytes


class DatasetPublication:
    """Publish a complete manifest only after all verified objects are durable."""

    def __init__(self, root):
        self.root = Path(root)

    def __enter__(self):
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "objects").mkdir(exist_ok=True)
        self.temp = TemporaryDirectory(dir=self.root)
        self.stage = Path(self.temp.name)
        return self

    def __exit__(self, *exc):
        self.temp.cleanup()

    def write_object(self, stream, suffix):
        """Atomically install one object from a bounded binary stream."""
        path = self.stage / f"payload{suffix}"
        with path.open("xb") as target:
            shutil.copyfileobj(stream, target, length=1024 * 1024)
            target.flush()
            os.fsync(target.fileno())
        info = _describe(path)
        info["path"] = f"objects/{info['sha256']}{suffix}"
        _link(path, self.root / info["path"], info["sha256"])
        path.unlink()
        return info

    def publish(self, manifest, *, filename="manifest.json"):
        """Link the complete manifest, converging with an identical parallel writer."""
        if Path(filename).name != filename or not filename.endswith(".json"):
            raise ValueError("manifest filename must be a JSON basename")
        _fsync_dir(self.root / "objects")
        path = self.stage / filename
        with path.open("xb") as stream:
            stream.write(json_bytes(manifest))
            stream.flush()
            os.fsync(stream.fileno())
        destination = self.root / filename
        _link(path, destination, _describe(path)["sha256"])
        _fsync_dir(self.root)
        return destination


def checked_object(path, descriptor):
    """Open only a checksummed file inside the manifest's object directory."""
    if Path(descriptor["path"]).parent != Path("objects"):
        raise ValueError("dataset shard must name one object under objects/")
    return _checked_path(Path(path).parent, descriptor)
