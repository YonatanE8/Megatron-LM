# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""X01: independently verify the public input bytes, splits and support."""

import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from tarfile import open as open_tar
from zipfile import ZipFile

import numpy as np
import pytest

from examples.jepa.prepare_series import prepare_weather
from examples.jepa.regular import RegularGridDataset
from examples.timeseries.data import TemporalDataset
from megatron.temporal_data.schema import SchemaError

MANIFEST = Path(__file__).resolve().parents[3] / "examples/jepa/fixtures/sources.json"
SOURCES = json.loads(MANIFEST.read_text())["files"]


def verify_images(path, expected):
    groups = defaultdict(set)
    with open_tar(path, mode="r|gz") as archive:
        for member in archive:
            name = PurePosixPath(member.name)
            if (
                member.isfile()
                and name.suffix.lower() == ".jpeg"
                and not name.name.startswith("._")
            ):
                _, split, label, _ = name.parts
                assert name not in groups[split, label]
                groups[split, label].add(name)
    train, validation, test = set(), set(), set()
    for (split, _), paths in groups.items():
        for ordinal, image in enumerate(sorted(paths)):
            if split == "train":
                (validation if ordinal % 10 == 0 else train).add(image)
            else:
                assert split == "val"
                test.add(image)
    assert [len(train), len(validation), len(test)] == expected["split_sizes"]
    assert len({image.parent.name for image in train}) == expected["classes"]


def verify_video(path, expected):
    decoder = os.environ.get("MEGATRON_JEPA_FFMPEG", "ffmpeg")
    version = subprocess.check_output([decoder, "-version"], text=True).splitlines()[0]
    assert version.startswith("ffmpeg version 7.1")
    width, height = expected["width"], expected["height"]
    bounds = expected["split_end_ordinals"]
    block_size = expected["block_size"]
    digest = hashlib.sha256()
    counts = [[0, 0] for _ in bounds]
    total = 0
    with subprocess.Popen(
        [
            decoder,
            "-nostdin",
            "-v",
            "error",
            "-threads",
            "1",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-frames:v",
            str(bounds[-1]),
            "-fps_mode",
            "passthrough",
            "-threads",
            "1",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-",
        ],
        stdout=subprocess.PIPE,
    ) as proc:
        for ordinal in range(bounds[-1]):
            frame = proc.stdout.read(width * height * 3)
            assert len(frame) == width * height * 3
            digest.update(frame)
            total += int(np.frombuffer(frame, dtype=np.uint8).sum())
            if (ordinal + 1) % block_size == 0:
                split = next(i for i, stop in enumerate(bounds) if ordinal < stop)
                counts[split][int(total >= 128 * block_size * width * height * 3)] += 1
                total = 0
        assert proc.stdout.read(1) == b""
        assert proc.wait() == 0
    assert digest.hexdigest() == expected["rgb24_sha256"]
    assert counts == expected["brightness_class_counts"]


def verify_weather(path, expected):
    with path.open(newline="") as source:
        rows = list(csv.DictReader(source))
    counts = Counter(row["date"] for row in rows)
    assert [date for date, count in counts.items() if count != 1] == [
        expected["duplicate_timestamp"]
    ]
    assert counts[expected["duplicate_timestamp"]] == 2
    values = [float(row["OT"]) for row in sorted(rows, key=lambda row: row["date"])]
    assert len(values) == sum(expected["split_sizes"])
    offset = 0
    for i, size in enumerate(expected["split_sizes"]):
        split = values[offset : offset + size]
        offset += size
        windows = [split[start : start + 320] for start in range(0, size - 319, 320)]
        assert split.count(-9999) == expected["sentinels_by_split"][i]
        assert len(windows) == expected["source_window_counts"][i]
        assert sum(-9999 not in window for window in windows) == expected["clean_window_counts"][i]


def verify_uci(path, expected):
    with ZipFile(path) as archive:
        raw = archive.read("household_power_consumption.txt")
    assert hashlib.sha256(raw).hexdigest() == expected["member_sha256"]
    header, *rows = raw.splitlines(keepends=True)
    first = next(i for i, row in enumerate(rows) if row.startswith(b"23/4/2007;00:00:00;"))
    last = next(i for i, row in enumerate(rows) if row.startswith(b"7/5/2007;00:00:00;"))
    excerpt = rows[first:last]
    assert len(excerpt) == sum(expected["split_sizes"])
    digest = hashlib.sha256(header)
    for row in excerpt:
        digest.update(row)
    assert digest.hexdigest() == expected["slice_sha256"]
    offset = 0
    for i, size in enumerate(expected["split_sizes"]):
        split = [row.strip().split(b";")[2:] for row in excerpt[offset : offset + size]]
        offset += size
        observed = [cells[0] not in (b"?", b"") for cells in split]
        assert sum(b"?" in cells or b"" in cells for cells in split) == expected["missing_rows"][i]
        starts = range(0, size - 69, 64)
        histories = [
            len({minute // 4 for minute in range(64) if observed[start + minute]}) >= 2
            for start in starts
        ]
        assert len(starts) == expected["candidate_histories"][i]
        assert sum(histories) == expected["eligible_histories"][i]
        assert (
            sum(observed[start + 69] for start in starts)
            == expected["eligible_five_minute_labels"][i]
        )


def input_root():
    root = os.environ.get("MEGATRON_JEPA_INPUT_ROOT")
    if not root:
        pytest.fail("X01 requires MEGATRON_JEPA_INPUT_ROOT with the four pinned fixture files")
    return Path(root)


@pytest.mark.parametrize(
    ("filename", "verify"),
    [
        ("imagenette.tgz", verify_images),
        ("trailer.mp4", verify_video),
        ("weather.csv", verify_weather),
        ("uci-household.zip", verify_uci),
    ],
)
def test_source_identities(filename, verify):
    path = input_root() / filename
    with path.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == SOURCES[filename]["sha256"]
    verify(path, SOURCES[filename])


@pytest.mark.parametrize("irregular", [False, True])
def test_uci_publication(tmp_path, irregular):
    archive = input_root() / "uci-household.zip"
    args = ["--source-format", "uci-household", "--source", str(archive)]
    if irregular:
        args.append("--irregular")
    command = [sys.executable, "-m", "examples.timeseries.prepare", *args, "--output"]
    output = tmp_path / "recovered"
    interrupt = """
import os, runpy, sys
def stop_before_manifest(event, args):
    if event == 'os.link' and str(args[1]).endswith('/manifest.json'):
        os._exit(77)
sys.addaudithook(stop_before_manifest)
runpy.run_module('examples.timeseries.prepare', run_name='__main__')
"""
    failed = subprocess.run(
        [sys.executable, "-c", interrupt, *command[3:], str(output)], check=False
    )
    assert failed.returncode == 77
    assert not (output / "manifest.json").exists()
    with ThreadPoolExecutor(2) as pool:
        results = [
            pool.submit(subprocess.run, [*command, str(output)], check=True) for _ in range(2)
        ]
        for result in results:
            result.result()
    manifest = output / "manifest.json"
    dataset = TemporalDataset(manifest)
    assert len(dataset) == 313
    duplicate = tmp_path / "duplicate"
    subprocess.run([*command, str(duplicate)], check=True)
    assert manifest.read_bytes() == (duplicate / "manifest.json").read_bytes()
    assert (output / "labels.json").read_bytes() == (duplicate / "labels.json").read_bytes()
    corrupted = tmp_path / "corrupted"
    shutil.copytree(output, corrupted)
    object_path = next(path for path in (corrupted / "objects").iterdir() if path.suffix == ".npy")
    with object_path.open("r+b") as stream:
        stream.write(b"corrupt!")
    with pytest.raises(SchemaError, match="hash mismatch"):
        TemporalDataset(corrupted / "manifest.json")


def test_weather_scaling_uses_complete_train_windows(tmp_path):
    from examples.jepa.config import read_profile
    from examples.jepa.weather_scaling import prepare

    source = Path(os.environ["MEGATRON_JEPA_INPUT_ROOT"]) / "weather.csv"
    original = prepare_weather(source, tmp_path / "original")
    scaling = prepare_weather(source, tmp_path / "scaling/input", train_window_stride=32)
    a, b = (json.loads(path.read_text()) for path in (original, scaling))
    assert (a["version"], b["version"], b["train_window_stride"]) == (1, 2, 32)
    for key in ("normalizer", "source_sha256", "values", "observed"):
        assert a[key] == b[key]
    for split in ("validation", "test"):
        assert a["splits"][split] == b["splits"][split]
    data = RegularGridDataset(scaling, "train")
    assert len(data) == 1040 and len(set(data.windows)) == len(data)
    for indices in ((), (3,), (8, 4, 8, len(data) - 1)):
        starts, patches = data.read_windows(indices)
        assert starts == tuple(data.windows[i] for i in indices)
        assert patches.shape == (len(indices), 10, 32)
        for row, i in enumerate(indices):
            np.testing.assert_array_equal(patches[row].numpy(), data[i][1].numpy())
    assert set(a["splits"]["train"]["windows"]).issubset(data.windows)
    for i, origin in enumerate(data.windows):
        assert data[i][0] == origin and data.observed[origin : origin + 320].all()
    prepare(tmp_path / "scaling", devices=4)
    for name, shape in (("reference", (1, 128, 2)), ("larger", (12, 768, 12))):
        for batch in (4, 8, 16, 32):
            cell = tmp_path / "scaling" / f"{name}-{batch}"
            control, candidate = (
                read_profile(cell / f"{arm}.yaml") for arm in ("control", "candidate")
            )
            assert not control.pop("vectorized") and candidate.pop("vectorized")
            assert candidate == control
            assert tuple(candidate[k] for k in ("layers", "width", "heads")) == shape
            assert (candidate["micro_batch"], candidate["global_batch"]) == (batch, 4 * batch)
            assert candidate["prefix_limit"] == 1024 and candidate["predictor_fp32"]
    for stride in (0, 321, True):
        with pytest.raises(ValueError, match="stride"):
            prepare_weather(source, tmp_path / "invalid", train_window_stride=stride)
    b["train_window_stride"] = 0
    scaling.write_text(json.dumps(b))
    with pytest.raises(ValueError, match="stride"):
        RegularGridDataset(scaling, "train")
