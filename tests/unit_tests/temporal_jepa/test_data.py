# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Observation and publication tests exercising the offline preparation entry point."""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from examples.timeseries.data import TemporalDataset, digest
from examples.timeseries.prepare import prepare_events, prepare_uci
from megatron.temporal_data.schema import ChannelSpec, SchemaError, Window


def source_dir(path, value=2.5):
    """Write unsorted wire input with a retransmission, a true zero and a missing row."""
    path.mkdir()
    registry = {
        "major": 1,
        "time_unit": "us",
        "flags": ["q0"],
        "canonical_units": ["1", "V"],
        "channels": [
            asdict(ChannelSpec(i, 1, kind, unit, kind, "event", "target", str(i), "s"))
            for i, kind, unit in [(1, "continuous", "V"), (2, "binary", "1")]
        ],
    }
    (path / "registry.json").write_text(json.dumps(registry))
    windows = [
        Window("d", "a", "", "r", "A", 0, 200, 120, "train"),
        Window("d", "b", "", "s", "B", 0, 200, 120, "test"),
    ]
    (path / "windows.jsonl").write_text("".join(json.dumps(asdict(w)) + "\n" for w in windows))
    (path / "events.csv").write_text(
        "dataset_id,entity_id,encounter_id,record_id,channel_id,event_time_us,"
        "available_time_known,available_time_us,source_seq,observed,value,flag_known.q0,flag_value.q0\n"
        "d,a,,r,2,140,1,140,0,0,,0,1\n"
        "d,a,,r,2,0,1,0,0,1,0,1,0\n"
        f"d,a,,r,1,0,0,,1,1,{value},0,1\n"
        "d,a,,r,2,0,1,0,0,1,0,1,0\n"
        "d,a,,r,1,200,1,200,3,1,4,0,0\n"
    )
    (path / "availability.csv").write_text(
        "dataset_id,record_id,channel_id,start_us,end_us,state,issued_us,source_seq\n"
        "d,r,2,0,200,available,110,0\nd,r,2,0,200,unavailable,130,1\n"
    )
    return path


def test_typed_observations_round_trip(tmp_path):
    manifest = prepare_events(source_dir(tmp_path / "src"), tmp_path / "out")
    ds = TemporalDataset(manifest)
    a, b = ds[0], ds[1]
    np.testing.assert_array_equal(a.events.event_time_us, [0, 0, 140])
    np.testing.assert_array_equal(a.events.channel_id, [1, 2, 2])
    np.testing.assert_array_equal(a.events.value, [2.5, 0, 0])
    np.testing.assert_array_equal(a.events.observed, [True, True, False])
    np.testing.assert_array_equal(a.events.available_time_known, [False, True, True])
    np.testing.assert_array_equal(a.events.flag_value[:, 0], [False] * 3)
    np.testing.assert_array_equal(a.events.flag_known[:, 0], [False, True, False])
    assert ds.channel_status(a.window, 2, 0) == "available"
    assert ds.channel_status(b.window, 2, 0) == "unknown"
    assert ds.channels[2].unit == "1" and a.events.value.dtype == np.dtype("<f4")
    assert b.events.flag_known.shape == (0, 1) and not a.events.value.flags.writeable
    assert isinstance(ds.records[("d", "r")].value, np.memmap)
    assert ds.normalizer["1"]["mean"] == 3.25


def cli(source, output):
    return [
        sys.executable,
        "-m",
        "examples.timeseries.prepare",
        "--source-format",
        "events-v1",
        "--source",
        str(source),
        "--output",
        str(output),
    ]


def test_clock_order_and_atomic_publication(tmp_path):
    src = source_dir(tmp_path / "source")
    other = source_dir(tmp_path / "other", 9)
    out = tmp_path / "interrupted"
    # Stop after real object links have completed, immediately before the publication syscall.
    script = """import sys, os, runpy
def stop(event,args):
    if event == 'os.link' and str(args[1]).endswith('/manifest.json'):
        os._exit(77)
sys.addaudithook(stop)
runpy.run_module('examples.timeseries.prepare',run_name='__main__')
"""
    assert (
        subprocess.run([sys.executable, "-c", script, *cli(src, out)[3:]], check=False).returncode
        == 77
    )
    assert any((out / "objects").iterdir()) and not (out / "manifest.json").exists()
    assert len(TemporalDataset(prepare_events(src, out))) == 2
    for pair, expected in [((src, src), [0, 0]), ((src, other), [0, 1])]:
        target = tmp_path / f"race-{sum(expected)}"
        with ThreadPoolExecutor(2) as pool:
            results = list(
                pool.map(lambda s: subprocess.run(cli(s, target), capture_output=True), pair)
            )
        assert sorted(r.returncode for r in results) == expected
        ds = TemporalDataset(target / "manifest.json")
        assert ds[0].events.value[0] in (2.5, 9.0)
        if sum(expected):
            assert b"immutable version collision" in next(r.stderr for r in results if r.returncode)


@pytest.mark.parametrize(
    "issue",
    [
        "binary",
        "nan",
        "infinity",
        "duplicate",
        "unit",
        "channel",
        "overflow",
        "version",
        "entity",
        "availability",
    ],
)
def test_reject_invalid_source(tmp_path, issue):
    src = source_dir(tmp_path / "src")
    registry = json.loads((src / "registry.json").read_text())
    if issue in ("unit", "channel", "version"):
        if issue == "unit":
            registry["channels"][0]["source_unit"] = "mV"
        elif issue == "channel":
            registry["channels"][0]["channel_id"] = 2
        else:
            registry["major"] = 2
        (src / "registry.json").write_text(json.dumps(registry))
    elif issue == "entity":
        path = src / "windows.jsonl"
        path.write_text(path.read_text().replace('"entity_id": "b"', '"entity_id": "a"'))
    else:
        rows = {
            "binary": "2,190,1,190,0,1,0.1",
            "nan": "1,190,1,190,0,1,nan",
            "infinity": "1,190,1,190,0,1,inf",
            "duplicate": "2,0,1,0,0,1,1",
            "overflow": "1,9223372036854775808,0,,0,0,",
            "availability": "1,3,1,2,0,1,0",
        }
        with (src / "events.csv").open("a") as f:
            f.write(f"d,a,,r,{rows[issue]},0,0\n")
    with pytest.raises(SchemaError):
        prepare_events(src, tmp_path / "output")
    assert not (tmp_path / "output/manifest.json").exists()


@pytest.mark.parametrize("issue", ["hash", "truncated", "unsafe", "shape", "offsets"])
def test_reject_corrupt_dataset(tmp_path, issue):
    path = prepare_events(source_dir(tmp_path / "src"), tmp_path / "out")
    m = json.loads(path.read_text())
    desc = m["records"][0]["columns"]["value"]
    if issue == "hash":
        desc["sha256"] = "0" * 64
    elif issue == "truncated":
        (path.parent / desc["path"]).write_bytes(b"")
    elif issue == "unsafe":
        desc["path"] = "../src/registry.json"
    elif issue == "shape":
        desc["shape"] = [22]
    else:
        m["record_offsets"] = m["records"][0]["columns"]["event_time_us"]
    path.write_text(json.dumps(m))
    with pytest.raises(SchemaError):
        TemporalDataset(path)


@pytest.mark.parametrize("irregular", [False, True])
def test_measured_data_round_trip(tmp_path, irregular):
    archive = os.environ.get("MEGATRON_UCI_HOUSEHOLD_ZIP")
    if archive is None:
        pytest.skip("provision the public UCI archive and set MEGATRON_UCI_HOUSEHOLD_ZIP")
    path = prepare_uci(Path(archive), tmp_path / "data", irregular)
    ds = TemporalDataset(path)
    summary = ds.manifest["provenance"]["summary"]
    assert [
        tuple(
            summary[s][k]
            for k in ("rows", "missing_rows", "windows", "eligible_histories", "eligible_labels")
        )
        for s in ("train", "validation", "test")
    ] == [(10080, 2859, 157, 113, 112), (4320, 864, 67, 54, 54), (5760, 0, 89, 89, 89)]
    events = ds.records[("uci-235", "meter")]
    for cid, mod, keep in [(2, 7, {0, 1, 4}), (4, 11, {0})]:
        ticks = events.event_time_us[events.channel_id == cid]
        np.testing.assert_array_equal(
            ticks, [i * 60_000_000 for i in range(20160) if not irregular or i % mod in keep]
        )
    readings = events.value[events.channel_id == 5]
    binary = events.value[events.channel_id == 7]
    np.testing.assert_array_equal(binary, readings > 0)
    np.testing.assert_array_equal(
        events.observed[events.channel_id == 5], events.observed[events.channel_id == 7]
    )
    assert ds.channels[5].family == ds.channels[7].family
    labels = json.loads((path.parent / "labels.json").read_text())
    assert labels["manifest_sha256"] == digest(path)
    assert len(labels["labels"]) == len(ds) == 313


def test_additive_minor_fields_and_optional_availability(tmp_path):
    source = source_dir(tmp_path / "src")
    index = source / "windows.jsonl"
    windows = [json.loads(row) for row in index.read_text().splitlines()]
    for window in windows:
        del window["encounter_id"]
        window["annotation"] = "v1 minor extension"
    index.write_text("".join(json.dumps(w) + "\n" for w in windows))
    path = prepare_events(source, tmp_path / "v1")
    manifest = json.loads(path.read_bytes())
    manifest["minor"] = 1
    manifest["optional_metadata"] = {"reader_hint": 2}
    del manifest["availability"]
    replay = path.with_name("compatible.json")
    replay.write_text(json.dumps(manifest))
    data = TemporalDataset(replay)
    assert data[0].window.encounter_id == ""
    assert data.channel_status(data[0].window, 2, 0) == "unknown"
    np.testing.assert_array_equal(data[0].events.value, [2.5, 0, 0])
    with pytest.raises(SchemaError, match="missing window field origin_us"):
        Window.from_mapping({k: v for k, v in windows[0].items() if k != "origin_us"})


def test_supplied_split_groups_and_ambiguous_availability(tmp_path):
    src = source_dir(tmp_path / "src")
    (src / "splits.json").write_text(
        json.dumps(
            {
                "mode": "entity",
                "entity_groups": [
                    {"dataset_id": "d", "entity_id": name, "group_id": "public-group"}
                    for name in ("a", "b")
                ],
            }
        )
    )
    with pytest.raises(SchemaError, match="entity crosses splits"):
        prepare_events(src, tmp_path / "alias")
    (src / "splits.json").write_text('{"mode":"entity"}')
    with (src / "availability.csv").open("a") as f:
        f.write("d,r,2,5,15,unavailable,110,0\n")
    with pytest.raises(SchemaError, match="overlapping availability"):
        prepare_events(src, tmp_path / "ambiguous")


def test_external_sort_crosses_batch_boundary_with_exact_retransmission(tmp_path):
    src = source_dir(tmp_path / "source")
    csv = src / "events.csv"
    header = csv.read_text().splitlines()[0]

    def line(i):
        return f"d,a,,r,1,0,1,0,{i},1,{i},1,0\n"

    with csv.open("w") as stream:
        stream.write(header + "\n")
        stream.writelines(line(i) for i in reversed(range(8201)))
        stream.write(line(8192))
    ds = TemporalDataset(prepare_events(src, tmp_path / "out"))
    e = ds[0].events
    np.testing.assert_array_equal(e.source_seq, np.arange(8201))
    np.testing.assert_array_equal(e.value, np.arange(8201, dtype=np.float32))
    assert e.flag_known.all() and not e.flag_value.any()


def test_register_fallback_scale_in_immutable_normalizer(tmp_path):
    source = source_dir(tmp_path / "source")
    path = source / "registry.json"
    registry = json.loads(path.read_text())
    for invalid in ({"2": 1.0}, {"9": 1.0}, {"1": 0.0}):
        registry["unseen_channel_scales"] = invalid
        path.write_text(json.dumps(registry))
        with pytest.raises(SchemaError, match="fallback scale"):
            prepare_events(source, tmp_path / "rejected")
    registry["unseen_channel_scales"] = {"1": 0.5}
    path.write_text(json.dumps(registry))
    dataset = TemporalDataset(prepare_events(source, tmp_path / "published"))
    assert dataset.normalizer["1"]["fallback_scale"] == 0.5
    assert "fallback_scale" not in dataset.normalizer["2"]


@pytest.mark.parametrize(
    "field,value", [("count", -1), ("unit", "kW"), ("scale", 0), ("mean", None)]
)
def test_reject_semantically_invalid_normalizer_even_when_hash_matches(tmp_path, field, value):
    path = prepare_events(source_dir(tmp_path / "src"), tmp_path / "out")
    manifest = json.loads(path.read_text())
    desc = manifest["normalizer"]
    obj = path.parent / desc["path"]
    normalizer = json.loads(obj.read_text())
    normalizer["1"][field] = value
    obj.write_text(json.dumps(normalizer))
    desc.update(sha256=digest(obj), bytes=obj.stat().st_size)
    path.write_text(json.dumps(manifest))
    with pytest.raises(SchemaError, match="normalizer"):
        TemporalDataset(path, lazy_records=True)


@pytest.mark.parametrize("invalid_version", [True, "1", 1.0])
def test_registry_and_manifest_require_integer_version(tmp_path, invalid_version):
    source = source_dir(tmp_path / "source")
    manifest = prepare_events(source, tmp_path / "data")
    content = json.loads(manifest.read_bytes())
    content["major"] = invalid_version
    altered = manifest.with_name("altered.json")
    altered.write_text(json.dumps(content))
    with pytest.raises(SchemaError):
        TemporalDataset(altered)
    registry_path = source / "registry.json"
    registry = json.loads(registry_path.read_bytes())
    registry["major"] = invalid_version
    registry_path.write_text(json.dumps(registry))
    with pytest.raises(SchemaError):
        prepare_events(source, tmp_path / "invalid")
    assert not (tmp_path / "invalid" / "manifest.json").exists()
