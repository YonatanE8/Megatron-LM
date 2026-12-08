# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Prepare public inputs before model or distributed initialization."""

import argparse
from pathlib import Path

IMAGE = ("lejepa_image",)
VIDEO = ("levjepa_video_v1", "levjepa_video_v2", "levjepa_video_v16")
REGULAR = ("ts_jepa_weather",)
TEMPORAL = ("lejepa_temporal", "levjepa_temporal", "shared_temporal_forecast")


def main():
    """Dispatch attributed sources to the selected immutable format."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", choices=IMAGE + VIDEO + REGULAR + TEMPORAL, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--sentinel-preserving", action="store_true")
    parser.add_argument("--weather-train-stride", type=int, metavar="ROWS")
    parser.add_argument("--irregular", action="store_true")
    args = parser.parse_args()
    if args.weather_train_stride is not None and args.recipe not in REGULAR:
        parser.error("--weather-train-stride requires the Weather recipe")
    if args.recipe in IMAGE:
        from examples.jepa.prepare_media import prepare_images

        result = prepare_images(args.source, args.output)
    elif args.recipe in VIDEO:
        from examples.jepa.prepare_media import prepare_video

        result = prepare_video(args.source, args.output, ffmpeg=args.ffmpeg)
    elif args.recipe in REGULAR:
        from examples.jepa.prepare_series import prepare_weather

        result = prepare_weather(
            args.source,
            args.output,
            preserve_sentinel=args.sentinel_preserving,
            train_window_stride=(
                320 if args.weather_train_stride is None else args.weather_train_stride
            ),
        )
    else:
        from examples.jepa.prepare_series import prepare_temporal

        result = prepare_temporal(args.source, args.output, irregular=args.irregular)
    print(result)


if __name__ == "__main__":
    main()
