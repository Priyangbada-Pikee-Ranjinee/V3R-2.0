"""Command line for the worker: `--config` (Blender), `run` (terminal) and `probe` (stream check).

    python -m worker --config run_config.json
    python -m worker run --source flight.mp4 --detector models/yolo_rescue.onnx --set flight_altitude_m=60
    python -m worker probe --url rtmp://127.0.0.1/live/drone --timeout 5

This module does NOT implement pipeline stages; it parses arguments and starts Pipeline.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
from datetime import datetime
from pathlib import Path

from core.dataclasses import ErrorMessage
from core.settings import SettingsError
from worker.app import Pipeline
from worker.config import ConfigError, WorkerConfig, config_from_dict, load_config
from worker.live_settings import load_live_settings
from worker.publisher import Channel, protected_stdout
from worker.source import probe_stream


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, run the chosen command and return the exit code."""
    args = _parser().parse_args(argv)
    channel_stream = protected_stdout()
    if args.command == "probe":
        ok, message = probe_stream(args.url, args.timeout)
        channel_stream.write(json.dumps({"type": "probe", "ok": ok, "message": message}) + "\n")
        return 0 if ok else 1
    channel = Channel(channel_stream)
    try:
        config = load_config(Path(args.config)) if args.config else config_from_dict(_run_dict(args))
        live, snapshot = load_live_settings(config.settings)
    except (ConfigError, SettingsError, OSError, json.JSONDecodeError) as exc:
        channel.send(ErrorMessage(type(exc).__name__, str(exc), True))
        return 2
    stop = threading.Event()
    threading.Thread(target=_watch_stdin, args=(stop,), name="v3r-stdin", daemon=True).start()
    try:
        return Pipeline(config, live, snapshot, channel, stop).run()
    except KeyboardInterrupt:
        stop.set()
        return 0


def _watch_stdin(stop: threading.Event) -> None:
    """Set stop when the line 'stop' arrives or stdin closes (Blender quit)."""
    for line in sys.stdin:
        if line.strip() == "stop":
            break
    stop.set()


def _run_dict(args: argparse.Namespace) -> dict[str, object]:
    """Return a config dict built from `run` arguments."""
    overrides: dict[str, object] = {}
    for item in args.set or []:
        key, _, value = item.partition("=")
        overrides[key] = json.loads(value) if value[:1].isdigit() or value[:1] in "-[{" else value
    return {
        "source_kind": "stream" if args.stream else "file",
        "source": args.source,
        "runs_root": args.runs,
        "run_id": datetime.now().strftime("run_%Y%m%d_%H%M%S"),
        "detector_model": args.detector,
        "class_map": args.class_map,
        "recon_command": args.recon_command.split() if args.recon_command else None,
        "settings": overrides,
    }


def _parser() -> argparse.ArgumentParser:
    """Return the argument parser."""
    parser = argparse.ArgumentParser(prog="python -m worker", description="V3R Deja View + YOLO rescue worker")
    parser.add_argument("--config", help="run config JSON written by the Blender add-on")
    sub = parser.add_subparsers(dest="command")
    run = sub.add_parser("run", help="process a video file or stream from the terminal")
    run.add_argument("--source", required=True, help="video file path or stream URL")
    run.add_argument("--stream", action="store_true", help="treat --source as a live stream")
    run.add_argument("--detector", required=True, help="YOLO ONNX model path")
    run.add_argument("--class-map", default="", help="label -> category JSON (default worker/rescue_classes.json)")
    run.add_argument("--runs", default="runs", help="folder that receives the run folder")
    run.add_argument("--recon-command", default="", help="override the recon server command")
    run.add_argument("--set", action="append", help="setting override key=value (repeatable)")
    probe = sub.add_parser("probe", help="check a stream URL")
    probe.add_argument("--url", required=True)
    probe.add_argument("--timeout", type=float, default=5.0)
    return parser


__all__ = ["WorkerConfig", "main"]
