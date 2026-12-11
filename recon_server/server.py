"""3D reconstruction server (Solv3R or Deja View): JSON requests on stdin, JSON replies on stdout.

    python -m recon_server --backend solv3r --device directml --image-size 504 --preset S4
    python -m recon_server --backend dvlt --device directml --checkpoint nvidia/dvlt --image-size 448 --steps 8
    python -m recon_server --selftest path/to/frames_or_video.mp4 --device directml

Protocol (one JSON object per line): first reply {"event": "ready", ...} or {"event": "error"};
then per request {"op": "reconstruct", "window", "frames", "out"} a reply {"event": "result",
"window", "ok", "file" | "error", "ms"}. The bare line "stop" ends the server.
This module does NOT align windows or know anything about detections.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import IO

import cv2
import numpy as np

from recon_server.dvlt_runner import DvltRunner, RunnerError
from recon_server.solv3r_runner import Solv3RRunner

Runner = DvltRunner | Solv3RRunner
DEFAULT_CHECKPOINTS = {"solv3r": "jgkwak/solv3r", "dvlt": "nvidia/dvlt"}

_SERVER_ERRORS = (RunnerError, RuntimeError, ValueError, OSError, KeyError)


def main(argv: list[str] | None = None) -> int:
    """Run the server (or the self-test) and return the exit code."""
    args = _parser().parse_args(argv)
    out = _protected_stdout()
    start = time.perf_counter()
    try:
        runner = make_runner(args)
    except _SERVER_ERRORS as exc:
        _reply(out, {"event": "error", "error": f"{type(exc).__name__}: {exc}"})
        return 2
    load_ms = (time.perf_counter() - start) * 1000.0
    if args.selftest:
        return _selftest(runner, Path(args.selftest), args.frames, out, load_ms)
    _reply(out, {"event": "ready", "device": runner.device_label, "load_ms": round(load_ms)})
    for line in sys.stdin:
        text = line.strip()
        if text == "stop":
            break
        if text:
            _reply(out, _handle(runner, text))
    return 0


def make_runner(args: argparse.Namespace) -> Runner:
    """Return the runner for the chosen backend (raises RunnerError when it cannot load)."""
    checkpoint = args.checkpoint or DEFAULT_CHECKPOINTS[args.backend]
    if args.backend == "solv3r":
        return Solv3RRunner(args.device, checkpoint, args.image_size, args.preset)
    return DvltRunner(args.device, checkpoint, args.image_size, args.steps)


def _handle(runner: Runner, text: str) -> dict[str, object]:
    """Return the reply for one request line; failures become ok=false replies, never a crash."""
    start = time.perf_counter()
    window: object = None
    try:
        request = json.loads(text)
        window = request.get("window")
        if request.get("op") != "reconstruct":
            raise ValueError(f"unknown op {request.get('op')!r}")
        arrays = runner.reconstruct([str(p) for p in request["frames"]])
        out_path = Path(request["out"])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = out_path.with_name(out_path.stem + ".partial.npz")
        np.savez(temporary, **arrays)  # type: ignore[arg-type]
        os.replace(temporary, out_path)
        reply: dict[str, object] = {"event": "result", "window": window, "ok": True, "file": str(out_path)}
    except (*_SERVER_ERRORS, json.JSONDecodeError) as exc:
        reply = {"event": "result", "window": window, "ok": False, "error": f"{type(exc).__name__}: {exc}"}
    reply["ms"] = round((time.perf_counter() - start) * 1000.0)
    return reply


def _selftest(runner: Runner, source: Path, count: int, out: IO[str], load_ms: float) -> int:
    """Reconstruct `count` frames from a folder or video twice and report load and window times."""
    frames = sorted(str(p) for p in source.glob("*.jpg")) if source.is_dir() else _sample_video(source, count)
    frames = frames[:count]
    if len(frames) < 2:
        _reply(out, {"event": "error", "error": f"need at least 2 frames from {source}"})
        return 2
    first = runner.warm_up(frames)
    second = runner.warm_up(frames)
    _reply(
        out,
        {
            "event": "selftest",
            "device": runner.device_label,
            "backend": type(runner).__name__,
            "frames": len(frames),
            "load_ms": round(load_ms),
            "first_window_ms": round(first),
            "second_window_ms": round(second),
        },
    )
    return 0


def _sample_video(path: Path, count: int) -> list[str]:
    """Return `count` evenly spaced frames of a video written as JPEGs in a temporary folder."""
    capture = cv2.VideoCapture(str(path))
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    folder = Path(tempfile.mkdtemp(prefix="v3r_selftest_"))
    paths = []
    for number, index in enumerate(np.linspace(0, max(total - 1, 0), count).astype(int)):
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, image = capture.read()
        if ok:
            paths.append(str(folder / f"frame_{number:03d}.jpg"))
            cv2.imwrite(paths[-1], image)
    capture.release()
    return paths


def _protected_stdout() -> IO[str]:
    """Return a stream on the real stdout and point fd 1 at stderr so library prints stay off it."""
    sys.stdout.flush()
    original = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return os.fdopen(original, "w", encoding="utf-8", buffering=1)


def _reply(out: IO[str], payload: dict[str, object]) -> None:
    """Write one JSON reply line."""
    out.write(json.dumps(payload) + "\n")
    out.flush()


def _parser() -> argparse.ArgumentParser:
    """Return the argument parser."""
    parser = argparse.ArgumentParser(prog="python -m recon_server", description="3D reconstruction server")
    parser.add_argument("--backend", default="solv3r", choices=("solv3r", "dvlt"))
    parser.add_argument("--device", default="directml", choices=("directml", "cuda", "cpu"))
    parser.add_argument("--checkpoint", default="", help="HF repo id or local weights (default per backend)")
    parser.add_argument("--image-size", type=int, default=504, help="long side in px, multiple of 14")
    parser.add_argument("--steps", type=int, default=8, help="Deja View loop steps K")
    parser.add_argument("--preset", default="S4", choices=("S4", "L4", "L8"), help="Solv3R streaming preset")
    parser.add_argument("--selftest", default="", help="folder of JPEGs or a video: time one window and exit")
    parser.add_argument("--frames", type=int, default=8, help="frames per self-test window")
    return parser
