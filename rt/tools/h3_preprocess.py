#!/usr/bin/env python3
"""MiniMax-H3 media preprocessing with FFmpeg (external, no libav linkage).

The native `rt` executable does not link FFmpeg.  An external caller runs this
script first and then calls `rt` with the produced media pack:

    python3 rt/tools/h3_preprocess.py --request request.json --out media_pack
    rt/build/rt --encode-phase --media-pack media_pack ...

What this script does (all media decode/resize/resample goes through the
`ffmpeg`/`ffprobe` binaries):

  * images  : references are put on the H3 image-reference canvas (short edge
              2048, 32-aligned, LANCZOS), no area cap; fl2va keyframes are
              prepared on the resolved target canvas (first stretched, follower
              cover-cropped);
  * videos  : decode at 24 fps, truncate to the target frame count, resize to
              the H3 canvas (short edge 768, area <= 768*1344, LANCZOS), write
              the 24 fps frames for the video VAE; sample at 2 fps and apply
              the Qwen3VL processor's smart_resize for the conditioner;
  * audio   : truncate at the source rate to the target duration, upmix mono
              to stereo (repeating the channel), resample once to 32 kHz;
  * target  : 24 fps, 17n+5 frame snap, 32-aligned canvas; aspect_ratio="auto"
              uses the first fl2va keyframe's display ratio, or 16:9 for
              t2va/ref2va;
  * manifest: target geometry, per-condition media metadata, grids, block
              timestamps, presentation order (Audio label before a video with a
              soundtrack, per-modality ordinals), file hashes and provenance.

The request schema is the MiniMax-H3 canonical request (`minimax_h3.request/v1`)
subset: prompt, ordered conditions and target.  See TODO_20 and MEDIA_PACK.md.
"""
from __future__ import annotations

import argparse
import array
import hashlib
import json
import math
import mmap
import subprocess
import sys
import tempfile
from pathlib import Path

SCHEMA_REQUEST = "minimax_h3.request/v1"
SCHEMA_MEDIA = "minimax_h3.media/v1"

FPS = 24
SAMPLE_FPS = 2.0
PATCH = 16
TEMPORAL_PATCH = 2
MERGE = 2
CANVAS_MULTIPLE = 32
CANVAS_SHORT_EDGE = 768
CANVAS_MAX_PIXELS = 768 * 1344
REFERENCE_IMAGE_SHORT_EDGE = 2048
IMAGE_MIN_PIXELS = 65536
IMAGE_MAX_PIXELS = 16777216
VIDEO_MIN_PIXELS = 4096
VIDEO_MAX_PIXELS = 25165824
AUDIO_SAMPLE_RATE = 32000


class PreprocessError(RuntimeError):
    pass


def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        tail = (proc.stderr or "").strip().splitlines()[-4:]
        raise PreprocessError(
            "command failed: " + " ".join(cmd) + "\n" + "\n".join(tail)
        )
    return proc


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ffprobe(path: Path) -> dict:
    proc = _run(
        [
            "ffprobe",
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_streams",
            "-show_format",
            str(path),
        ]
    )
    return json.loads(proc.stdout)


def _rotation(stream: dict) -> float:
    rot = 0.0
    for side in stream.get("side_data_list") or []:
        if "rotation" in side:
            rot = float(side["rotation"])
    tags = stream.get("tags") or {}
    if "rotate" in tags:
        rot = float(tags["rotate"])
    return rot


def _oriented_dims(stream: dict) -> tuple[int, int]:
    width, height = int(stream["width"]), int(stream["height"])
    if abs(int(round(_rotation(stream)))) % 180 == 90:
        width, height = height, width
    return width, height


def _parse_rational(value: str | None) -> float | None:
    if not value:
        return None
    num, _, den = value.partition("/")
    try:
        n = int(num)
        d = int(den) if den else 1
    except ValueError:
        return None
    if n == 0 or d == 0:
        return None
    return n / d


def _video_fps(stream: dict) -> float:
    for key in ("avg_frame_rate", "r_frame_rate"):
        fps = _parse_rational(stream.get(key))
        if fps:
            return fps
    raise PreprocessError("video stream has no usable frame rate")


def _first_stream(streams: list[dict], kind: str) -> dict | None:
    for stream in streams:
        if stream.get("codec_type") == kind:
            return stream
    return None


def align_frame_count(frame_count: int) -> int:
    """Snap up to the 17n+5 frame boundary (SGLang time_request.py)."""
    if frame_count <= 0:
        return 1
    current = int(frame_count)
    return current + (5 - current) % 17


def parse_aspect_ratio(value: str) -> tuple[float, float]:
    if not isinstance(value, str) or ":" not in value:
        raise PreprocessError(
            f"target.aspect_ratio must look like '16:9', got {value!r}"
        )
    w, _, h = value.partition(":")
    try:
        width, height = float(w), float(h)
    except ValueError as exc:
        raise PreprocessError(f"bad target.aspect_ratio {value!r}") from exc
    if width <= 0 or height <= 0:
        raise PreprocessError(f"bad target.aspect_ratio {value!r}")
    return width, height


def resolve_canvas_size(
    aspect_width: float,
    aspect_height: float,
    short_edge: int = CANVAS_SHORT_EDGE,
    max_pixels: int = CANVAS_MAX_PIXELS,
    multiple: int = CANVAS_MULTIPLE,
) -> tuple[int, int]:
    """H3 canvas rule: diffusers resolve_canvas_size / SGLang adapt_shape_v1."""
    ratio = aspect_width / aspect_height
    if not (1.0 / 4.0 <= ratio <= 4.0):
        raise PreprocessError(
            f"aspect ratio must be between 1:4 and 4:1, got {ratio:g}"
        )
    if ratio >= 1.0:
        width, height = float(short_edge) * ratio, float(short_edge)
    else:
        width, height = float(short_edge), float(short_edge) / ratio
    area = width * height
    if area > max_pixels:
        scale = math.sqrt(float(max_pixels) / area)
        width, height = width * scale, height * scale
    return (
        max(multiple, round(height / multiple) * multiple),
        max(multiple, round(width / multiple) * multiple),
    )


def image_reference_dims(width: int, height: int) -> tuple[int, int]:
    """H3 reference image: short edge 2048, 32-aligned, no area cap."""
    scale = REFERENCE_IMAGE_SHORT_EDGE / min(width, height)
    target_height = max(
        CANVAS_MULTIPLE,
        round(height * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE,
    )
    target_width = max(
        CANVAS_MULTIPLE,
        round(width * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE,
    )
    return target_width, target_height


def processor_image_dims(height: int, width: int, factor: int = PATCH * MERGE) -> tuple[int, int]:
    """Qwen2VL smart_resize for images (PIL image processor)."""
    if max(height, width) / min(height, width) > 200:
        raise PreprocessError("absolute aspect ratio must be smaller than 200")
    h = round(height / factor) * factor
    w = round(width / factor) * factor
    if h * w > IMAGE_MAX_PIXELS:
        beta = math.sqrt((height * width) / IMAGE_MAX_PIXELS)
        h = max(factor, math.floor(height / beta / factor) * factor)
        w = max(factor, math.floor(width / beta / factor) * factor)
    elif h * w < IMAGE_MIN_PIXELS:
        beta = math.sqrt(IMAGE_MIN_PIXELS / (height * width))
        h = math.ceil(height * beta / factor) * factor
        w = math.ceil(width * beta / factor) * factor
    return h, w


def processor_video_dims(
    num_frames: int,
    height: int,
    width: int,
    factor: int = PATCH * MERGE,
    temporal_factor: int = TEMPORAL_PATCH,
) -> tuple[int, int]:
    """Qwen3VLVideoProcessor smart_resize (sampled-frame count as num_frames)."""
    if num_frames < temporal_factor:
        raise PreprocessError(
            f"video needs at least {temporal_factor} sampled frames, got {num_frames}"
        )
    if height < factor or width < factor:
        scale = max(factor / height, factor / width)
        height, width = int(height * scale), int(width * scale)
    if max(height, width) / min(height, width) > 200:
        raise PreprocessError("absolute aspect ratio must be smaller than 200")
    h = round(height / factor) * factor
    w = round(width / factor) * factor
    t = math.ceil(num_frames / temporal_factor) * temporal_factor
    if t * h * w > VIDEO_MAX_PIXELS:
        beta = math.sqrt((t * height * width) / VIDEO_MAX_PIXELS)
        h = max(factor, math.floor(height / beta / factor) * factor)
        w = max(factor, math.floor(width / beta / factor) * factor)
    elif t * h * w < VIDEO_MIN_PIXELS:
        beta = math.sqrt(VIDEO_MIN_PIXELS / (t * height * width))
        h = math.ceil(height * beta / factor) * factor
        w = math.ceil(width * beta / factor) * factor
    return h, w


def sample_indices(
    num_frames: int, fps: float, sample_fps: float = SAMPLE_FPS
) -> list[int]:
    if fps <= 0 or sample_fps <= 0:
        raise PreprocessError("fps and sample_fps must be positive")
    stride = fps / sample_fps
    indices: list[int] = []
    cursor = 0.0
    while round(cursor) < num_frames:
        r = int(round(cursor))
        if not indices or r > indices[-1]:
            indices.append(r)
        cursor += stride
    if len(indices) < TEMPORAL_PATCH:
        minimum = round((TEMPORAL_PATCH - 1) * stride) + 1
        raise PreprocessError(
            f"reference video is read at {sample_fps:g} fps and merged in groups of "
            f"{TEMPORAL_PATCH}, so it must run at least {minimum} frames at {fps:g} fps "
            f"({minimum / fps:.2g} seconds), got {num_frames}"
        )
    return indices


def block_timestamps(
    sampled_frames: int, sample_fps: float = SAMPLE_FPS
) -> list[float]:
    timestamps = [i / sample_fps for i in range(sampled_frames)]
    pad = (-len(timestamps)) % TEMPORAL_PATCH
    timestamps += [timestamps[-1]] * pad
    return [
        (timestamps[i] + timestamps[i + TEMPORAL_PATCH - 1]) / 2.0
        for i in range(0, len(timestamps), TEMPORAL_PATCH)
    ]


def _decode_image(source: Path, out: Path, width: int, height: int) -> None:
    _run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(source),
            "-map",
            "0:v:0",
            "-frames:v",
            "1",
            "-vf",
            f"scale={width}:{height}:flags=lanczos,setsar=1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            str(out),
        ]
    )


def _decode_keyframe_image(
    source: Path,
    out: Path,
    source_width: int,
    source_height: int,
    target_width: int,
    target_height: int,
    fit: str,
) -> None:
    """Prepare a fl2va keyframe on the target canvas.

    The first keyframe is the geometry anchor and is stretched; a follower is
    cover-cropped with the released arithmetic (max scale, round, centre via
    `(size - target) // 2`).  An image already on the canvas is an identity.
    """
    if (source_width, source_height) == (target_width, target_height):
        vf = "setsar=1"
    elif fit == "stretch":
        vf = f"scale={target_width}:{target_height}:flags=lanczos,setsar=1"
    elif fit == "cover_crop":
        scale = max(
            target_width / float(source_width), target_height / float(source_height)
        )
        resized_w = max(target_width, int(round(source_width * scale)))
        resized_h = max(target_height, int(round(source_height * scale)))
        left = max(0, (resized_w - target_width) // 2)
        top = max(0, (resized_h - target_height) // 2)
        vf = (
            f"scale={resized_w}:{resized_h}:flags=lanczos,"
            f"crop={target_width}:{target_height}:{left}:{top},setsar=1"
        )
    else:
        raise PreprocessError(f"unknown keyframe fit {fit!r}")
    _run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(source),
            "-map",
            "0:v:0",
            "-frames:v",
            "1",
            "-vf",
            vf,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            str(out),
        ]
    )


def _decode_video_canvas(
    source: Path, out: Path, frames: int, width: int, height: int
) -> None:
    _run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(source),
            "-map",
            "0:v:0",
            "-an",
            "-vf",
            f"fps={FPS},scale={width}:{height}:flags=lanczos,setsar=1",
            "-frames:v",
            str(frames),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            str(out),
        ]
    )


def _select_frames(
    source: Path,
    out: Path,
    indices: list[int],
    width: int,
    height: int,
    frames: int,
) -> None:
    frame_bytes = width * height * 3
    expected = frames * frame_bytes
    if source.stat().st_size != expected:
        raise PreprocessError(
            f"{source} has {source.stat().st_size} bytes, expected {expected}"
        )
    with source.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        with out.open("wb") as dst:
            for index in indices:
                start = index * frame_bytes
                dst.write(mm[start : start + frame_bytes])


def _resize_raw(
    source: Path,
    out: Path,
    width: int,
    height: int,
    frames: int,
    target_width: int,
    target_height: int,
    flags: str,
    fps: float,
) -> None:
    _run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            f"{fps:g}",
            "-i",
            str(source),
            "-vf",
            f"scale={target_width}:{target_height}:flags={flags},setsar=1",
            "-frames:v",
            str(frames),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            str(out),
        ]
    )


def _process_audio(source: Path, out: Path, duration_seconds: float) -> dict:
    info = ffprobe(source)
    streams = info.get("streams") or []
    stream = _first_stream(streams, "audio")
    if stream is None:
        raise PreprocessError(f"{source} has no audio stream")
    channels = int(stream.get("channels") or 0)
    sample_rate = int(stream.get("sample_rate") or 0)
    if channels not in (1, 2):
        raise PreprocessError(
            f"{source}: H3 audio references must be mono or stereo, got {channels} channels"
        )
    if sample_rate <= 0:
        raise PreprocessError(f"{source}: audio stream has no sample rate")

    with tempfile.TemporaryDirectory(prefix="h3_audio_") as tmp:
        native = Path(tmp) / "native.f32"
        stereo = Path(tmp) / "stereo.f32"
        _run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-i",
                str(source),
                "-vn",
                "-map",
                "0:a:0",
                "-t",
                f"{duration_seconds:.9f}",
                "-ac",
                str(channels),
                "-ar",
                str(sample_rate),
                "-f",
                "f32le",
                str(native),
            ]
        )
        raw = native.read_bytes()
        sample_width = 4 * channels
        samples = len(raw) // sample_width
        max_samples = int(duration_seconds * sample_rate)
        if samples > max_samples:
            samples = max_samples
            raw = raw[: samples * sample_width]
        if channels == 1:
            values = array.array("f")
            values.frombytes(raw[: samples * 4])
            stereo_values = array.array("f")
            for value in values:
                stereo_values.append(value)
                stereo_values.append(value)
            stereo.write_bytes(stereo_values.tobytes())
        else:
            stereo.write_bytes(raw[: samples * 8])
        _run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-f",
                "f32le",
                "-ar",
                str(sample_rate),
                "-ac",
                str(channels),
                "-i",
                str(stereo),
                "-ar",
                str(AUDIO_SAMPLE_RATE),
                "-ac",
                "2",
                "-f",
                "f32le",
                str(out),
            ]
        )
    out_samples = out.stat().st_size // 8
    return {
        "channels": 2,
        "samples": out_samples,
        "sample_rate": AUDIO_SAMPLE_RATE,
        "source_channels": channels,
        "source_sample_rate": sample_rate,
    }


def _condition_source(request_path: Path, entry: dict, index: int) -> Path:
    uri = entry.get("uri")
    if not isinstance(uri, str) or not uri:
        raise PreprocessError(f"conditions[{index}].uri must be a non-empty string")
    if uri.startswith(("http://", "https://")):
        raise PreprocessError(
            f"conditions[{index}].uri: URLs are not supported; download the media first"
        )
    path = Path(uri)
    if not path.is_absolute():
        path = request_path.parent / path
    path = path.resolve()
    if not path.is_file():
        raise PreprocessError(f"conditions[{index}].uri: {path} is not a file")
    return path


def _relpath(path: Path, root: Path) -> str:
    return str(path.relative_to(root))


def _validate_request_conditions(task: str, conditions: object) -> list[dict]:
    if not isinstance(conditions, list):
        raise PreprocessError("conditions must be a list")
    if task == "t2va":
        if conditions:
            raise PreprocessError("t2va conditions must be empty")
        return []
    if not conditions:
        raise PreprocessError(f"{task} requires at least one condition")
    if task == "fl2va":
        if len(conditions) > 2:
            raise PreprocessError(
                f"fl2va allows at most two keyframe conditions, got {len(conditions)}"
            )
        indices: list[int] = []
        for index, entry in enumerate(conditions):
            if not isinstance(entry, dict):
                raise PreprocessError(f"conditions[{index}] must be an object")
            if entry.get("role") != "keyframe":
                raise PreprocessError(
                    f"conditions[{index}].role must be 'keyframe' for fl2va, "
                    f"got {entry.get('role')!r}"
                )
            if entry.get("type") != "image":
                raise PreprocessError(
                    f"conditions[{index}].type must be 'image' for fl2va, "
                    f"got {entry.get('type')!r}"
                )
            frame_index = entry.get("frame_index")
            if isinstance(frame_index, bool) or not isinstance(frame_index, int):
                raise PreprocessError(
                    f"conditions[{index}].frame_index must be an integer for fl2va"
                )
            if frame_index not in (0, -1):
                raise PreprocessError(
                    f"conditions[{index}].frame_index must be 0 or -1, got {frame_index}"
                )
            indices.append(frame_index)
        if tuple(indices) not in ((0,), (-1,), (0, -1)):
            raise PreprocessError(
                "fl2va keyframe frame_index must be ordered [0], [-1] or [0, -1], "
                f"got {indices!r}"
            )
        return conditions
    # ref2va: references plus optional first/last keyframes (hybrid).
    keyframe_indices: list[int] = []
    has_reference = False
    for index, entry in enumerate(conditions):
        if not isinstance(entry, dict):
            raise PreprocessError(f"conditions[{index}] must be an object")
        cond_type = entry.get("type")
        role = entry.get("role", "reference")
        if role == "keyframe":
            if cond_type != "image":
                raise PreprocessError(
                    f"conditions[{index}].type must be 'image' for a ref2va keyframe, "
                    f"got {cond_type!r}"
                )
            frame_index = entry.get("frame_index")
            if isinstance(frame_index, bool) or not isinstance(frame_index, int):
                raise PreprocessError(
                    f"conditions[{index}].frame_index must be an integer for a ref2va keyframe"
                )
            if frame_index not in (0, -1):
                raise PreprocessError(
                    f"conditions[{index}].frame_index must be 0 or -1, got {frame_index}"
                )
            keyframe_indices.append(frame_index)
            continue
        if role != "reference":
            raise PreprocessError(
                f"conditions[{index}].role must be 'keyframe' or 'reference', got {role!r}"
            )
        if cond_type not in ("image", "video", "video_audio", "audio"):
            raise PreprocessError(
                f"conditions[{index}].type must be image/video/video_audio/audio, "
                f"got {cond_type!r}"
            )
        if entry.get("frame_index") is not None:
            raise PreprocessError(
                f"conditions[{index}].frame_index is only allowed on keyframes"
            )
        has_reference = True
    if not has_reference:
        raise PreprocessError(
            "ref2va requires at least one reference condition; use task fl2va "
            "for keyframe-only generation"
        )
    if keyframe_indices and tuple(keyframe_indices) not in ((0,), (-1,), (0, -1)):
        raise PreprocessError(
            "ref2va keyframe frame_index must be ordered [0], [-1] or [0, -1], "
            f"got {keyframe_indices!r}"
        )
    if not keyframe_indices and not any(
        entry.get("type") in ("image", "video")
        for entry in conditions
        if entry.get("role", "reference") == "reference"
    ):
        raise PreprocessError(
            "ref2va needs at least one image or video reference "
            "(an audio reference cannot be used on its own)"
        )
    return conditions


def preprocess(request_path: Path, out_dir: Path) -> dict:
    request = json.loads(request_path.read_text(encoding="utf-8"))
    if not isinstance(request, dict):
        raise PreprocessError("request must be a JSON object")
    schema = request.get("schema")
    if schema is not None and schema != SCHEMA_REQUEST:
        raise PreprocessError(
            f"request schema must be {SCHEMA_REQUEST!r}, got {schema!r}"
        )
    task = request.get("task")
    if task == "i2va":
        # Legacy name for the single first-frame fl2va request.
        task = "fl2va"
    if task not in ("ref2va", "t2va", "fl2va"):
        raise PreprocessError(
            f"task {task!r} is not part of this media sweep "
            "(supported: ref2va, t2va, fl2va; i2va is an alias for fl2va)"
        )
    prompt = request.get("prompt")
    if not isinstance(prompt, str) or not prompt:
        raise PreprocessError("prompt must be a non-empty string")

    conditions = request.get("conditions")
    if conditions is None:
        conditions = []
    _validate_request_conditions(task, conditions)

    target = request.get("target")
    if not isinstance(target, dict):
        raise PreprocessError("target must be an object")
    duration = target.get("duration_seconds")
    if isinstance(duration, bool) or not isinstance(duration, (int, float)) or duration <= 0:
        raise PreprocessError("target.duration_seconds must be a positive number")
    requested_frames = int(round(float(duration) * FPS))
    target_frames = align_frame_count(requested_frames)
    aligned_duration = target_frames / FPS
    if not (4.0 <= float(duration) <= 15.0):
        print(
            f"h3_preprocess: warning: target.duration_seconds={duration:g} is outside "
            "the H3 4-15 s range; keeping it for legacy/regression cases",
            file=sys.stderr,
        )
    short_edge = target.get("short_edge", CANVAS_SHORT_EDGE)
    if isinstance(short_edge, bool) or not isinstance(short_edge, int) or short_edge <= 0:
        raise PreprocessError("target.short_edge must be a positive integer")
    aspect = target.get("aspect_ratio", "16:9")
    if aspect == "auto":
        if task == "fl2va":
            # The first keyframe (the geometry anchor, in request order) binds
            # the target aspect ratio; references never do.
            anchor_index, anchor = next(
                (i, e) for i, e in enumerate(conditions) if e.get("role") == "keyframe"
            )
            anchor_source = _condition_source(request_path, anchor, anchor_index)
            info = ffprobe(anchor_source)
            stream = _first_stream(info.get("streams") or [], "video")
            if stream is None:
                raise PreprocessError(f"{anchor_source} has no image stream")
            ar_w, ar_h = _oriented_dims(stream)
            geometry_source = "first_keyframe"
            resolved_aspect = f"{ar_w}:{ar_h}"
        else:
            # t2va/ref2va: references never bind geometry; use the policy default.
            ar_w, ar_h = 16.0, 9.0
            geometry_source = "policy_default"
            resolved_aspect = "16:9"
    else:
        ar_w, ar_h = parse_aspect_ratio(aspect)
        geometry_source = "explicit_target"
        resolved_aspect = aspect
    target_height, target_width = resolve_canvas_size(ar_w, ar_h, short_edge)

    out_dir.mkdir(parents=True, exist_ok=True)
    assets = out_dir / "assets"
    assets.mkdir(parents=True, exist_ok=True)

    counts = {"image": 0, "video": 0, "audio": 0}
    keyframes_seen = 0
    conditions_out: list[dict] = []
    presentation: list[dict] = []
    ffmpeg_version = _run(["ffmpeg", "-version"]).stdout.splitlines()[0]

    with tempfile.TemporaryDirectory(prefix="h3_media_") as tmp:
        tmp_dir = Path(tmp)
        for index, entry in enumerate(conditions):
            if not isinstance(entry, dict):
                raise PreprocessError(f"conditions[{index}] must be an object")
            cond_type = entry.get("type")
            if cond_type not in ("image", "video", "video_audio", "audio"):
                raise PreprocessError(
                    f"conditions[{index}].type must be image/video/video_audio/audio, "
                    f"got {cond_type!r}"
                )
            role = entry.get("role", "reference")
            source = _condition_source(request_path, entry, index)
            out = {"index": index, "uri": str(source)}
            kind = "video" if cond_type in ("video", "video_audio") else cond_type

            if kind == "image":
                info = ffprobe(source)
                stream = _first_stream(info.get("streams") or [], "video")
                if stream is None:
                    raise PreprocessError(f"{source} has no image stream")
                width, height = _oriented_dims(stream)
                if role == "keyframe":
                    target_w, target_h = target_width, target_height
                    fit = "stretch" if keyframes_seen == 0 else "cover_crop"
                    _decode_keyframe_image(
                        source,
                        assets / f"image_{index:03d}.rgb",
                        width,
                        height,
                        target_w,
                        target_h,
                        fit,
                    )
                    keyframes_seen += 1
                else:
                    target_w, target_h = image_reference_dims(width, height)
                    _decode_image(source, assets / f"image_{index:03d}.rgb",
                                  target_w, target_h)
                qwen_h, qwen_w = processor_image_dims(target_h, target_w)
                if (qwen_h, qwen_w) != (target_h, target_w):
                    raise PreprocessError(
                        f"{source}: H3 image canvas {target_w}x{target_h} would be "
                        f"changed by the Qwen processor to {qwen_w}x{qwen_h}"
                    )
                path = assets / f"image_{index:03d}.rgb"
                expected = target_w * target_h * 3
                if path.stat().st_size != expected:
                    raise PreprocessError(
                        f"{path}: got {path.stat().st_size} bytes, expected {expected}"
                    )
                counts["image"] += 1
                out.update(
                    {
                        "type": "image",
                        "role": role,
                        "ordinal": counts["image"],
                        "width": target_w,
                        "height": target_h,
                        "file": _relpath(path, out_dir),
                        "sha256": sha256_file(path),
                        "qwen": {
                            "grid": [1, target_h // PATCH, target_w // PATCH],
                        },
                    }
                )
                if role == "keyframe":
                    out["frame_index"] = entry["frame_index"]
                    out["resolved_frame_index"] = (
                        target_frames - 1
                        if entry["frame_index"] == -1
                        else entry["frame_index"]
                    )
                presentation.append(
                    {"kind": "image", "ordinal": counts["image"], "condition": index}
                )

            elif kind == "video":
                info = ffprobe(source)
                streams = info.get("streams") or []
                stream = _first_stream(streams, "video")
                if stream is None:
                    raise PreprocessError(f"{source} has no video stream")
                src_fps = _video_fps(stream)
                width, height = _oriented_dims(stream)
                canvas_h, canvas_w = resolve_canvas_size(width, height, CANVAS_SHORT_EDGE)
                path24 = assets / f"video_{index:03d}_frames.rgb"
                _decode_video_canvas(source, path24, target_frames, canvas_w, canvas_h)
                frame_bytes = canvas_h * canvas_w * 3
                size24 = path24.stat().st_size
                if size24 <= 0 or size24 % frame_bytes != 0 or size24 > target_frames * frame_bytes:
                    raise PreprocessError(
                        f"{path24}: got {size24} bytes for a {target_frames}-frame target"
                    )
                # The H3 conditioner truncates a reference to the target frame
                # count, but a shorter reference is not padded: keep its real
                # frame count for the presentation and the VAE.
                frames24 = size24 // frame_bytes
                indices = sample_indices(frames24, FPS, SAMPLE_FPS)
                qwen_h, qwen_w = processor_video_dims(len(indices), canvas_h, canvas_w)
                path_qwen = assets / f"video_{index:03d}_qwen.rgb"
                selected = tmp_dir / f"video_{index:03d}_selected.rgb"
                _select_frames(path24, selected, indices, canvas_w, canvas_h, frames24)
                if (qwen_h, qwen_w) == (canvas_h, canvas_w):
                    selected.replace(path_qwen)
                else:
                    _resize_raw(
                        selected,
                        path_qwen,
                        canvas_w,
                        canvas_h,
                        len(indices),
                        qwen_w,
                        qwen_h,
                        "bicubic",
                        SAMPLE_FPS,
                    )
                expected_qwen = len(indices) * qwen_h * qwen_w * 3
                if path_qwen.stat().st_size != expected_qwen:
                    raise PreprocessError(
                        f"{path_qwen}: got {path_qwen.stat().st_size} bytes, "
                        f"expected {expected_qwen}"
                    )
                timestamps = block_timestamps(len(indices), SAMPLE_FPS)
                grid = [
                    math.ceil(len(indices) / TEMPORAL_PATCH),
                    qwen_h // PATCH,
                    qwen_w // PATCH,
                ]
                counts["video"] += 1
                has_audio = _first_stream(streams, "audio") is not None
                if cond_type == "video_audio" and not has_audio:
                    raise PreprocessError(
                        f"conditions[{index}].type='video_audio' but {source} has no audio stream"
                    )
                out.update(
                    {
                        "type": "video",
                        "role": role,
                        "ordinal": counts["video"],
                        "width": canvas_w,
                        "height": canvas_h,
                        "frames": frames24,
                        "fps": float(FPS),
                        "file": _relpath(path24, out_dir),
                        "sha256": sha256_file(path24),
                        "qwen": {
                            "width": qwen_w,
                            "height": qwen_h,
                            "frames": len(indices),
                            "fps": float(SAMPLE_FPS),
                            "file": _relpath(path_qwen, out_dir),
                            "sha256": sha256_file(path_qwen),
                            "grid": grid,
                            "sampled_indices": indices,
                            "block_timestamps": timestamps,
                            "block_token_counts": [
                                (qwen_h // PATCH // MERGE) * (qwen_w // PATCH // MERGE)
                            ]
                            * len(timestamps),
                        },
                    }
                )
                if has_audio:
                    audio_path = assets / f"audio_{index:03d}.f32"
                    audio_meta = _process_audio(source, audio_path, aligned_duration)
                    audio_meta.update(
                        {
                            "file": _relpath(audio_path, out_dir),
                            "sha256": sha256_file(audio_path),
                        }
                    )
                    out["audio"] = audio_meta
                    counts["audio"] += 1
                    out["audio_ordinal"] = counts["audio"]
                    presentation.append(
                        {"kind": "audio", "ordinal": counts["audio"], "condition": index}
                    )
                presentation.append(
                    {"kind": "video", "ordinal": counts["video"], "condition": index}
                )

            else:  # audio reference
                audio_path = assets / f"audio_{index:03d}.f32"
                audio_meta = _process_audio(source, audio_path, aligned_duration)
                audio_meta.update(
                    {
                        "file": _relpath(audio_path, out_dir),
                        "sha256": sha256_file(audio_path),
                    }
                )
                counts["audio"] += 1
                out.update(
                    {
                        "type": "audio",
                        "role": role,
                        "ordinal": counts["audio"],
                        "audio": audio_meta,
                    }
                )
                presentation.append(
                    {"kind": "audio", "ordinal": counts["audio"], "condition": index}
                )
            conditions_out.append(out)

    if task == "ref2va" and not any(c["type"] in ("image", "video") for c in conditions_out):
        raise PreprocessError("ref2va needs at least one image or video reference")

    manifest = {
        "schema": SCHEMA_MEDIA,
        "task": task,
        "prompt": prompt,
        "request": request,
        "target": {
            "fps": float(FPS),
            "frames": target_frames,
            "requested_frames": requested_frames,
            "duration_seconds": aligned_duration,
            "short_edge": short_edge,
            "aspect_ratio": aspect,
            "resolved_aspect_ratio": resolved_aspect,
            "geometry_source": geometry_source,
            "height": target_height,
            "width": target_width,
        },
        "conditions": conditions_out,
        "presentation": presentation,
        "provenance": {
            "tool": "h3_preprocess.py",
            "ffmpeg": ffmpeg_version,
            "request": str(request_path),
        },
    }
    tmp_manifest = out_dir / "media.json.tmp"
    tmp_manifest.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    tmp_manifest.replace(out_dir / "media.json")
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--request", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    try:
        manifest = preprocess(a.request, a.out)
    except PreprocessError as exc:
        print(f"h3_preprocess: {exc}", file=sys.stderr)
        return 1
    print(
        f"h3_preprocess: {manifest['task']} {manifest['target']['frames']} frames "
        f"{manifest['target']['width']}x{manifest['target']['height']}, "
        f"{len(manifest['conditions'])} condition(s) -> {a.out / 'media.json'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
