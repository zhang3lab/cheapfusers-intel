#!/usr/bin/env python3
"""Check the FFmpeg media preprocessor against the existing H3 references.

  python3 rt/test/media_pack_compare.py

Runs `rt/tools/h3_preprocess.py` on three requests:

  * Ref2VA LineartAnime video (3.75 s) -> 90-frame canvas, 2 fps Qwen frames,
    grid/timestamps, and (if `.tmp/ref2va/ref_frames.rgb` exists) exact frame
    identity with the reference decode;
  * the audio-bearing `example_1.mp4` -> Audio label before Video label and the
    truncated 32 kHz stereo soundtrack;
  * the I2VA keyframe as a Ref2VA image reference -> 2048-short-edge image and
    its Qwen grid;
  * the release fl2va keyframe request (target.aspect_ratio="auto") -> the
    768-short-edge target canvas from the keyframe's own aspect ratio;
  * a hybrid ref2va request (keyframe + reference image) -> keyframes and
    references are both packed, and auto aspect stays the policy default;
  * t2va target.aspect_ratio="auto" -> the policy-default 16:9 canvas.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "rt" / "tools" / "h3_preprocess.py"
VIDEO = Path(
    "/mnt/dache/models/MiniMax-H3-loras/MiniMax-H3-LoRA-LineartAnime/assets/video_input.mp4"
)
AUDIO_VIDEO = Path(
    "/mnt/dache/models/MiniMax-H3-loras/MiniMax-H3-LoRA-LineartAnime/assets/example_1.mp4"
)
IMAGE = ROOT / "fixtures" / "h3" / "case-I2VA" / "keyframe.png"
PROMPT = (ROOT / "rt" / "test" / "ref" / "h3_frontend" / "prompt_ref2va.txt").read_text(
    encoding="utf-8"
)
I2VA_PROMPT = (ROOT / "rt" / "test" / "ref" / "h3_frontend" / "prompt_i2va.txt").read_text(
    encoding="utf-8"
)
REF_FRAMES = ROOT / ".tmp" / "ref2va" / "ref_frames.rgb"
AUDIO_REF = ROOT / "rt" / "test" / "ref" / "audio_encoder" / "example1_audio.npy"

failures: list[str] = []


def check(ok: bool, what: str) -> None:
    if not ok:
        failures.append(what)
        print("FAIL", what, flush=True)


def preprocess(request: dict, out: Path) -> dict:
    req_path = out / "request.json"
    out.mkdir(parents=True, exist_ok=True)
    req_path.write_text(json.dumps(request, indent=2), encoding="utf-8")
    subprocess.run(
        [sys.executable, str(SCRIPT), "--request", str(req_path), "--out", str(out)],
        check=True,
    )
    return json.loads((out / "media.json").read_text(encoding="utf-8"))


def preprocess_error(request: dict, out: Path) -> tuple[int, str]:
    req_path = out / "request.json"
    out.mkdir(parents=True, exist_ok=True)
    req_path.write_text(json.dumps(request, indent=2), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--request", str(req_path), "--out", str(out)],
        capture_output=True,
        text=True,
    )
    return proc.returncode, proc.stderr


def base_request(task: str, prompt: str, conditions: list[dict], duration: float) -> dict:
    return {
        "schema": "minimax_h3.request/v1",
        "task": task,
        "prompt": prompt,
        "conditions": conditions,
        "target": {
            "short_edge": 768,
            "aspect_ratio": "16:9",
            "duration_seconds": duration,
        },
    }


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="h3_media_test_") as tmp_name:
        tmp = Path(tmp_name)

        # ---- Ref2VA video -------------------------------------------------
        out = tmp / "ref2va"
        manifest = preprocess(
            base_request(
                "ref2va",
                PROMPT,
                [{"type": "video", "uri": str(VIDEO), "role": "reference"}],
                3.75,
            ),
            out,
        )
        check(manifest["target"]["frames"] == 90, "Ref2VA target frames")
        check(
            (manifest["target"]["width"], manifest["target"]["height"]) == (1344, 768),
            "Ref2VA target canvas",
        )
        c = manifest["conditions"][0]
        check(c["type"] == "video", "Ref2VA condition type")
        check(c["qwen"]["grid"] == [4, 48, 84], "Ref2VA qwen grid")
        check(
            c["qwen"]["block_timestamps"] == [0.25, 1.25, 2.25, 3.25],
            "Ref2VA block timestamps",
        )
        check(
            c["qwen"]["sampled_indices"] == [0, 12, 24, 36, 48, 60, 72, 84],
            "Ref2VA sampled indices",
        )
        check(
            manifest["presentation"] == [{"kind": "video", "ordinal": 1, "condition": 0}],
            "Ref2VA presentation order",
        )
        raw24 = (out / c["file"]).read_bytes()
        qwen = (out / c["qwen"]["file"]).read_bytes()
        canvas = 768 * 1344 * 3
        check(len(qwen) == 8 * canvas, "Ref2VA qwen frame bytes")
        selected = b"".join(
            raw24[index * canvas : (index + 1) * canvas]
            for index in c["qwen"]["sampled_indices"]
        )
        check(selected == qwen, "Ref2VA qwen frames equal the selected 24 fps frames")
        if REF_FRAMES.exists():
            check(
                raw24 == REF_FRAMES.read_bytes(),
                "Ref2VA 24 fps frames equal .tmp/ref2va/ref_frames.rgb",
            )
        else:
            print("note: .tmp/ref2va/ref_frames.rgb not present, skipped frame identity")

        # ---- audio-bearing video ------------------------------------------
        out = tmp / "audio"
        manifest = preprocess(
            base_request(
                "ref2va",
                "Audio test.",
                [{"type": "video", "uri": str(AUDIO_VIDEO), "role": "reference"}],
                3.75,
            ),
            out,
        )
        audio = manifest["conditions"][0]["audio"]
        check(audio["channels"] == 2 and audio["sample_rate"] == 32000, "audio geometry")
        check(audio["samples"] == 120000, "audio truncated to 3.75 s")
        check(
            manifest["presentation"]
            == [
                {"kind": "audio", "ordinal": 1, "condition": 0},
                {"kind": "video", "ordinal": 1, "condition": 0},
            ],
            "audio label before video label",
        )
        got = (
            np.fromfile(out / audio["file"], dtype=np.float32)
            .reshape(-1, 2)
            .T.copy()
        )
        if AUDIO_REF.exists():
            ref = np.load(AUDIO_REF)
            check(
                got.shape == (2, 120000) and np.array_equal(got, ref[:, :120000]),
                "audio matches the reference soundtrack prefix",
            )
        else:
            print("note: example1_audio.npy not present, skipped audio identity")

        # ---- image reference ----------------------------------------------
        out = tmp / "image"
        manifest = preprocess(
            base_request(
                "ref2va",
                "A cat sitting on a sofa.",
                [{"type": "image", "uri": str(IMAGE), "role": "reference"}],
                5.0,
            ),
            out,
        )
        c = manifest["conditions"][0]
        check(
            (c["width"], c["height"]) == (3648, 2048),
            "image reference short edge 2048",
        )
        check(c["qwen"]["grid"] == [1, 128, 228], "image reference qwen grid")
        check(
            c["sha256"] == hashlib.sha256((out / c["file"]).read_bytes()).hexdigest(),
            "image file hash",
        )

        # ---- fl2va keyframe with auto aspect ------------------------------
        out = tmp / "fl2va"
        manifest = preprocess(
            {
                "schema": "minimax_h3.request/v1",
                "task": "i2va",
                "prompt": I2VA_PROMPT,
                "conditions": [
                    {
                        "type": "image",
                        "uri": str(IMAGE),
                        "role": "keyframe",
                        "frame_index": 0,
                    }
                ],
                "target": {
                    "short_edge": 768,
                    "aspect_ratio": "auto",
                    "duration_seconds": 8.0,
                },
            },
            out,
        )
        check(manifest["task"] == "fl2va", "i2va aliases fl2va")
        check(
            (manifest["target"]["width"], manifest["target"]["height"]) == (1344, 768),
            "fl2va auto target canvas from keyframe",
        )
        check(
            manifest["target"]["geometry_source"] == "first_keyframe",
            "fl2va auto geometry source",
        )
        check(manifest["target"]["frames"] == 192, "fl2va 8 s frames")
        c = manifest["conditions"][0]
        check(c["role"] == "keyframe" and c["frame_index"] == 0, "fl2va keyframe metadata")
        check((c["width"], c["height"]) == (1344, 768), "fl2va keyframe target canvas")
        check(c["qwen"]["grid"] == [1, 48, 84], "fl2va keyframe qwen grid")
        check(
            manifest["presentation"] == [{"kind": "image", "ordinal": 1, "condition": 0}],
            "fl2va presentation",
        )

        # ---- hybrid ref2va (keyframe + reference) -------------------------
        out = tmp / "hybrid"
        manifest = preprocess(
            {
                "schema": "minimax_h3.request/v1",
                "task": "ref2va",
                "prompt": "A reference and a keyframe.",
                "conditions": [
                    {
                        "type": "image",
                        "uri": str(IMAGE),
                        "role": "keyframe",
                        "frame_index": 0,
                    },
                    {"type": "image", "uri": str(IMAGE), "role": "reference"},
                ],
                "target": {
                    "short_edge": 768,
                    "aspect_ratio": "auto",
                    "duration_seconds": 4.0,
                },
            },
            out,
        )
        check(
            manifest["target"]["geometry_source"] == "policy_default",
            "hybrid ref2va auto geometry source",
        )
        keyframe, reference = manifest["conditions"]
        check(
            (keyframe["role"], keyframe["frame_index"]) == ("keyframe", 0),
            "hybrid keyframe metadata",
        )
        check((keyframe["width"], keyframe["height"]) == (1344, 768), "hybrid keyframe canvas")
        check((reference["width"], reference["height"]) == (3648, 2048), "hybrid reference canvas")
        check(
            manifest["presentation"]
            == [
                {"kind": "image", "ordinal": 1, "condition": 0},
                {"kind": "image", "ordinal": 2, "condition": 1},
            ],
            "hybrid presentation order",
        )

        # ---- ref2va with keyframes but no reference must be rejected ------
        code, stderr = preprocess_error(
            {
                "schema": "minimax_h3.request/v1",
                "task": "ref2va",
                "prompt": "A keyframe only.",
                "conditions": [
                    {
                        "type": "image",
                        "uri": str(IMAGE),
                        "role": "keyframe",
                        "frame_index": 0,
                    }
                ],
                "target": {
                    "short_edge": 768,
                    "aspect_ratio": "16:9",
                    "duration_seconds": 4.0,
                },
            },
            tmp / "hybrid_error",
        )
        check(
            code != 0 and "use task fl2va" in stderr,
            "ref2va rejects keyframes without a reference",
        )

        # ---- t2va auto aspect ---------------------------------------------
        out = tmp / "t2va_auto"
        manifest = preprocess(
            {
                "schema": "minimax_h3.request/v1",
                "task": "t2va",
                "prompt": "A cat sitting on a sofa.",
                "conditions": [],
                "target": {
                    "short_edge": 768,
                    "aspect_ratio": "auto",
                    "duration_seconds": 4.0,
                },
            },
            out,
        )
        check(
            (manifest["target"]["width"], manifest["target"]["height"]) == (1344, 768),
            "t2va auto 16:9 canvas",
        )
        check(
            manifest["target"]["geometry_source"] == "policy_default",
            "t2va auto geometry source",
        )

        # ---- multi-reference request --------------------------------------
        out = tmp / "multi"
        audio_wav = tmp / "ref_audio.wav"
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error", "-i", str(AUDIO_VIDEO), "-t", "3.75",
                "-vn", "-ac", "2", "-ar", "32000", str(audio_wav),
            ],
            check=True,
        )
        manifest = preprocess(
            base_request(
                "ref2va",
                "A cat sitting on a sofa.",
                [
                    {"type": "image", "uri": str(IMAGE), "role": "reference"},
                    {"type": "audio", "uri": str(audio_wav), "role": "reference"},
                    {"type": "video", "uri": str(AUDIO_VIDEO), "role": "reference"},
                    {"type": "video", "uri": str(VIDEO), "role": "reference"},
                ],
                3.75,
            ),
            out,
        )
        check(manifest["target"]["frames"] == 90, "multi target frames")
        check(len(manifest["conditions"]) == 4, "multi condition count")
        check(
            manifest["presentation"]
            == [
                {"kind": "image", "ordinal": 1, "condition": 0},
                {"kind": "audio", "ordinal": 1, "condition": 1},
                {"kind": "audio", "ordinal": 2, "condition": 2},
                {"kind": "video", "ordinal": 1, "condition": 2},
                {"kind": "video", "ordinal": 2, "condition": 3},
            ],
            "multi presentation order",
        )
        check(manifest["conditions"][1]["type"] == "audio", "multi standalone audio")
        check(
            manifest["conditions"][1]["audio"]["samples"] == 120000,
            "multi standalone audio samples",
        )
        check(
            manifest["conditions"][2]["audio"]["samples"] == 120000,
            "multi video audio samples",
        )
        check("audio" not in manifest["conditions"][3], "multi silent video")

    if failures:
        print(f"media_pack_compare: {len(failures)} FAILURE(S)")
        return 1
    print("media_pack_compare: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
