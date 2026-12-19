#!/usr/bin/env python3
"""Mux an M5 decode directory into an mp4 with ffmpeg.

    mux_mp4.py <decode_dir> [out.mp4] [--dry-run] [--fps 24]

<decode_dir> is what `rt --real --vae-decode` writes: pixels_rt.npy
(uint8 [192,768,1344,3]) and optionally audio_rt.npy (f32 [2,1,256000]).
The encoder is deliberately outside the C++ runtime (TODO_08 M5): this is the
"one line of ffmpeg" wrapper.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np


def find_ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    # Rootless environments (this container has no sudo): imageio-ffmpeg ships a
    # static ffmpeg in the venv; use it if it is installed.
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("decode_dir")
    ap.add_argument("out_mp4", nargs="?")
    ap.add_argument("--fps", type=float, default=24.0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    d = os.path.abspath(args.decode_dir)
    vpath = os.path.join(d, "pixels_rt.npy")
    apath = os.path.join(d, "audio_rt.npy")
    if not os.path.isfile(vpath):
        sys.exit(f"missing {vpath}")
    out = os.path.abspath(args.out_mp4 or os.path.join(d, "video.mp4"))

    video = np.load(vpath, mmap_mode="r")
    if video.dtype != np.uint8 or video.ndim != 4 or video.shape[-1] != 3:
        sys.exit(f"pixels_rt.npy: expected uint8 [T,H,W,3], got {video.dtype} {video.shape}")
    T, H, W, _ = video.shape

    audio = np.load(apath) if os.path.isfile(apath) else None
    if audio is not None:
        if audio.dtype != np.float32:
            sys.exit(f"audio_rt.npy: expected f32, got {audio.dtype}")
        if audio.ndim == 3:
            if audio.shape[1] != 1:
                sys.exit(f"audio_rt.npy: expected [C,1,L], got {audio.shape}")
            audio = audio[:, 0, :]
        if audio.ndim != 2:
            sys.exit(f"audio_rt.npy: expected [C,1,L] or [C,L], got {audio.shape}")
        audio = np.ascontiguousarray(audio.T)          # interleaved [L, C]

    if args.dry_run:
        print("pixels", tuple(video.shape), "fps", args.fps)
        if audio is not None:
            print("audio", tuple(audio.shape), "samples @ 32000")
        print("ffmpeg ->", out)
        return

    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        sys.exit("ffmpeg not found in PATH or imageio_ffmpeg; "
                 "`pip install imageio-ffmpeg` or install ffmpeg system-wide")

    with tempfile.TemporaryDirectory(prefix="mux_mp4.") as td:
        rawv = os.path.join(td, "video.rgb")
        rawa = os.path.join(td, "audio.f32")
        # np.memmap avoids a second full-size copy of the 192-frame tensor.
        with open(rawv, "wb") as f:
            mm = np.load(vpath, mmap_mode="r")
            for i in range(mm.shape[0]):
                f.write(mm[i].tobytes())
        cmd = [ffmpeg, "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
               "-r", str(args.fps), "-i", rawv]
        if audio is not None:
            audio.tofile(rawa)
            cmd += ["-f", "f32le", "-ar", "32000", "-ac", "2", "-i", rawa]
        cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p"]
        if audio is not None:
            cmd += ["-c:a", "aac", "-b:a", "192k", "-shortest"]
        cmd += ["-movflags", "+faststart", out]
        subprocess.run(cmd, check=True)
    print("wrote", out)


if __name__ == "__main__":
    main()
