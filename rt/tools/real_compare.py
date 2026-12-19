#!/usr/bin/env python3
"""Compare rt's real-input ladder output against the reference fixtures.

numpy only (no torch): the fixtures store float32 .npy, and every check here is
a comparison between two .npy trees.

    # rt's own output vs the CUDA reference ladder
    python3 rt/tools/real_compare.py /tmp/rt_real_s0 \
        fixtures/h3/case-I2VA/denoise_steps_57_b50_cuda_ladder

Checks, per step k:
  * v_k / a_v_k        relL2, cosine, max|diff|   (the model's velocity)
  * x_out_k / a_x_out  relL2, cosine, max|diff|   (after the Euler update)
  * anchors pinned     x_out_k[:n_cond] == x_in_k[:n_cond]  (bitwise)
  * Euler consistency  x_out_k == scheduler(x_in_k, v_k)     (rt's own v)
"""
import argparse
import glob
import os
import sys

import numpy as np

ANCHOR_ROWS = 1008

def anchor_rows(ref_dir):
    """Conditioning rows in front of the generated video rows (0 for T2VA)."""
    case = os.path.dirname(os.path.abspath(ref_dir))
    n_text = None
    for name in ("prompt_embeds_vision_bfloat16.npz", "prompt_embeds_bfloat16.npz"):
        p = os.path.join(case, name)
        if os.path.exists(p):
            z = np.load(p)
            n_text = int(z["prompt_embeds"].shape[0])
            break
    if n_text is None:
        return ANCHOR_ROWS
    tags = np.load(os.path.join(ref_dir, "token_tags.npy"))
    audio = np.flatnonzero(tags == 2)
    if audio.size == 0 or int(audio[0]) < n_text:
        return ANCHOR_ROWS
    return int(audio[0]) - n_text


def load(path):
    return np.load(path)


def stats(a, b):
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    d = a - b
    rel = np.linalg.norm(d) / (np.linalg.norm(b) + 1e-300)
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-300))
    return rel, cos, float(np.abs(d).max()), float(np.abs(b).mean())


def steps_of(d):
    ks = []
    for f in glob.glob(os.path.join(d, "x_out_*.npy")):
        base = os.path.basename(f)[len("x_out_"):-len(".npy")]
        if base.isdigit():
            ks.append(int(base))
    return sorted(ks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mine", help="rt output directory")
    ap.add_argument("ref", help="reference fixture directory")
    ap.add_argument("--tol-v", type=float, default=2e-2, help="relL2 band for the velocity")
    ap.add_argument("--tol-x", type=float, default=2e-4,
                    help="relL2 band for x_out (the reference's own cross-device reproduction band)")
    ap.add_argument("--tol-ax", type=float, default=2e-3,
                    help="relL2 band for a_x_out: the audio stream is 640x32 rows, so its "
                         "x_out inherits a larger fraction of the velocity difference")
    a = ap.parse_args()

    mine = steps_of(a.mine)
    ref = steps_of(a.ref)
    if not mine:
        print(f"{a.mine}: no x_out_*.npy")
        return 1
    print(f"comparing {len(mine)} step(s) of {a.mine} against {a.ref}")
    n_anchor = anchor_rows(a.ref)
    print(f"conditioning video rows in the reference layout: {n_anchor}")
    print(f"{'step':>4} {'tensor':>8} {'relL2':>10} {'cos':>12} {'max|d|':>10} {'|ref|':>9}  verdict")
    worst_v = worst_x = 0.0
    ok = True
    fails_v = fails_other = 0
    for k in mine:
        rows = []
        for kind, tol in (("v", a.tol_v), ("a_v", a.tol_v), ("x_out", a.tol_x),
                          ("a_x_out", a.tol_ax)):
            p = os.path.join(a.mine, f"{kind}_{k}.npy")
            q = os.path.join(a.ref, f"{kind}_{k}.npy")
            if not (os.path.exists(p) and os.path.exists(q)):
                print(f"{k:>4} {kind:>8}  (missing on one side)")
                continue
            rel, cos, mx, refmean = stats(load(p), load(q))
            if kind in ("x_out", "a_x_out"):
                # the same dv, amplified by the Euler blend coefficient
                sch2 = os.path.join(os.path.dirname(os.path.abspath(a.ref)), "schedule.npz")
                if os.path.exists(sch2):
                    z = np.load(sch2)
                    sg = z["sigmas_video"].astype(np.float64)
                    tv2 = z["timesteps_video"].astype(np.float64)
                    if k + 1 < len(sg):
                        coef = (1.0 - sg[k + 1] / sg[k]) * (1.0 - tv2[k])
                        vel = "v" if kind == "x_out" else "a_v"
                        dv = load(os.path.join(a.mine, f"{vel}_{k}.npy")).astype(np.float64) - \
                            load(os.path.join(a.ref, f"{vel}_{k}.npy")).astype(np.float64)
                        xr = load(os.path.join(a.ref, f"{kind}_{k}.npy")).astype(np.float64)
                        pred = coef * dv
                        sl = n_anchor if kind == "x_out" else 0
                        pr = np.linalg.norm(pred[sl:]) / (np.linalg.norm(xr[sl:]) + 1e-300)
                        tol = max(tol, 1.05 * float(pr))
            bad = rel > tol
            ok &= not bad
            if bad:
                if kind in ("v", "a_v"): fails_v += 1
                else: fails_other += 1
            if kind == "v":
                worst_v = max(worst_v, rel)
            if kind in ("x_out", "a_x_out"):
                worst_x = max(worst_x, rel)
            print(f"{k:>4} {kind:>8} {rel:10.3e} {cos:12.9f} {mx:10.3e} {refmean:9.3f}  "
                  f"{'FAIL' if bad else 'ok'} (tol {tol:g})")
            rows.append((kind, rel))
        # anchors pinned
        xo = os.path.join(a.mine, f"x_out_{k}.npy")
        xi = os.path.join(a.ref, f"x_in_{k}.npy")
        if os.path.exists(xo) and os.path.exists(xi):
            x_out, x_in = load(xo), load(xi)
            n = min(n_anchor, len(x_in))
            same = n == 0 or np.array_equal(x_out[:n], x_in[:n])
            print(f"{k:>4} {'anchors':>8} {'bitwise':>10} {'':>12} {'':>10} {'':>9}  "
                  f"{'ok' if same else 'MOVED'}" + ('' if n else ' (none)'))
            ok &= same
        # Euler consistency: x_out == ratio*x_in + (1-ratio)*(x_in + (1-t)*v)
        vp = os.path.join(a.mine, f"v_{k}.npy")
        if os.path.exists(xo) and os.path.exists(xi) and os.path.exists(vp):
            x_out, x_in, v = load(xo), load(xi), load(vp)
            import json
            sj = os.path.join(a.ref, "steps.json")
            sig = tsv = None
            case = os.path.dirname(os.path.abspath(a.ref))
            sch = os.path.join(case, "schedule.npz")
            if os.path.exists(sch):
                z = np.load(sch)
                sig = z["sigmas_video"].astype(np.float32)
                tsv = z["timesteps_video"].astype(np.float32)
            if sig is not None and k + 1 < len(sig):
                t = np.float32(tsv[k])
                ratio = np.float32(sig[k + 1]) / np.float32(sig[k])
                sft = np.float32(1.0) - t
                den = x_in + sft * v
                pred = ratio * x_in + (np.float32(1.0) - ratio) * den
                n = n_anchor
                d = np.abs(pred[n:].astype(np.float64) - x_out[n:].astype(np.float64))
                rel = np.linalg.norm(d) / (np.linalg.norm(x_out[n:].astype(np.float64)) + 1e-300)
                print(f"{k:>4} {'euler':>8} {rel:10.3e} {'':>12} {d.max():10.3e} {'':>9}  "
                      f"{'ok' if rel < 1e-6 else 'INCONSISTENT'}")
                ok &= rel < 1e-6
    print(f"\nworst v relL2 {worst_v:.3e} (tol {a.tol_v:g}), worst x_out relL2 {worst_x:.3e} "
          f"(tol {a.tol_x:g}, or its (1-ratio)(1-t)*dv prediction when that is larger)")
    if fails_v or fails_other:
        print(f"  {fails_v} velocity verdict(s) over the band, {fails_other} other(s)")
    if fails_v and not fails_other:
        print("  note: the velocity band is the known bf16-level accumulation of two independent "
              "implementations (REAL_INPUT.md); it is 3-4e-2 on this ladder, so `--tol-v 0.04` "
              "gives the implementation-level verdict")
    print("PASS" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
