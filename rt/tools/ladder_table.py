#!/usr/bin/env python3
"""Summarise an rt real-ladder output tree against the CUDA reference ladder.

    python3 rt/tools/ladder_table.py <mine> <ref>

Prints one line per step (v / a_v / x_out / a_x_out relL2, anchor + Euler state)
and the summary the REAL_INPUT.md table quotes: medians, worst step, and how many
steps are inside the tool's tolerance bands.  `v` carries the known bf16-level
accumulation of two independent implementations (REAL_INPUT.md), so it is
reported, not judged; x_out / a_x_out / anchors / Euler are judged.
"""
import glob
import os
import sys

import numpy as np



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


def steps_of(d):
    ks = []
    for f in glob.glob(os.path.join(d, "x_out_*.npy")):
        b = os.path.basename(f)[len("x_out_"):-len(".npy")]
        if b.isdigit():
            ks.append(int(b))
    return sorted(ks)


def rel(a, b):
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-300)), \
        float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-300))


def main():
    mine, ref = sys.argv[1], sys.argv[2]
    ks = steps_of(mine)
    if not ks:
        print(f"{mine}: no x_out_*.npy yet")
        return 1
    n_anchor_rows = anchor_rows(ref)
    sch = np.load(os.path.join(os.path.dirname(os.path.abspath(ref)), "schedule.npz"))
    sig = sch["sigmas_video"].astype(np.float32)
    tsv = sch["timesteps_video"].astype(np.float32)

    print(f"{'step':>4} {'v relL2':>9} {'v cos':>11} {'a_v relL2':>10} {'x_out relL2':>11} "
          f"{'a_x relL2':>10} {'from dv':>9}  anchors euler")
    # x_out is x_in + (1-ratio)(1-t)*v, so with the reference's x_in its error is *exactly*
    # (1-ratio)(1-t)*dv - the fixed 2e-4 band only holds while that coefficient is small
    # (it is 2e-3 at step 0 and 0.2 at step 48 of this schedule, so x_out relL2 grows 100x
    # with a constant dv).  Judge x_out against the prediction instead of a constant.
    n_pred = 0
    vs, xs, axs, avs, xs_pred = [], [], [], [], []
    n_anchor = n_euler = n_xtol = n_axtol = 0
    for k in ks:
        p = lambda kind: os.path.join(mine, f"{kind}_{k}.npy")
        q = lambda kind: os.path.join(ref, f"{kind}_{k}.npy")
        if not os.path.exists(q("v")):
            print(f"{k:>4}  (no reference for this step)")
            continue
        vrel, vcos = rel(np.load(p("v")), np.load(q("v")))
        avrel, _ = rel(np.load(p("a_v")), np.load(q("a_v")))
        xrel, _ = rel(np.load(p("x_out")), np.load(q("x_out")))
        axrel, _ = rel(np.load(p("a_x_out")), np.load(q("a_x_out")))
        x_out = np.load(p("x_out"))
        x_in = np.load(q("x_in"))
        anchors = n_anchor_rows == 0 or np.array_equal(x_out[:n_anchor_rows], x_in[:n_anchor_rows])
        n_anchor += anchors
        # Euler consistency of rt's own (x_in, v) -> x_out
        n = n_anchor_rows
        t = np.float32(tsv[k])
        ratio = np.float32(sig[k + 1]) / np.float32(sig[k])
        den = x_in + (np.float32(1.0) - t) * np.load(p("v"))
        pred = ratio * x_in + (np.float32(1.0) - ratio) * den
        d = np.abs(pred[n:].astype(np.float64) - x_out[n:].astype(np.float64))
        euler = float(np.linalg.norm(d) / (np.linalg.norm(x_out[n:].astype(np.float64)) + 1e-300))
        ne = euler < 1e-6
        n_euler += ne

        n_axtol += axrel <= 2e-3
        # predicted x_out error: the same dv, amplified by the blend coefficient
        vm = np.load(p("v")).astype(np.float64)
        vr = np.load(q("v")).astype(np.float64)
        coef = (1.0 - float(sig[k + 1]) / float(sig[k])) * (1.0 - float(tsv[k]))
        pred = coef * (vm - vr)
        predrel = float(np.linalg.norm(pred[n:]) / (np.linalg.norm(x_out[n:].astype(np.float64)) + 1e-300))
        good = xrel <= max(2e-4, 1.05 * predrel)
        n_xtol += good
        vs.append(vrel); avs.append(avrel); xs.append(xrel); axs.append(axrel)
        xs_pred.append(predrel)
        print(f"{k:>4} {vrel:9.3e} {vcos:11.9f} {avrel:10.3e} {xrel:11.3e} {axrel:10.3e} "
              f"{predrel:9.3e}  {'bitwise' if anchors else 'MOVED':>7} {'ok' if ne else 'BAD'}")

    def stat(name, a, tol=None):
        a = np.array(a)
        line = (f"{name:<10} median {np.median(a):.2e}  mean {a.mean():.2e}  "
                f"min {a.min():.2e}  max {a.max():.2e}")
        if tol is not None:
            line += f"  in-tol(≤{tol:g}) {int((a <= tol).sum())}/{len(a)}"
        print(line)

    print()
    stat("v", vs)
    stat("a_v", avs, 2e-2)
    stat("x_out", xs, 2e-4)
    if xs_pred:
        r = [a / b for a, b in zip(xs, xs_pred) if b > 0]
        print(f"x_out vs (1-ratio)(1-t)*dv:  ratio median {np.median(r):.3f}  min {min(r):.3f}  "
              f"max {max(r):.3f}   (1.000 = the x_out error is exactly the amplified v error)")
    stat("a_x_out", axs, 2e-3)
    print(f"anchors pinned {n_anchor}/{len(vs)}   Euler exact {n_euler}/{len(vs)}   "
          f"x_out within max(band, predicted) {n_xtol}/{len(vs)}   "
          f"steps {min(ks)}-{max(ks)} ({len(vs)} steps)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
