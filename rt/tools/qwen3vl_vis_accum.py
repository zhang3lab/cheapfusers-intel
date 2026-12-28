#!/usr/bin/env python3
"""Compare native Qwen3-VL vision intermediates with HF CUDA intermediates.

The native tower can dump every stage with RT_QWEN_VISION_DEBUG (see
src/qwen3vl_vision.cpp).  This script runs the same pixels/grid through the HF
vision tower on CUDA, hooks the corresponding modules, and reports the
relative-L2 error after each operator.  The HF Q scale (4/3) in the native
rope72 kernel is undone on the HF side for the q_rope comparison.

Native dumps (on the XPU host):

    RT_QWEN_VISION_DEBUG=/mnt/dache/cheapfusers/.tmp/qwvis_img \
        ./build/qwen3vl_vision_test --which image --cards 4
    RT_QWEN_VISION_DEBUG=/mnt/dache/cheapfusers/.tmp/qwvis_ref2va \
        ./build/qwen3vl_vision_test --ref test/ref/qwen3vl_ref2va \
        --which image --cards 4 --loose

Compare (CUDA host):

    .venv-cuda/bin/python rt/tools/qwen3vl_vis_accum.py \
        --native-dir /mnt/dache/cheapfusers/.tmp/qwvis_img --tasks 1
    .venv-cuda/bin/python rt/tools/qwen3vl_vis_accum.py \
        --native-dir /mnt/dache/cheapfusers/.tmp/qwvis_ref2va \
        --ref-dir rt/test/ref/qwen3vl_ref2va --tasks 4

The HF side can also be run in FP32 and its final outputs / block outputs saved
for the A750 single-layer injection experiment (RT_QWEN_VISION_LAYER_IN):

    .venv-cuda/bin/python rt/tools/qwen3vl_vis_accum.py \
        --hf-dtype fp32 --save-hidden /tmp/hf_fp32 \
        --save-layers 9,10,26,27 --save-output /tmp/hf_fp32/out \
        --ref-dir rt/test/ref/qwen3vl_ref2va --tasks 4
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qwen3vl_ref as qr  # noqa: E402

from transformers.models.qwen3_vl import modeling_qwen3_vl as mv  # noqa: E402

DS_LAYERS = (9, 17, 25, 28)
STAGES = ['n', 'qkv', 'q_rope', 'k_rope', 'a', 'p', 'r', 'nn', 'f1', 'g', 'm', 'l']


def load_native(dumpdir: Path, tasks: int, tag: str, rows: int, cols: int) -> torch.Tensor:
    parts = []
    for t in range(tasks):
        p = dumpdir / f'r0_t{t}_{tag}.bin'
        u = np.fromfile(p, dtype=np.uint16)
        need = rows * cols
        if u.size < need:
            raise RuntimeError(f'{p}: {u.size} elements < {need}')
        parts.append(torch.from_numpy(u[:need].reshape(rows, cols)).view(torch.bfloat16))
    return torch.cat(parts, dim=0)


def metrics(nat: torch.Tensor, hf: torch.Tensor, worddiff: bool = True):
    a = nat.double().reshape(-1)
    b = hf.double().reshape(-1)
    d = a - b
    rel = float((d.square().sum() / b.square().sum().clamp_min(1e-30)).sqrt())
    cos = float((a @ b) / (a.norm() * b.norm() + 1e-30))
    mx = float(d.abs().max())
    wd = float('nan')
    if worddiff and nat.dtype == torch.bfloat16 and hf.dtype == torch.bfloat16:
        wd = float((nat.reshape(-1).view(torch.uint16)
                    != hf.reshape(-1).view(torch.uint16)).float().mean())
    return rel, cos, mx, wd


def install_capture(vis):
    cap = {}
    hooks = []
    state = {'L': 0}
    attn_map = {id(b.attn): i + 1 for i, b in enumerate(vis.blocks)}

    def save(name, out):
        if isinstance(out, tuple):
            out = out[0]
        cap[name] = out.detach().to('cpu')

    def fwd(name):
        def h(mod, inp, out):
            save(name, out)
        return h

    def pre(name):
        def h(mod, inp):
            save(name, inp[0])
        return h

    hooks.append(vis.patch_embed.register_forward_hook(fwd('patch')))
    for i, b in enumerate(vis.blocks):
        L = i + 1
        hooks.append(b.register_forward_pre_hook(pre(f'l{i}')))
        hooks.append(b.register_forward_hook(fwd(f'l{L}')))
        hooks.append(b.norm1.register_forward_hook(fwd(f'n{L}')))
        hooks.append(b.attn.qkv.register_forward_hook(fwd(f'qkv{L}')))
        hooks.append(b.attn.proj.register_forward_pre_hook(pre(f'a{L}')))
        hooks.append(b.attn.proj.register_forward_hook(fwd(f'p{L}')))
        hooks.append(b.norm2.register_forward_pre_hook(pre(f'r{L}')))
        hooks.append(b.norm2.register_forward_hook(fwd(f'nn{L}')))
        hooks.append(b.mlp.linear_fc1.register_forward_hook(fwd(f'f1{L}')))
        hooks.append(b.mlp.act_fn.register_forward_hook(fwd(f'g{L}')))
        hooks.append(b.mlp.register_forward_hook(fwd(f'm{L}')))
        hooks.append(b.attn.register_forward_pre_hook(
            lambda mod, inp, _id=id(b.attn): state.__setitem__('L', attn_map[_id])))

    orig_rope = mv.apply_rotary_pos_emb_vision

    def rope(q, k, cos, sin):
        out = orig_rope(q, k, cos, sin)
        L = state['L']
        cap[f'q{L}'] = out[0].detach().to('cpu')
        cap[f'k{L}'] = out[1].detach().to('cpu')
        return out

    mv.apply_rotary_pos_emb_vision = rope
    for j, merger in enumerate(vis.deepstack_merger_list):
        L = vis.deepstack_visual_indexes[j] + 1
        hooks.append(merger.norm.register_forward_hook(fwd(f'mn{L}')))
        hooks.append(merger.linear_fc1.register_forward_hook(fwd(f'mf1{L}')))
        hooks.append(merger.act_fn.register_forward_hook(fwd(f'mg{L}')))
        hooks.append(merger.linear_fc2.register_forward_hook(fwd(f'mo{L}')))
    for mod, tag in [(vis.merger.norm, 'mn28'), (vis.merger.linear_fc1, 'mf128'),
                     (vis.merger.act_fn, 'mg28'), (vis.merger.linear_fc2, 'mo28')]:
        hooks.append(mod.register_forward_hook(fwd(tag)))
    return cap, hooks, orig_rope


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--native-dir', type=Path, default=None,
                    help='directory written by RT_QWEN_VISION_DEBUG (omit to only save HF states)')
    ap.add_argument('--ref-dir', type=Path, default=Path('test/ref/qwen3vl'))
    ap.add_argument('--tag', default='image')
    ap.add_argument('--tasks', type=int, default=1,
                    help='number of temporal tasks in the native dump (1 image, 4 Ref2VA)')
    ap.add_argument('--hf-dtype', choices=['bf16', 'fp32'], default='bf16')
    ap.add_argument('--save-hidden', type=Path, default=None,
                    help='save HF block outputs as raw BF16 [N,1152] files')
    ap.add_argument('--save-layers', default='',
                    help='comma-separated block outputs to save, e.g. 9,10,26,27')
    ap.add_argument('--save-output', type=Path, default=None,
                    help='save HF final pooler/deepstack as float32 .npy files')
    ap.add_argument('--only-layers', default='',
                    help='comma-separated native layers to compare, e.g. 10 or 27 '
                         '(single-layer probe dumps contain only that layer)')
    ap.add_argument('--csv', type=Path, default=None)
    a = ap.parse_args()

    dtype = torch.float32 if a.hf_dtype == 'fp32' else torch.bfloat16
    dev = torch.device('cuda')
    torch.set_grad_enabled(False)
    model, lm, vis = qr.build_meta_model(1, dev)
    reader = qr.ShardReader(qr.TE)
    qr.load_static(vis, 'model.visual.', reader, dev, dtype)

    pix_u16 = np.load(a.ref_dir / f'vision_{a.tag}_pixels.npy')
    grid = np.load(a.ref_dir / f'vision_{a.tag}_grid.npy')
    pix = torch.from_numpy(pix_u16).view(torch.bfloat16).to(dev)
    grid_t = torch.from_numpy(grid).to(torch.int64).to(dev)
    print(f'case tag={a.tag} dtype={a.hf_dtype} grid={grid_t.tolist()} '
          f'pix={tuple(pix.shape)} tasks={a.tasks}')

    cap, hooks, orig_rope = install_capture(vis)
    with torch.inference_mode():
        out = vis(pix, grid_thw=grid_t)
        torch.cuda.synchronize()

    # The HF forward computes pos_embeds inline; reproduce the same expression.
    ind, w = mv.get_vision_interpolation_indices_and_weights(
        grid_t, vis.num_grid_per_side, vis.interpolation_mode,
        vis.interpolation_align_corners, vis.spatial_merge_size, kwargs={})
    pos = (vis.pos_embed(ind) * w[:, :, None]).sum(1)
    cap['pos'] = pos.detach().to('cpu').to(dtype)

    mv.apply_rotary_pos_emb_vision = orig_rope
    for h in hooks:
        h.remove()

    N = int(grid_t.prod())
    n_per = N // a.tasks
    n4 = n_per // 4
    only = {int(x) for x in a.only_layers.split(',') if x.strip()}
    print(f'N_total={N} n_per_task={n_per} n4_per_task={n4} only_layers={sorted(only)}')

    if a.save_hidden:
        a.save_hidden.mkdir(parents=True, exist_ok=True)
        layers = [int(x) for x in a.save_layers.split(',') if x.strip()]
        for L in layers:
            t = cap[f'l{L}'].detach().to(torch.bfloat16).cpu().contiguous()
            path = a.save_hidden / f'hf_l{L}.bf16.bin'
            t.view(torch.uint16).numpy().tofile(path)
            print(f'saved {path} {tuple(t.shape)}')
            if dtype == torch.float32:
                t32 = cap[f'l{L}'].detach().to(torch.float32).cpu().contiguous()
                path32 = a.save_hidden / f'hf_l{L}.fp32.bin'
                t32.numpy().tofile(path32)
                print(f'saved {path32} {tuple(t32.shape)}')

    if a.save_output:
        a.save_output.mkdir(parents=True, exist_ok=True)
        np.save(a.save_output / 'pooler.npy', out.pooler_output.float().cpu().numpy())
        for i, d in enumerate(out.deepstack_features):
            np.save(a.save_output / f'deepstack{i}.npy', d.float().cpu().numpy())
        print(f'saved HF final outputs -> {a.save_output}')

    if a.native_dir is None:
        print('no --native-dir: skipped native comparison')
        return 0

    rows = []

    def add(case, layer, stage, nat, hf):
        rel, cos, mx, wd = metrics(nat, hf)
        rows.append((case, layer, stage, rel, cos, mx, wd))

    if not only:
        add('tower', 0, 'patch',
            load_native(a.native_dir, a.tasks, 'patch', n_per, 1152), cap['patch'])
        add('tower', 0, 'pos',
            load_native(a.native_dir, a.tasks, 'pos', n_per, 1152), cap['pos'])
        add('tower', 0, 'l0',
            load_native(a.native_dir, a.tasks, 'l0', n_per, 1152), cap['l0'])

    for L in (sorted(only) if only else range(1, 28)):
        for tag, hfkey, cols in [('n', f'n{L}', 1152), ('qkv', f'qkv{L}', 3456),
                                 ('a', f'a{L}', 1152), ('p', f'p{L}', 1152),
                                 ('r', f'r{L}', 1152), ('nn', f'nn{L}', 1152),
                                 ('f1', f'f1{L}', 4304), ('g', f'g{L}', 4304),
                                 ('m', f'm{L}', 1152), ('l', f'l{L}', 1152)]:
            nat = load_native(a.native_dir, a.tasks, f'{tag}{L}', n_per, cols)
            add('tower', L, tag, nat, cap[hfkey])
        qk = load_native(a.native_dir, a.tasks, f'qk{L}', n_per, 4096)
        qn = qk[:, :2048].reshape(N, 16, 128)[:, :, :72]
        kn = qk[:, 2048:].reshape(N, 16, 128)[:, :, :72]
        qref = cap[f'q{L}'].double() * (4.0 / 3.0)
        kref = cap[f'k{L}'].double()
        relq, cosq, mxq, _ = metrics(qn, qref, worddiff=False)
        relk, cosk, mxk, _ = metrics(kn, kref, worddiff=False)
        rows.append(('tower', L, 'q_rope', relq, cosq, mxq, float('nan')))
        rows.append(('tower', L, 'k_rope', relk, cosk, mxk, float('nan')))

    for L in DS_LAYERS:
        if only and L not in only:
            continue
        nat_mn = load_native(a.native_dir, a.tasks, f'mn{L}',
                             n_per if L == 28 else n4, 1152 if L == 28 else 4608)
        add('merger', L, 'mn', nat_mn, cap[f'mn{L}'])
        for tag, hfkey, cols in [('mf1', f'mf1{L}', 4608), ('mg', f'mg{L}', 4608),
                                 ('mo', f'mo{L}', 5120)]:
            nat = load_native(a.native_dir, a.tasks, f'{tag}{L}', n4, cols)
            add('merger', L, tag, nat, cap[hfkey])

    if a.csv:
        with open(a.csv, 'w', newline='') as f:
            wr = csv.writer(f)
            wr.writerow(['case', 'layer', 'stage', 'rel', 'cos', 'maxabs', 'worddiff'])
            for r in rows:
                wr.writerow([r[0], r[1], r[2], f'{r[3]:.8g}', f'{r[4]:.10g}', f'{r[5]:.8g}',
                             '' if math.isnan(r[6]) else f'{r[6]:.8g}'])

    print('\n== block-output l[L] ==')
    print(f'{"L":>3} {"rel%":>10} {"cos":>12} {"maxabs":>10} {"worddiff%":>10}')
    for r in rows:
        if r[0] == 'tower' and r[2] == 'l' and 1 <= r[1] <= 27:
            print(f'{r[1]:>3} {100 * r[3]:>10.5f} {r[4]:>12.8f} {r[5]:>10.4g} '
                  f'{100 * r[6]:>10.4f}')

    print('\n== stage rel% at selected layers ==')
    sel = sorted(only) if only else [1, 2, 4, 8, 16, 24, 27]
    print(f'{"stage":>8} ' + ' '.join(f'L{L:<6}' for L in sel))
    for st in STAGES:
        vals = []
        for L in sel:
            v = [r[3] for r in rows if r[0] == 'tower' and r[1] == L and r[2] == st]
            vals.append(v[0] if v else float('nan'))
        print(f'{st:>8} ' + ' '.join(f'{100 * v:7.3f}' for v in vals))

    print('\n== per-stage rel% over layers 1..27 (mean / max) ==')
    for st in STAGES:
        vals = [r[3] for r in rows if r[0] == 'tower' and 1 <= r[1] <= 27 and r[2] == st]
        if not vals:
            continue
        print(f'{st:>8} mean={100 * sum(vals) / len(vals):8.4f} '
              f'max={100 * max(vals):8.4f} L1={100 * vals[0]:8.4f} L27={100 * vals[-1]:8.4f}')

    print('\n== merger stages ==')
    for L in DS_LAYERS:
        if not any(r[0] == 'merger' and r[1] == L for r in rows):
            continue
        vals = {st: [r[3] for r in rows if r[0] == 'merger' and r[1] == L
                     and r[2] == st][0] for st in ['mn', 'mf1', 'mg', 'mo']}
        print(f'L{L}: mn={100 * vals["mn"]:.4f}% mf1={100 * vals["mf1"]:.4f}% '
              f'mg={100 * vals["mg"]:.4f}% mo={100 * vals["mo"]:.4f}%')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
