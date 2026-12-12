"""Fit the sim's Spot model to the robot's own step logs and write `spot_data/sim_dynamics.json`.

Every `steps.csv` whose run flags name a robot (not `sim`) is read. Per control step the log holds
the commanded body velocity, the vision-frame pose and the measured period `dt`:

- velocity:  v_t = a * v_{t-1} + b * c_t + e,  e ~ N(0, sigma)   per body axis (vx, vy, wz), on
             unblocked steps, with the body velocity taken from the pose differences
- frame:     the logged (vx, vy) is the odom-frame velocity, a run-constant rotation away from the
             vision-frame pose, and the sim reports it the same way

Usage: python -m deploy.fit_sim_dynamics [run_root ...]
"""
import csv
import glob
import json
import math
import os
import sys

import numpy as np

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(_REPO, 'spot_data', 'sim_dynamics.json')


def robot_logs(roots):
    for root in roots:
        for path in sorted(glob.glob(os.path.join(root, '**', 'steps.csv'), recursive=True)):
            flags = os.path.join(os.path.dirname(path), 'flags.json')
            if os.path.exists(flags) and json.load(open(flags)).get('robot_hostname', 'sim') != 'sim':
                yield path


def _num(v):
    try:
        return float(v) if v not in (None, '') else float('nan')
    except ValueError:
        return None


def load(path):
    rows = list(csv.DictReader(line for line in open(path, errors='ignore') if '\x00' not in line))
    cols = ('x', 'y', 'yaw', 'vx', 'vy', 'wz', 'commanded_vx', 'commanded_vy', 'commanded_wz', 'dt', 'episode_step')
    rows = [r for r in rows if all(_num(r.get(c)) is not None for c in cols)]
    out = {c: np.array([_num(r[c]) for r in rows]) for c in cols}
    out['blocked'] = np.array([r['blocked'] == 'True' for r in rows])
    out['jump'] = np.array([r.get('jump') == 'True' for r in rows])
    out['run'] = np.full(len(rows), hash(path) % 10**9)
    return out


def fit(roots):
    logs = [load(p) for p in robot_logs(roots)]
    assert logs, f'no robot steps.csv under {roots}'
    rows, offsets = [], []
    for l in logs:
        e, dt, jump = l['episode_step'], l['dt'], l['jump']
        good = (dt > 0.05) & (dt < 0.3) & ~jump
        # steps t whose own and previous transition are consecutive, on time and jump-free
        ok = (e[2:] == e[1:-1] + 1) & (e[1:-1] == e[:-2] + 1) & good[2:] & good[1:-1]
        i = np.nonzero(ok)[0] + 2
        if len(i) < 100:
            continue

        def body(j):
            wx = (l['x'][j] - l['x'][j - 1]) / dt[j]
            wy = (l['y'][j] - l['y'][j - 1]) / dt[j]
            yaw = l['yaw'][j - 1]
            return np.cos(yaw) * wx + np.sin(yaw) * wy, -np.sin(yaw) * wx + np.cos(yaw) * wy, wx + 1j * wy

        bx, by, w = body(i)
        bx0, by0, _ = body(i - 1)
        # the logged (vx, vy) is the world velocity in a frame rotated by a fixed angle per run
        z = l['vx'][i] + 1j * l['vy'][i]
        angle = np.angle(np.sum(z * np.conj(w)))
        offsets.append(float(np.corrcoef(np.real(z * np.exp(-1j * angle)), np.real(w))[0, 1]))
        rows.append(np.c_[bx, by, l['wz'][i], bx0, by0, l['wz'][i - 1],
                          l['commanded_vx'][i], l['commanded_vy'][i], l['commanded_wz'][i], l['blocked'][i]])
    A = np.concatenate(rows)
    free = A[:, 9] == 0
    model = {'n_steps': int(len(A)), 'n_runs': len(rows)}
    for k, axis in enumerate(('vx', 'vy', 'wz')):
        X, y = A[free][:, [3 + k, 6 + k]], A[free][:, k]
        (a, b), *_ = np.linalg.lstsq(X, y, rcond=None)
        model[axis] = {'a': float(a), 'b': float(b), 'sigma': float((y - X @ [a, b]).std())}
    # vision-frame pose; (vx, vy) observed in an odom frame at a run-constant rotation from it
    model['vel_frame'] = 'odom'
    model['vel_frame_fit_corr_median'] = float(np.median(offsets))
    model['blocked_fraction'] = float(1 - free.mean())
    return model


if __name__ == '__main__':
    roots = sys.argv[1:] or [os.path.join(_REPO, 'exp', 'spot_session_jetson')]
    model = fit(roots)
    json.dump(model, open(OUT, 'w'), indent=1)
    print(json.dumps(model, indent=1))
