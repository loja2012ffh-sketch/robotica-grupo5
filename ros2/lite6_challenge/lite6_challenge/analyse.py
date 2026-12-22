"""Measured values from the logs (no ROS, no robot): what the report and the session need.

Every motion leaves <stamp>_<command>_plan.csv (planned samples, segment labels) and
<stamp>_<command>_meas.csv (measured joint angles); every command leaves one line in moves.csv.
From the measured angles, by forward kinematics and the Jacobian (TCP speed = J(q) qdot):

    last        T-05 in the session: TCP speed profile of the last approach executed, the final
                approach segment and the transit peak identified (PR-04), a CSV and a plot
    campaign    T-03 / T-05 over every motion in the log folder: PR-03 (horizontal deviation and
                tool tilt in the final descent and the lift), PR-04 (approach speed, transit
                peak), PR-05 (clearance of the carried mark over the placed marks' tops)
    summary     from moves.csv: home angles and their spread (T-06), cycle times (PR-06),
                stop times (T-08 c), recovery times (PR-07), refusals and aborts (FR-05 to FR-07)

    ros2 run lite6_challenge challenge_analyse last|campaign|summary [--dir LOGS] [--config file]
"""

import argparse
import csv
import glob
import math
import os

import numpy as np

from lite6_kinematics.forward_kinematics import forward_kinematics
from lite6_velocity.velocity_control import jacobian

from .geometry import Board, load_config, tool_transform

DESCENT = ('descent', 'approach')
LIFT = ('lift', 'retract')
TRANSIT = ('transit', 'fly', 'return')


def read_csv(path):
    with open(path, encoding='utf-8') as f:
        rows = list(csv.reader(f))
    out = []
    for r in rows[1:]:
        if len(r) == len(rows[0]) + 1 and r[3].startswith('turn '):    # logs before 22/12 17:15: comma in the outcome
            r = r[:4] + [r[4] + ',' + r[5]] + r[6:]
        out.append(dict(zip(rows[0], r)))
    return out


def load_motion(base, cfg, board):
    """Measured samples of one motion: t, TCP in {B}, tool tilt (deg), TCP speed, plan label."""
    meas = read_csv(base + '_meas.csv')
    plan = read_csv(base + '_plan.csv') if os.path.exists(base + '_plan.csv') else []
    t = np.array([float(r['t']) for r in meas])
    q = np.array([[float(r[f'q{k}']) for k in range(1, 7)] for r in meas])
    keep = np.concatenate([[True], np.diff(t) > 1e-6])           # repeated stamps (simulation clock)
    t, q = t[keep], q[keep]
    if len(t) < 5 or t[-1] - t[0] < 0.1:
        return None
    # resample on a uniform 20 ms grid: the joint_states stamps are irregular (bursts in simulation),
    # and finite differences over them give false speed peaks
    tg = np.arange(t[0], t[-1], 0.02)
    q = np.column_stack([np.interp(tg, t, q[:, k]) for k in range(6)])
    t = tg
    T_tool = tool_transform(cfg)
    B_inv = np.linalg.inv(board.T)
    p_b, tilt = [], []
    for qk in q:
        Tb = B_inv @ forward_kinematics(qk) @ T_tool
        p_b.append(Tb[:3, 3])
        tilt.append(math.degrees(math.acos(max(-1.0, min(1.0, -Tb[2, 2])))))   # tool z vs -z_B
    p_b = np.array(p_b)
    v = np.linalg.norm(np.gradient(p_b, t, axis=0), axis=1)        # TCP speed (m/s)
    if plan:
        tp = np.array([float(r['t']) for r in plan])
        lab = [r['segment'] for r in plan]
        labels = [lab[min(int(np.searchsorted(tp, tk)), len(lab) - 1)] for tk in t]
    else:
        labels = ['?'] * len(t)
    return {'name': os.path.basename(base), 't': t, 'p': p_b, 'tilt': np.array(tilt),
            'v': v, 'label': labels}


def motions(folder):
    return sorted(f[:-len('_meas.csv')] for f in glob.glob(os.path.join(folder, '*_meas.csv')))


def idx(m, names):
    return [k for k, l in enumerate(m['label']) if l in names]


def segment_runs(m, names):
    """Contiguous runs of samples whose label is in names."""
    runs, cur = [], []
    for k, l in enumerate(m['label']):
        if l in names:
            cur.append(k)
        elif cur:
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    return runs


def settled(m, run, skip=0.25):
    """The samples of a run after its first `skip` s: the arm follows the plan with a lag, so the
    first samples labelled as the approach still carry the end of the descent's deceleration."""
    t0 = m['t'][run[0]]
    return [k for k in run if m['t'][k] - t0 >= skip] or run


def vertical_metrics(m, run, anchor):
    """Largest horizontal distance of the TCP from the vertical through the anchor sample, tilt."""
    xy0 = m['p'][anchor, :2]
    dev = max(float(np.linalg.norm(m['p'][k, :2] - xy0)) for k in run)
    tilt = max(float(m['tilt'][k]) for k in run)
    return dev, tilt


def clearance(m, cfg):
    """Smallest clearance (m) between the carried mark's bottom and the placed marks' tops while
    flying over the grid (any cell may be occupied), or None if the motion carries nothing."""
    k = idx(m, ('fly',))
    if not k:
        return None
    h_grasp = float(cfg['grasp']['h_grasp'])
    top = float(cfg['mark']['height'])
    reach = 1.5 * float(cfg['board']['cell']) + 0.0205          # the grid and an X's arm beyond it
    over = [j for j in k if abs(m['p'][j, 0]) <= reach and abs(m['p'][j, 1]) <= reach]
    if not over:
        return None
    return min(float(m['p'][j, 2]) - h_grasp for j in over) - top


def cmd_last(folder, cfg, board):
    for base in reversed(motions(folder)):
        m = load_motion(base, cfg, board)
        if m and idx(m, ('approach',)):
            break
    else:
        print(f'no approach in {folder}')
        return 1
    v_c, v_p = float(cfg['velocity']['v_contact']), float(cfg['velocity']['v_peak'])
    runs = segment_runs(m, ('approach',))
    last = runs[-1]
    v_app = max(float(m['v'][k]) for k in settled(m, last))
    tr = idx(m, TRANSIT)
    peak = max((float(m['v'][k]) for k in tr), default=float('nan'))
    print(f'T-05, last approach executed: {m["name"]}')
    print(f'  final approach segment: t {m["t"][last[0]]:.2f}-{m["t"][last[-1]]:.2f} s, '
          f'measured max speed {v_app * 1000:.1f} mm/s vs v_contact {v_c * 1000:.1f} mm/s '
          f'({(v_app / v_c - 1) * 100:+.0f} %; PR-04 threshold +20 %, target +5 %)')
    if tr:
        print(f'  transit peak {peak * 1000:.1f} mm/s vs v_peak {v_p * 1000:.0f} mm/s '
              f'({peak / v_p * 100:.0f} %; threshold >= 80 %, target >= 95 %)')
    else:
        print('  (no transit in this motion: the peak is in the motion before it)')
    out = os.path.join(folder, m['name'] + '_speed.csv')
    with open(out, 'w', encoding='utf-8') as f:
        f.write('t,segment,v_mm_s,x_mm,y_mm,z_mm,tilt_deg\n')
        for k in range(len(m['t'])):
            f.write(f'{m["t"][k]:.3f},{m["label"][k]},{m["v"][k] * 1000:.2f},'
                    + ','.join(f'{c * 1000:.2f}' for c in m['p'][k]) + f',{m["tilt"][k]:.3f}\n')
    print(f'  profile: {out}')
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 3.5))
        ax.plot(m['t'], m['v'] * 1000, color='#1f4e79', lw=1.5, label='TCP speed (measured)')
        ax.axvspan(m['t'][last[0]], m['t'][last[-1]], color='#f4b183', alpha=0.4, label='final approach')
        ax.axhline(v_c * 1000 * 1.2, color='#c00000', lw=1, ls='--', label='v_contact + 20 %')
        ax.set_xlabel('t (s)')
        ax.set_ylabel('mm/s')
        ax.set_title(m['name'])
        ax.legend(loc='upper right', fontsize=8)
        fig.tight_layout()
        png = out.replace('.csv', '.png')
        fig.savefig(png, dpi=120)
        print(f'  plot: {png}')
    except Exception as e:
        print(f'  (no plot: {e})')
    return 0


def cmd_campaign(folder, cfg, board):
    v_c, v_p = float(cfg['velocity']['v_contact']), float(cfg['velocity']['v_peak'])
    rows = []
    for base in motions(folder):
        m = load_motion(base, cfg, board)
        if not m:
            continue
        r = {'name': m['name']}
        for run in segment_runs(m, DESCENT):
            dev, tilt = vertical_metrics(m, settled(m, run), run[-1])
            r['desc_dev'] = max(r.get('desc_dev', 0.0), dev)
            r['desc_tilt'] = max(r.get('desc_tilt', 0.0), tilt)
        for run in segment_runs(m, LIFT):
            dev, tilt = vertical_metrics(m, run, run[0])
            r['lift_dev'] = max(r.get('lift_dev', 0.0), dev)
            r['lift_tilt'] = max(r.get('lift_tilt', 0.0), tilt)
        app = [k for run in segment_runs(m, ('approach',)) for k in settled(m, run)]
        if app:
            r['v_app'] = max(float(m['v'][k]) for k in app)
        tr = idx(m, TRANSIT)
        if tr:
            r['peak'] = max(float(m['v'][k]) for k in tr)
        c = clearance(m, cfg)
        if c is not None:
            r['clear'] = c
        if len(r) > 1:
            rows.append(r)
    if not rows:
        print(f'no motions in {folder}')
        return 1

    def stat(key, scale=1000.0):
        vals = [r[key] * scale for r in rows if key in r]
        return (len(vals), max(vals), float(np.mean(vals))) if vals else (0, float('nan'), float('nan'))

    print(f'campaign: {len(rows)} motions in {folder}')
    for key, what in (('desc_dev', 'PR-03 horizontal deviation, final descent (mm)'),
                      ('lift_dev', 'PR-03 horizontal deviation, lift (mm)')):
        n, mx, mean = stat(key)
        print(f'  {what}: n {n}, max {mx:.2f}, mean {mean:.2f}  (threshold < 3, target < 1)')
    for key, what in (('desc_tilt', 'PR-03 tool tilt, final descent (deg)'),
                      ('lift_tilt', 'PR-03 tool tilt, lift (deg)')):
        n, mx, mean = stat(key, 1.0)
        print(f'  {what}: n {n}, max {mx:.2f}, mean {mean:.2f}  (threshold < 3, target < 1)')
    n, mx, mean = stat('v_app')
    print(f'  PR-04 final approach speed (mm/s): n {n}, max {mx:.1f} vs v_contact {v_c * 1000:.1f} '
          f'({(mx / (v_c * 1000) - 1) * 100:+.0f} %; threshold +20 %, target +5 %)')
    peaks = [r['peak'] for r in rows if 'peak' in r and 'v_app' in r]
    if peaks:
        print(f'  PR-04 transit peak (mm/s): n {len(peaks)}, min {min(peaks) * 1000:.1f} vs v_peak {v_p * 1000:.0f} '
              f'({min(peaks) / v_p * 100:.0f} %; threshold >= 80 %, target >= 95 %)')
    cl = [r['clear'] for r in rows if 'clear' in r]
    if cl:
        print(f'  PR-05 clearance over the placed marks (mm): n {len(cl)}, min {min(cl) * 1000:.1f} '
              f'(threshold >= 10, target >= 20)')
    out = os.path.join(folder, 'campaign.csv')
    keys = ['name', 'desc_dev', 'desc_tilt', 'lift_dev', 'lift_tilt', 'v_app', 'peak', 'clear']
    with open(out, 'w', encoding='utf-8') as f:
        f.write(','.join(keys) + '\n')
        for r in rows:
            f.write(','.join(r['name'] if k == 'name' else (f'{r[k]:.6f}' if k in r else '') for k in keys) + '\n')
    print(f'  per motion: {out}')
    return 0


def cmd_summary(folder):
    path = os.path.join(folder, 'moves.csv')
    if not os.path.exists(path):
        print(f'no {path}')
        return 1
    rows = read_csv(path)
    homes = [r for r in rows if r['command'] in ('home', 'abort home') or r['command'].startswith('turn')]
    q = [[float(v) for v in r['q_measured_deg'].split()] for r in homes
         if r['q_measured_deg'] and r['outcome'].startswith(('done', 'turn'))]
    print(f'summary of {path}: {len(rows)} lines')
    if len(q) >= 2:
        q = np.array(q)
        print(f'  T-06 home angles over {len(q)} arrivals: spread (max - min) per joint (deg) '
              + ' '.join(f'{s:.3f}' for s in q.max(axis=0) - q.min(axis=0)) + '  (pass < 0.5)')
    turns = [r for r in rows if r['command'].startswith('turn ')]
    for r in turns:
        print(f'  PR-06 {r["command"]}: {r["outcome"]}')
    for r in rows:
        if r['outcome'].startswith('stopped in'):
            print(f'  T-08 c {r["command"]}: {r["outcome"]}')
        if 'recovery' in r['reason']:
            print(f'  PR-07 {r["command"]}: {r["reason"]}')
        if r['outcome'] in ('rejected', 'refused', 'aborted') or r['outcome'].startswith(('fault', 'grasp')):
            print(f'  {r["outcome"]}: {r["command"]}: {r["reason"][:120]}')
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('what', choices=['last', 'campaign', 'summary'])
    ap.add_argument('--dir', default=os.path.expanduser('~/shared/challenge/registos'))
    ap.add_argument('--config')
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    board = Board(cfg)
    if a.what == 'last':
        return cmd_last(a.dir, cfg, board)
    if a.what == 'campaign':
        return cmd_campaign(a.dir, cfg, board)
    return cmd_summary(a.dir)


if __name__ == '__main__':
    raise SystemExit(main())
