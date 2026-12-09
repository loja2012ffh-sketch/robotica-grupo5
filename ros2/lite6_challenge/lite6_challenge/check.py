"""Offline survey of primitive P1 (no ROS, no robot): plans every one-square diagonal
slide on the board, both directions, and reports which are rejected and why, with the
smallest singular value and the largest joint speed of each plan (T-02, PR-09, FR-07).

    ros2 run lite6_challenge challenge_check [config.yaml] [--csv out.csv]
    python3 -m lite6_challenge.check            (from src/, with PYTHONPATH set)
"""

import math
import sys

import numpy as np

from .geometry import Board, load_config
from .motion import home_q, plan_slide, tcp_from_q


def neighbours(board, sq):
    i, j = board.parse(sq)
    out = []
    for di in (-1, 1):
        for dj in (-1, 1):
            if 0 <= i + di < 8 and 0 <= j + dj < 8:
                out.append('abcdefgh'[i + di] + str(j + dj + 1))
    return out


def main(argv=None):
    sys.stdout.reconfigure(line_buffering=True)
    argv = list(sys.argv[1:] if argv is None else argv)
    csv = None
    if '--csv' in argv:
        k = argv.index('--csv')
        csv = argv[k + 1]
        del argv[k:k + 2]
    cfg = load_config(argv[0] if argv else None)
    board = Board(cfg)
    print(f'board frame: residual of the touched points {np.round(board.residual * 1000, 2).tolist()} mm')
    print(f'board centre in link_base: {np.round(board.to_base([0, 0], 0) * 1000, 1).tolist()} mm')
    qh = home_q(board, cfg)
    print(f'home q (deg): {np.round(np.degrees(qh), 2).tolist()}, TCP {np.round(tcp_from_q(qh, cfg)[:3, 3] * 1000, 1).tolist()} mm')

    print('a planear todas as jogadas (cerca de 30 s)...')
    rows, failed = [], []
    for o in board.dark_squares():
        for d in neighbours(board, o):
            plan = plan_slide(board, cfg, o, d)
            rows.append((o, d, plan.ok, plan.sigma_min, plan.qdot_max, plan.duration, plan.reason))
            if not plan.ok:
                failed.append(rows[-1])
    ok = [r for r in rows if r[2]]
    print(f'\nslides planned: {len(rows)}, accepted: {len(ok)}, rejected: {len(failed)}')
    if ok:
        print(f'accepted: sigma_min worst {min(r[3] for r in ok):.3f}, '
              f'qdot_max worst {max(r[4] for r in ok):.2f} rad/s, '
              f'duration {min(r[5] for r in ok):.1f}-{max(r[5] for r in ok):.1f} s')
    for o, d, _, s, qd, _, why in failed:
        print(f'  {o}->{d}: {why}')
    if csv:
        with open(csv, 'w', encoding='utf-8') as f:
            f.write('origin,dest,ok,sigma_min,qdot_max,duration,reason\n')
            for o, d, okk, s, qd, T, why in rows:
                f.write(f'{o},{d},{int(okk)},{s:.4f},{qd:.3f},{T:.2f},"{why}"\n')
        print(f'written {csv}')
    return 0 if not failed else 1


if __name__ == '__main__':
    sys.exit(main())
