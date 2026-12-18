"""T-02, offline (no ROS, no robot): reachability and conditioning of every place.

For the 9 cells and the 9 supply places, at the grasp, fly and wait heights, solve the inverse
kinematics (the solution the motion would use: nearest to home), and report the joint angles,
the nearest joint limit, the manipulability w = sqrt(det(J J^T)) and the smallest singular value
of J. Places with no solution inside the joint ranges are reported with the reason (FR-05 b).
Then plan P1 from every supply place to every cell and report rejected plans (sigma_min, qdot).

    ros2 run lite6_challenge challenge_survey [--config file.yaml] [--csv out.csv]
"""

import argparse
import math

import numpy as np

from lite6_ik.inverse_kinematics import inverse_kinematics, select_solution
from lite6_velocity.velocity_control import jacobian

from .geometry import Board, load_config, tool_transform
from .motion import home_in_board, home_q, place_steps, plan_steps

JOINT_RANGES_DEG = [(-360, 360), (-150, 150), (-3.5, 300), (-360, 360), (-124, 124), (-360, 360)]


def conditioning(q):
    J = jacobian(q)
    sv = np.linalg.svd(J, compute_uv=False)
    return float(np.prod(sv)), float(sv[-1])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--config')
    ap.add_argument('--csv')
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    b = Board(cfg)
    q_home = home_q(b, cfg)
    _, heading = home_in_board(cfg)
    T_tool_inv = np.linalg.inv(tool_transform(cfg))
    heights = {'grasp': float(cfg['grasp']['h_grasp']), 'fly': float(cfg['heights']['h_fly']),
               'wait': float(cfg['heights']['h_wait'])}
    places = Board.cells() + list(b.supply)
    rows, w_best = [], 0.0
    for name in places:
        for hname, h in heights.items():
            q = select_solution(inverse_kinematics(b.tcp_pose(b.place_b(name), h, heading) @ T_tool_inv), q_home)
            if q is None:
                rows.append((name, hname, None, None, None, None, 'no IK solution inside the joint ranges'))
                continue
            qd = np.degrees(q)
            margin = min(min(v - lo, hi - v) for v, (lo, hi) in zip(qd, JOINT_RANGES_DEG))
            w, s = conditioning(q)
            w_best = max(w_best, w)
            rows.append((name, hname, qd, margin, w, s, ''))
    print(f'{"place":6s} {"height":6s} {"q1..q6 (deg)":46s} {"limit":>6s} {"w/w_best":>8s} {"sigma":>7s}')
    worst = None
    for name, hname, qd, margin, w, s, why in rows:
        if qd is None:
            print(f'{name:6s} {hname:6s} REFUSED: {why}')
            continue
        r = w / w_best
        if worst is None or r < worst[0]:
            worst = (r, name, hname, s)
        print(f'{name:6s} {hname:6s} {" ".join(f"{v:7.1f}" for v in qd):46s} {margin:6.1f} {r:8.3f} {s:7.4f}')
    if worst:
        print(f'\nsmallest manipulability: {worst[0]:.3f} of the best, at {worst[1]} ({worst[2]}), sigma {worst[3]:.4f}')
    print(f'sigma_min threshold in the configuration: {cfg["limits"]["sigma_min"]}')
    print('\nP1 from every supply place to every cell (planned from home, nothing moves):')
    bad, mus = 0, []
    for slot in b.supply:
        for cell in Board.cells():
            steps, ok, reason = plan_steps(b, cfg, place_steps(b, cfg, slot, cell), q_home)
            sig = min((p.sigma_min for k, p in steps if k == 'move'), default=math.inf)
            qd = max((p.qdot_max for k, p in steps if k == 'move'), default=0.0)
            mu = min((p.mu_min for k, p in steps if k == 'move'), default=math.inf)
            mus.append((mu, slot, cell, sig))
            if not ok:
                bad += 1
                print(f'  {slot} -> {cell}: REJECTED: {reason}')
            elif a.csv is None and cell == 'b2':
                print(f'  {slot} -> {cell}: ok, sigma_min {sig:.4f}, conditioning {mu:.4f} m/rad, qdot_max {qd:.2f} rad/s')
    print(f'{bad} of {len(b.supply) * 9} rejected')
    if mus:
        mu, slot, cell, sig = min(mus)
        print(f'smallest conditioning along the commanded motion: {mu:.4f} m/rad ({slot} -> {cell}; '
              f'sigma_min(J) on that plan {sig:.4f}); threshold mu_min {cfg["limits"].get("mu_min", 0.0)}')
    if a.csv:
        with open(a.csv, 'w', encoding='utf-8') as f:
            f.write('place,height,q1,q2,q3,q4,q5,q6,limit_margin_deg,w_rel,sigma_min,reason\n')
            for name, hname, qd, margin, w, s, why in rows:
                if qd is None:
                    f.write(f'{name},{hname},,,,,,,,,,"{why}"\n')
                else:
                    f.write(f'{name},{hname},' + ','.join(f'{v:.2f}' for v in qd)
                            + f',{margin:.1f},{w / w_best:.4f},{s:.5f},\n')
        print(f'written {a.csv}')


if __name__ == '__main__':
    main()
