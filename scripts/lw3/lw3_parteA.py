"""Parte A.2 do LW3: exequibilidade das circunferencias e sigma(J) ao longo delas, sem ROS.

    python lw3_parteA.py [<pasta src>] [--own cx cy cz r]

Para cada circunferencia: parte de S0 = [0, 30, 60, 0, 60, 0] graus, seleciona com a IK do
LW2 a solucao do ponto inicial mais proxima, e segue a circunferencia (720 pontos) escolhendo
em cada ponto a solucao mais proxima da anterior (select_solution). Reporta:
  * se todos os pontos tem solucao dentro das gamas;
  * se a configuracao do braco (ombro, cotovelo, pulso) se mantem;
  * o maior salto de junta entre pontos consecutivos;
  * o menor valor singular de J e a maior |qdot| da malha aberta (J^-1 V_d);
e escreve parteA_<nome>.csv com alpha, q, sigma_min, qdot.
"""

import argparse
import csv
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SRC = os.path.join(HERE, '..', '..', 'A', 'robotica', 'src')

CIRCLES = {'C1': ((0.25, 0.00, 0.20), 0.05),
           'C2': ((0.20, 0.12, 0.25), 0.05),
           'C3': ((0.07, 0.00, 0.25), 0.05)}
S0 = np.radians([0, 30, 60, 0, 60, 0])
ALPHA_DOT = math.pi / 2


def branch(q, T, vc):
    """(ombro, cotovelo, pulso) da solucao q para a pose T: sinais de r, theta3 - phi e q5."""
    W = T[:3, 3] - 0.0615 * T[:3, 2]
    r = math.cos(q[0]) * W[0] + math.sin(q[0]) * W[1]
    phi = math.atan2(0.2276, 0.087)
    th3 = q[2] - math.pi / 2
    elbow = math.remainder(th3 - phi, 2 * math.pi)
    return (int(np.sign(r)), int(np.sign(elbow)), int(np.sign(q[4])))


def study(name, c, r, ik, select, vc, n=720, write_dir=None):
    c = np.asarray(c, dtype=float)
    q_prev = S0
    rows, branches = [], set()
    ok, max_jump = True, 0.0
    for k in range(n + 1):
        alpha = 2 * math.pi * k / n
        T, V = vc.circle_reference(alpha / ALPHA_DOT, c, r, ALPHA_DOT)
        q = select(ik(T), q_prev)
        if q is None:
            ok = False
            rows.append({'alpha_deg': math.degrees(alpha), 'sem_solucao': 1})
            continue
        if k:
            max_jump = max(max_jump, float(np.abs(q - q_prev).max()))
        branches.add(branch(q, T, vc))
        J = vc.jacobian(q)
        sig = float(np.linalg.svd(J, compute_uv=False)[-1])
        qd = np.linalg.solve(J, V)
        row = {'alpha_deg': math.degrees(alpha), 'sem_solucao': 0, 'sigma_min': sig,
               'qdot_max': float(np.abs(qd).max())}
        row.update({f'q{i + 1}_deg': math.degrees(q[i]) for i in range(6)})
        row.update({f'qdot{i + 1}': qd[i] for i in range(6)})
        rows.append(row)
        q_prev = q
    good = [x for x in rows if not x['sem_solucao']]
    res = {
        'nome': name, 'centro': tuple(c), 'raio': r,
        'todos_com_solucao': ok, 'configuracoes': sorted(branches),
        'mesma_configuracao': len(branches) == 1, 'maior_salto_deg': math.degrees(max_jump),
        'sigma_min': min((x['sigma_min'] for x in good), default=float('nan')),
        'sigma_max_ao_longo': max((x['sigma_min'] for x in good), default=float('nan')),
        'qdot_max': max((x['qdot_max'] for x in good), default=float('nan')),
    }
    if write_dir:
        keys = sorted({k for x in rows for k in x}, key=lambda k: (k != 'alpha_deg', k))
        with open(os.path.join(write_dir, f'parteA_{name}.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument('src', nargs='?', default=DEFAULT_SRC)
    p.add_argument('--own', type=float, nargs=4, metavar=('cx', 'cy', 'cz', 'r'))
    p.add_argument('--out', default=HERE)
    a = p.parse_args()
    for pkg in ('lite6_kinematics', 'lite6_ik', 'lite6_velocity'):
        sys.path.insert(0, os.path.join(a.src, pkg))
    from lite6_ik.inverse_kinematics import inverse_kinematics, select_solution
    from lite6_velocity import velocity_control as vc

    circles = dict(CIRCLES)
    if a.own:
        circles['propria'] = (tuple(a.own[:3]), a.own[3])
    for name, (c, r) in circles.items():
        res = study(name, c, r, inverse_kinematics, select_solution, vc, write_dir=a.out)
        print(f"{name}: centro {res['centro']} r={res['raio']}  solucao em todos: {res['todos_com_solucao']}  "
              f"mesma configuracao: {res['mesma_configuracao']} {res['configuracoes']}  "
              f"maior salto {res['maior_salto_deg']:.2f} deg  sigma_min {res['sigma_min']:.4f}  "
              f"max|qdot| aberta {res['qdot_max']:.3f} rad/s")


if __name__ == '__main__':
    main()
