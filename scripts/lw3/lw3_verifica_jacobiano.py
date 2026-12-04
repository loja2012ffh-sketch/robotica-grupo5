"""Verificacao do Jacobiano e da referencia do LW3, sem ROS.

    python lw3_verifica_jacobiano.py <pasta src do workspace>

1. J(q) analitico (geometrico) contra diferencas finitas centradas da cinematica direta:
   coluna i = [ (p(q + h e_i) - p(q - h e_i)) / 2h ; vee(dR R^T) / 2h ].
2. circle_reference: V_d contra a derivada numerica de T_d(t).
"""

import math
import os
import sys

import numpy as np

SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), '..', '..', 'A', 'robotica', 'src')
for pkg in ('lite6_kinematics', 'lite6_ik', 'lite6_velocity'):
    sys.path.insert(0, os.path.join(SRC, pkg))

from lite6_kinematics.forward_kinematics import forward_kinematics as fk  # noqa: E402
from lite6_ik.inverse_kinematics import JOINT_LIMITS  # noqa: E402
from lite6_velocity import velocity_control as vc  # noqa: E402


def numeric_jacobian(q, h=1e-6):
    J = np.zeros((6, 6))
    for i in range(6):
        dq = np.zeros(6)
        dq[i] = h
        Tp, Tm = fk(q + dq), fk(q - dq)
        J[:3, i] = (Tp[:3, 3] - Tm[:3, 3]) / (2 * h)
        W = (Tp[:3, :3] - Tm[:3, :3]) / (2 * h) @ fk(q)[:3, :3].T     # dR/dq R^T = [w]x
        J[3:, i] = [W[2, 1], W[0, 2], W[1, 0]]
    return J


def main():
    rng = np.random.default_rng(3)
    worst = 0.0
    for q in rng.uniform(JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1], size=(500, 6)):
        worst = max(worst, np.abs(vc.jacobian(q) - numeric_jacobian(q)).max())
    print(f'J analitico vs diferencas finitas, 500 configuracoes: max |diferenca| = {worst:.2e}')

    c, r, w = np.array([0.25, 0.0, 0.2]), 0.05, math.pi / 2
    worst_v = worst_p = 0.0
    for t in np.linspace(0, 4, 41):
        T0, V0 = vc.circle_reference(t, c, r, w)
        Tp, _ = vc.circle_reference(t + 1e-6, c, r, w)
        Tm, _ = vc.circle_reference(t - 1e-6, c, r, w)
        worst_v = max(worst_v, np.abs((Tp[:3, 3] - Tm[:3, 3]) / 2e-6 - V0[:3]).max())
        worst_p = max(worst_p, abs(np.hypot(*(T0[:2, 3] - c[:2])) - r), abs(T0[2, 3] - c[2]))
    print(f'circle_reference: v_d vs derivada de p_d: {worst_v:.2e} m/s; ponto fora da circunferencia: {worst_p:.2e} m')
    T0, V0 = vc.circle_reference(0.0, c, r, w)
    print('T_d(0) =\n', np.round(T0, 4), '\nV_d(0) =', np.round(V0, 4))


if __name__ == '__main__':
    main()
