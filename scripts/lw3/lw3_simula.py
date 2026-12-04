"""Simulacao cinematica das leis do LW3, sem ROS (para escolher KP e DT antes do Gazebo).

    python lw3_simula.py [<pasta src>]

Modelo: em cada periodo dt o no le q medido, calcula qdot e envia q + dt*qdot, que o robo atinge
no fim do periodo. Com 'atraso' = 1, a medida que o no usa e a do periodo anterior (latencia de
/joint_states), o que torna a malha fechada instavel para Kp*dt grande. Reporta, em 3 voltas de
C1, os maximos de |e_r|, |e_z|, e_theta, e_s e |qdot|.
"""

import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', '..', 'A', 'robotica', 'src')
for pkg in ('lite6_kinematics', 'lite6_ik', 'lite6_velocity'):
    sys.path.insert(0, os.path.join(SRC, pkg))

from lite6_kinematics.forward_kinematics import forward_kinematics as fk  # noqa: E402
from lite6_ik.inverse_kinematics import inverse_kinematics, select_solution  # noqa: E402
from lite6_velocity import velocity_control as vc  # noqa: E402

R_D = np.diag([1.0, -1.0, -1.0])


def run(c, r, law, kp, dt, laps=3, delay=0, qdot_max=np.inf):
    c = np.asarray(c, float)
    w = math.pi / 2
    T0, _ = vc.circle_reference(0.0, c, r, w)
    q = select_solution(inverse_kinematics(T0), np.radians([0, 30, 60, 0, 60, 0]))
    hist = [q.copy()] * (delay + 1)
    n = int(round(laps * 2 * math.pi / w / dt))
    out = {'er': 0, 'ez': 0, 'eth': 0, 'es': 0, 'qd': 0, 'lap_end': []}
    for k in range(n):
        t = k * dt
        T_d, V_d = vc.circle_reference(t, c, r, w)
        q_meas = hist[0]
        dq = vc.open_loop_step(q_meas, V_d) if law == 'open' else vc.closed_loop_step(q_meas, T_d, V_d, kp)
        if not np.all(np.isfinite(dq)) or np.abs(dq).max() > 50:
            return None                                   # divergiu
        out['qd'] = max(out['qd'], float(np.abs(dq).max()))
        q = q + dt * dq                                   # alvo atingido no fim do periodo
        hist = hist[1:] + [q.copy()]
        T = fk(q)
        p = T[:3, 3]
        T_ref, _ = vc.circle_reference(t + dt, c, r, w)
        er = math.hypot(p[0] - c[0], p[1] - c[1]) - r
        ez = p[2] - c[2]
        eth = np.linalg.norm(vc.rotation_vector(R_D.T @ T[:3, :3]))
        es = np.linalg.norm(p - T_ref[:3, 3])
        out['er'], out['ez'] = max(out['er'], abs(er)), max(out['ez'], abs(ez))
        out['eth'], out['es'] = max(out['eth'], eth), max(out['es'], es)
        if (k + 1) % int(round(2 * math.pi / w / dt)) == 0:
            out['lap_end'].append((er, ez))
    return out


def main():
    C1 = ((0.25, 0.0, 0.20), 0.05)
    print('C1, 3 voltas | lei  Kp  dt  atraso -> max|er| mm, max|ez| mm, max eth deg, max es mm, max|qdot| rad/s')
    for law, kp in [('open', 0)] + [('closed', k) for k in (1, 2, 5, 10, 20)]:
        for dt in (0.02, 0.05, 0.1):
            for delay in (0, 1):
                o = run(*C1, law, kp, dt, delay=delay)
                tag = f'{law:6s} Kp={kp:<3} dt={dt:<5} atraso={delay}'
                if o is None:
                    print(tag, '-> INSTAVEL')
                else:
                    print(tag, f"-> {o['er']*1e3:7.3f} {o['ez']*1e3:7.3f} {math.degrees(o['eth']):7.4f} "
                               f"{o['es']*1e3:7.3f} {o['qd']:6.3f}")
            if law == 'open':
                pass
        if law == 'open':
            o = run(*C1, 'open', 0, 0.05, laps=5)
            print('   aberta, dt=0.05, fim de cada volta (er, ez) mm:',
                  [(round(a * 1e3, 2), round(b * 1e3, 2)) for a, b in o['lap_end']])


if __name__ == '__main__':
    main()
