"""LW0 parte 1, ponto 5: ler os seis angulos das juntas durante 30 s a cadencia maxima,
enquanto um colega guia o braco a mao em modo manual (carga do TCP definida primeiro).
Traca theta_1..6(t) e reporta a cadencia obtida.

    python scripts/log_joints.py [--sim] [--duration 30]

Escreve logs/log_joints_<data>.csv e logs/log_joints_<data>.png.
"""

import os
import time

import numpy as np
from _common import parse_args, write_csv

from lite6.session import MODE_MANUAL, MODE_POSITION, call, close_session, safe_session


def main():
    args, cfg = parse_args(__doc__.splitlines()[0],
                           lambda p: p.add_argument('--duration', type=float, default=30.0))
    arm = safe_session(cfg)          # tambem define a carga do TCP, de config/robot.yaml
    t, q = [], []
    try:
        input('Carga do TCP definida. Enter para entrar em modo manual e comecar a registar...')
        call(arm, 'set_mode', MODE_MANUAL)
        call(arm, 'set_state', 0)
        print(f'a registar durante {args.duration:.0f} s: guiem o braco a mao')
        t0 = time.perf_counter()
        while (now := time.perf_counter() - t0) < args.duration:
            angles = call(arm, 'get_servo_angle')
            t.append(now)
            q.append(list(angles)[:6])
        call(arm, 'set_mode', MODE_POSITION)
        call(arm, 'set_state', 0)
    finally:
        close_session(arm)

    t, q = np.array(t), np.array(q)
    dt = np.diff(t)
    rate = (len(t) - 1) / (t[-1] - t[0])
    print(f'{len(t)} amostras em {t[-1] - t[0]:.2f} s: cadencia media {rate:.1f} Hz, '
          f'intervalo mediano {1e3 * np.median(dt):.2f} ms, maximo {1e3 * dt.max():.2f} ms')

    rows = [{'t_s': ti, **{f'q{j + 1}_deg': v for j, v in enumerate(qi)}} for ti, qi in zip(t, q)]
    csv_path = write_csv(cfg, 'log_joints', rows)
    print('escrito:', csv_path)
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 4))
        for j in range(6):
            ax.plot(t, q[:, j], label=f'$\\theta_{j + 1}$')
        ax.set_xlabel('t [s]')
        ax.set_ylabel('angulo [graus]')
        ax.set_title(f'Lite 6 guiado a mao - {rate:.1f} Hz')
        ax.grid(True, alpha=0.3)
        ax.legend(ncol=6, fontsize=8, loc='upper center')
        fig.tight_layout()
        png = os.path.splitext(csv_path)[0] + '.png'
        fig.savefig(png, dpi=150)
        print('escrito:', png)
    except ImportError:
        print('matplotlib nao instalado: grafico nao gerado')


if __name__ == '__main__':
    main()
