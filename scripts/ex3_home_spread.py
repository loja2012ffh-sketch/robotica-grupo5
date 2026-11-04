"""LW0 parte 1, par. 5.1, exercicio 3: comandar o braco para home a partir de tres
configuracoes iniciais diferentes, a velocidade 20, ler os angulos de cada vez e
quantificar a dispersao.

    python scripts/ex3_home_spread.py [--sim]
"""

import numpy as np
from _common import fmt, parse_args, write_csv

from lite6.session import call, close_session, go_home, safe_session

# Configuracoes iniciais (graus), todas dentro das gamas do Lite 6 e longe da mesa.
STARTS = [
    [30, 20, 40, 0, 30, 0],
    [-30, 10, 70, 20, 40, -20],
    [0, 40, 90, -30, 60, 45],
]


def main():
    _, cfg = parse_args(__doc__.splitlines()[0])
    arm = safe_session(cfg)
    speed = cfg['motion']['joint_speed_deg_s']
    rows, reached = [], []
    try:
        for k, start in enumerate(STARTS, 1):
            call(arm, 'set_servo_angle', angle=start, speed=speed, wait=True)
            q = go_home(arm, cfg, speed=speed)
            err = [a - b for a, b in zip(q, cfg['home_deg'])]
            print(f'partida {k} {start}: home atingido {fmt(q, 3)}  erro {fmt(err, 3)} deg')
            reached.append(q)
            rows.append({'partida': k, **{f'start{i + 1}': v for i, v in enumerate(start)},
                         **{f'q{i + 1}': v for i, v in enumerate(q)},
                         **{f'erro{i + 1}': v for i, v in enumerate(err)}})
        q = np.array(reached)
        spread = q.max(axis=0) - q.min(axis=0)
        dev = np.abs(q - np.array(cfg['home_deg'])).max(axis=0)
        print(f'\ndispersao (max - min) por junta: {fmt(spread, 4)} deg')
        print(f'desvio maximo face ao home:      {fmt(dev, 4)} deg')
        print('escrito:', write_csv(cfg, 'ex3_home_spread', rows))
    finally:
        close_session(arm)


if __name__ == '__main__':
    main()
