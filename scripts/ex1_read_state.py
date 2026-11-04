"""LW0 parte 1, par. 5.1, exercicio 1: ler angulos e pose, mover o braco a mao em modo
manual, ler de novo e relacionar as duas leituras.

    python scripts/ex1_read_state.py            (robo)
    python scripts/ex1_read_state.py --sim      (simulador de firmware)
"""

from _common import fmt, parse_args, write_csv

from lite6.session import MODE_MANUAL, MODE_POSITION, call, close_session, safe_session


def read(arm):
    return list(call(arm, 'get_servo_angle'))[:6], list(call(arm, 'get_position'))[:6]


def main():
    _, cfg = parse_args(__doc__.splitlines()[0])
    arm = safe_session(cfg)
    rows = []
    try:
        q0, p0 = read(arm)
        print(f'antes:  q = {fmt(q0)} deg\n        pose = {fmt(p0)} (mm, deg)')
        rows.append({'leitura': 'antes', **{f'q{i + 1}': v for i, v in enumerate(q0)},
                     **dict(zip(['x', 'y', 'z', 'roll', 'pitch', 'yaw'], p0))})

        input('\nModo manual a seguir (carga do TCP ja definida). Enter para entrar em modo manual...')
        call(arm, 'set_mode', MODE_MANUAL)
        call(arm, 'set_state', 0)
        input('Guiem o braco a mao para outra posicao e carreguem Enter...')
        call(arm, 'set_mode', MODE_POSITION)
        call(arm, 'set_state', 0)

        q1, p1 = read(arm)
        print(f'depois: q = {fmt(q1)} deg\n        pose = {fmt(p1)} (mm, deg)')
        rows.append({'leitura': 'depois', **{f'q{i + 1}': v for i, v in enumerate(q1)},
                     **dict(zip(['x', 'y', 'z', 'roll', 'pitch', 'yaw'], p1))})
        print(f'\nvariacao: dq = {fmt([b - a for a, b in zip(q0, q1)])} deg')
        print(f'          dp = {fmt([b - a for a, b in zip(p0, p1)])} (mm, deg)')
        print('Os angulos mudam e a pose muda com eles: a pose e calculada pelo controlador a '
              'partir dos angulos (cinematica direta).')
        print('escrito:', write_csv(cfg, 'ex1_read_state', rows))
    finally:
        close_session(arm)


if __name__ == '__main__':
    main()
