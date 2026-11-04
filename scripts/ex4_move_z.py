"""LW0 parte 1, par. 5.1, exercicio 4: mover a ferramenta 50 mm em +z com set_position()
e voltar; comparar com um comando no espaco das juntas.

    python scripts/ex4_move_z.py [--sim]
"""

from _common import fmt, parse_args, write_csv

from lite6.session import call, close_session, go_home, safe_session


def snapshot(arm, label):
    q = list(call(arm, 'get_servo_angle'))[:6]
    p = list(call(arm, 'get_position'))[:6]
    print(f'{label:<10} pose {fmt(p)}   q {fmt(q)}')
    return {'passo': label, **dict(zip(['x', 'y', 'z', 'roll', 'pitch', 'yaw'], p)),
            **{f'q{i + 1}': v for i, v in enumerate(q)}}


def main():
    _, cfg = parse_args(__doc__.splitlines()[0])
    arm = safe_session(cfg)
    v = cfg['motion']['tcp_speed_mm_s']
    rows = []
    try:
        go_home(arm, cfg)
        rows.append(snapshot(arm, 'home'))
        call(arm, 'set_position', z=50, relative=True, speed=v, wait=True)
        rows.append(snapshot(arm, '+50 mm z'))
        call(arm, 'set_position', z=-50, relative=True, speed=v, wait=True)
        rows.append(snapshot(arm, 'regresso'))
        dz = rows[1]['z'] - rows[0]['z']
        dq = [rows[1][f'q{i}'] - rows[0][f'q{i}'] for i in range(1, 7)]
        print(f'\nz subiu {dz:.2f} mm com x, y e orientacao constantes; para isso o controlador '
              f'moveu varias juntas ao mesmo tempo: dq = {fmt(dq)} deg')
        print('Um comando cartesiano fixa o caminho da ferramenta (linha reta); um comando de '
              'juntas fixa o caminho das juntas e a ferramenta descreve uma curva.')
        print('escrito:', write_csv(cfg, 'ex4_move_z', rows))
    finally:
        close_session(arm)


if __name__ == '__main__':
    main()
