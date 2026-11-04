"""LW0 parte 2, teste 8: o SDK contra o simulador de firmware.

Liga ao simulador (IP de config/robot.yaml, com --sim -> 127.0.0.1), imprime angulos e
pose, chama get_forward_kinematics() para os angulos da Pose A e compara a posicao com a
do tf2 (teste 5), passada em --tf-xyz em mm.

    python scripts/test8_fk_compare.py --sim --pose-a 0 0 0 0 0 0 --tf-xyz 87 0 154.2
"""

import math

from _common import fmt, parse_args

from lite6.session import call, close_session, safe_session


def extra(p):
    p.add_argument('--pose-a', type=float, nargs=6, default=[0, 0, 0, 0, 0, 0],
                   help='angulos de junta da Pose A, em graus')
    p.add_argument('--tf-xyz', type=float, nargs=3, default=None,
                   help='translacao link_base -> link_eef do tf2 (teste 5), em mm')


def main():
    args, cfg = parse_args(__doc__.splitlines()[0], extra)
    arm = safe_session(cfg)
    try:
        print('angulos:', fmt(list(call(arm, 'get_servo_angle'))[:6]), 'deg')
        print('pose:   ', fmt(list(call(arm, 'get_position'))[:6]), '(mm, deg)')
        fk = list(call(arm, 'get_forward_kinematics', args.pose_a,
                       input_is_radian=False, return_is_radian=False))
        print(f'\nget_forward_kinematics({args.pose_a}) = {fmt(fk, 3)}  (mm, deg)')
        print(f'tcp_offset do controlador: {arm.tcp_offset}  (a FK e do TCP; com offset nao nulo '
              'nao e link_eef)')
        if args.tf_xyz:
            d = [a - b for a, b in zip(fk[:3], args.tf_xyz)]
            print(f'tf2 (teste 5):  {fmt(args.tf_xyz, 3)} mm')
            print(f'diferenca:      {fmt(d, 3)} mm   |d| = {math.sqrt(sum(v * v for v in d)):.3f} mm')
    finally:
        close_session(arm)


if __name__ == '__main__':
    main()
