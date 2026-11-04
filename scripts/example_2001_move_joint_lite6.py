"""Exemplo xarm6/2001-move_joint do SDK, adaptado ao Lite 6 (LW0 parte 1, par. 6.2).

Alteracoes face ao original:
  * J3 = -60 graus esta fora da gama do Lite 6 (-3.5 a +300): passou a +60;
  * velocidade 50 -> config motion.joint_speed_deg_s (20), e o modo reduzido limita a 54 deg/s;
  * o IP vem de config/robot.yaml em vez de robot.conf/input(), e a ligacao passa por
    safe_session() (limpeza de erros, modo reduzido, codigos verificados);
  * cada codigo de retorno e verificado (o original ignora-os todos).

    python scripts/example_2001_move_joint_lite6.py [--sim]
"""

from _common import fmt, parse_args

from lite6.session import call, close_session, safe_session

# A sequencia do original, com J3 com o sinal trocado.
SEQUENCE = [
    [90, 0, 0, 0, 0, 0],
    [90, 0, 60, 0, 0, 0],
    [90, -30, 60, 0, 0, 0],
    [0, -30, 60, 0, 0, 0],
    [0, 0, 60, 0, 0, 0],
    [0, 0, 0, 0, 0, 0],
]


def main():
    _, cfg = parse_args(__doc__.splitlines()[0])
    arm = safe_session(cfg)
    speed = cfg['motion']['joint_speed_deg_s']
    try:
        call(arm, 'move_gohome', wait=True)
        for q in SEQUENCE:
            call(arm, 'set_servo_angle', angle=q, speed=speed, wait=True)
            print(f'comandado {q} -> lido {fmt(list(call(arm, "get_servo_angle"))[:6])}')
        call(arm, 'move_gohome', wait=True)
    finally:
        close_session(arm)


if __name__ == '__main__':
    main()
