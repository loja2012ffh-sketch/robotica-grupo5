"""LW0 parte 1, par. 5.1, exercicio 5: abrir e fechar a garra Lite 6 a partir de Python.

    python scripts/ex5_gripper.py [--sim]

Manter os dedos longe da garra (entalamento).
"""

import time

from _common import parse_args

from lite6.session import call, close_session, safe_session


def main():
    _, cfg = parse_args(__doc__.splitlines()[0])
    arm = safe_session(cfg)
    try:
        for name in ('open_lite6_gripper', 'close_lite6_gripper', 'open_lite6_gripper'):
            call(arm, name)
            print(f'{name}: code 0')
            time.sleep(2.0)
        call(arm, 'stop_lite6_gripper')
        print('stop_lite6_gripper: code 0 (garra desligada)')
    finally:
        close_session(arm)


if __name__ == '__main__':
    main()
