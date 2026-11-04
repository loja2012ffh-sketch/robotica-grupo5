"""LW0 parte 2, D.3(b): executa os testes dos requisitos de safe_session e home contra o
simulador de firmware (--sim) ou contra o braco (com autorizacao do docente).

    python scripts/run_requirement_tests.py --sim
    python scripts/run_requirement_tests.py          (robo; pede confirmacao)

Os testes T08-T10 nao precisam de robo e correm com o pytest (tests/). Escreve
logs/requirement_tests_<alvo>_<data>.csv: id, requisito, resultado, valor medido, limiar.
"""

import time

import numpy as np
from _common import parse_args, write_csv

from lite6.session import RobotError, call, close_session, go_home, safe_session

STARTS = [[30, 20, 40, 0, 30, 0], [-30, 10, 70, 20, 40, -20], [0, 40, 90, -30, 60, 45]]


def main():
    args, cfg = parse_args(__doc__.splitlines()[0])
    target = 'sim' if args.sim else 'robot'
    if target == 'robot':
        input('Contra o BRACO REAL: modo reduzido, membro na paragem de emergencia, '
              'autorizacao do docente. Enter para continuar, Ctrl+C para sair. ')
    rows = []

    def record(tid, req, ok, measured, limit):
        rows.append({'teste': tid, 'requisito': req, 'resultado': 'PASSA' if ok else 'FALHA',
                     'medido': measured, 'limiar_alvo': limit})
        print(f'{tid} {req:<5} {"PASSA" if ok else "FALHA"}  medido: {measured}  ({limit})')

    t0 = time.monotonic()
    arm = safe_session(cfg)
    t_session = time.monotonic() - t0
    try:
        # T01 / R-F1: sessao pronta
        ok = arm.error_code == 0 and arm.warn_code == 0 and arm.mode == 0 and arm.state in (1, 2)
        record('T01', 'R-F1', ok, f'error={arm.error_code} warn={arm.warn_code} mode={arm.mode} '
               f'state={arm.state}', 'error=0, warn=0, mode=0, state 1/2')

        # T02 / R-F2 e R-S1: modo reduzido confirmado no controlador
        st = call(arm, 'get_reduced_states')
        rm = cfg['reduced_mode']
        ok = bool(st[0]) and abs(st[2] - rm['max_tcp_speed_mm_s']) < 0.5 \
            and abs(st[3] - rm['max_joint_speed_deg_s']) < 0.5
        record('T02', 'R-F2', ok, f'on={st[0]} tcp={st[2]} mm/s joint={st[3]:.1f} deg/s '
               f'fronteira={list(st[1])}', f'on, {rm["max_tcp_speed_mm_s"]} mm/s, '
               f'{rm["max_joint_speed_deg_s"]} deg/s')

        # T03 / R-F3 e T05 / R-P1: home a partir de 3 partidas
        errs = []
        for s in STARTS:
            call(arm, 'set_servo_angle', angle=s, speed=cfg['motion']['joint_speed_deg_s'], wait=True)
            q = go_home(arm, cfg)
            errs.append(np.abs(np.array(q) - np.array(cfg['home_deg'])).max())
        record('T03', 'R-F3', max(errs) < 0.5, f'{len(errs)}/3 partidas, erro max {max(errs):.4f} deg',
               'home atingido (< 0.5 deg) de 3/3 partidas')
        record('T05', 'R-P1', max(errs) < 0.1, f'{max(errs):.4f} deg',
               'limiar < 0.1 deg, alvo < 0.05 deg')

        # T04 / R-F4: comando recusado levanta RobotError e o braco nao se move
        before = np.array(list(call(arm, 'get_servo_angle'))[:6])
        bad = list(cfg['home_deg'])
        bad[2] = -10.0                                   # J3 fora da gama (-3.5 a 300)
        try:
            call(arm, 'set_servo_angle', angle=bad, speed=10, wait=True)
            raised, msg = False, 'aceite'
        except RobotError as e:
            raised, msg = True, str(e)
        after = np.array(list(call(arm, 'get_servo_angle'))[:6])
        moved = np.abs(after - before).max()
        if arm.error_code != 0:                          # repor a sessao se ficou um erro
            call(arm, 'clean_error')
            call(arm, 'motion_enable', enable=True)
            call(arm, 'set_mode', 0)
            call(arm, 'set_state', 0)
        record('T04', 'R-F4', raised and moved < 0.05, f'RobotError={raised} ({msg[:60]}), '
               f'movimento {moved:.3f} deg', 'RobotError e movimento < 0.05 deg')

        # T06 / R-P2: tempo de arranque da sessao
        record('T06', 'R-P2', t_session < 5.0, f'{t_session:.2f} s', 'limiar < 5 s, alvo < 2 s')

        # T07 / R-I1: unidades mm e graus
        q = list(call(arm, 'get_servo_angle'))[:6]
        p = list(call(arm, 'get_position'))[:6]
        ok = (not arm.default_is_radian) and abs(q[1] - cfg['home_deg'][1]) < 0.5 and 50 < p[2] < 700
        record('T07', 'R-I1', ok, f'is_radian={arm.default_is_radian} q2={q[1]:.2f} z={p[2]:.1f}',
               'graus (q2 ~ home) e mm (50 < z < 700)')

        # T10 / R-S2: sensibilidade de colisao acima do minimo
        cs = arm.collision_sensitivity
        record('T10', 'R-S2', cs >= cfg['min_collision_sensitivity'], f'{cs}',
               f'>= {cfg["min_collision_sensitivity"]} e nunca escrita pelo codigo (pytest)')
    finally:
        close_session(arm)
    print('escrito:', write_csv(cfg, f'requirement_tests_{target}', rows))


if __name__ == '__main__':
    main()
