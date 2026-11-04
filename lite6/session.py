"""safe_session(): o inicio de todos os scripts do grupo (LW0 parte 1, ponto 6).

Liga ao controlador, limpa erros e avisos, aplica e confirma o modo reduzido com os
limites do par. 3 e a fronteira do TCP da bancada, define a carga do TCP, ativa o
movimento, define modo 0 e estado 0, e devolve o XArmAPI. Todos os parametros vem de
config/robot.yaml. Cada chamada ao SDK e o seu codigo ficam registados em logs/.

Qualquer codigo diferente de zero levanta RobotError: nenhum script continua depois de
um comando recusado.
"""

import datetime
import logging
import os
import time

from lite6.config import load_config, log_dir

STATE_READY = (1, 2)        # estado reportado: 1 em movimento, 2 parado e pronto
MODE_POSITION = 0
MODE_MANUAL = 2
SPEC_JOINT_RANGES_DEG = [(-360, 360), (-150, 150), (-3.5, 300), (-360, 360), (-124, 124), (-360, 360)]


class RobotError(RuntimeError):
    """Um comando do SDK devolveu um codigo diferente de zero."""


def _logger(cfg):
    log = logging.getLogger('lite6')
    if not log.handlers:
        log.setLevel(logging.INFO)
        name = datetime.datetime.now().strftime('session_%Y%m%d.log')
        handler = logging.FileHandler(os.path.join(log_dir(cfg), name), encoding='utf-8')
        handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
        log.addHandler(handler)
    return log


def call(arm, name, *args, **kwargs):
    """Chama arm.<name>(...), regista-a e levanta RobotError se o codigo nao for 0.
    Devolve o resto do resultado (o valor lido) ou None."""
    result = getattr(arm, name)(*args, **kwargs)
    code, value = (result[0], result[1] if len(result) == 2 else result[1:]) \
        if isinstance(result, (tuple, list)) else (result, None)
    logging.getLogger('lite6').info('%s args=%s kwargs=%s -> code=%s', name, args, kwargs, code)
    if code != 0:
        raise RobotError(f'{name}{args or ""} devolveu code={code} '
                         f'(error_code={getattr(arm, "error_code", "?")}, '
                         f'warn_code={getattr(arm, "warn_code", "?")})')
    return value


def _xarm_api(ip, **kwargs):
    from xarm.wrapper import XArmAPI
    return XArmAPI(ip, **kwargs)


def safe_session(cfg=None, ip=None, apply_reduced_mode=True, set_payload=True, arm_factory=None):
    """Liga ao Lite 6 de forma segura e devolve o objeto XArmAPI (mm e graus).

    Args:
        cfg: configuracao (load_config()); por omissao, config/robot.yaml.
        ip: sobrepoe-se a cfg['robot']['ip'] (por ex. '127.0.0.1' para o simulador).
        apply_reduced_mode: aplicar e confirmar o modo reduzido (deve ser sempre True
            no robo; so os testes o desligam).
        set_payload: definir a carga do TCP de cfg['tcp_load'].
        arm_factory: construtor do braco (os testes unitarios passam um falso).
    """
    cfg = cfg or load_config()
    log = _logger(cfg)
    ip = ip or cfg['robot']['ip']
    simulator = bool(cfg['robot'].get('simulator', False)) or ip in ('127.0.0.1', 'localhost')
    factory = arm_factory or _xarm_api

    t0 = time.monotonic()
    log.info('safe_session: a ligar a %s (simulador=%s)', ip, simulator)
    try:
        arm = factory(ip, is_radian=False, check_joint_limit=not simulator)
    except Exception as e:
        hint = ('o simulador de firmware esta a correr? (docker ps: uf_software, e o firmware '
                'arrancado la dentro)') if simulator else 'verificar a rede (ping) e o Studio'
        raise RobotError(f'sem ligacao a {ip} ({e}): {hint}') from None
    if not getattr(arm, 'connected', True):
        raise RobotError(f'sem ligacao a {ip}: verificar a rede (ping) e o Studio')

    try:
        # 1. limpar erros e avisos registados
        call(arm, 'clean_warn')
        call(arm, 'clean_error')

        # 2. limites de seguranca, antes de energizar os servos
        if apply_reduced_mode:
            rm = cfg['reduced_mode']
            call(arm, 'set_reduced_max_joint_speed', rm['max_joint_speed_deg_s'])
            call(arm, 'set_reduced_max_tcp_speed', rm['max_tcp_speed_mm_s'])
            call(arm, 'set_reduced_tcp_boundary', list(rm['tcp_boundary_mm']))
            call(arm, 'set_fence_mode', True)
            call(arm, 'set_reduced_mode', True)
            check_reduced_mode(arm, cfg)

        # a sensibilidade de colisao so e lida, nunca alterada
        sensitivity = getattr(arm, 'collision_sensitivity', None)
        if sensitivity is not None and sensitivity < cfg['min_collision_sensitivity']:
            raise RobotError(f'sensibilidade de colisao = {sensitivity}: abaixo do minimo do '
                             f'laboratorio ({cfg["min_collision_sensitivity"]}); corrigir no Studio')

        if set_payload:
            load = cfg['tcp_load']
            call(arm, 'set_tcp_load', load['weight_kg'], list(load['center_of_gravity_mm']))

        # 3. ativar o movimento, modo de posicao, estado pronto
        call(arm, 'motion_enable', enable=True)
        call(arm, 'set_mode', MODE_POSITION)
        call(arm, 'set_state', 0)
        time.sleep(0.5)
        if getattr(arm, 'error_code', 0) != 0:
            raise RobotError(f'erro registado depois de ativar: error_code={arm.error_code}')
    except Exception:
        _shutdown(arm)
        raise

    log.info('safe_session: pronto em %.2f s', time.monotonic() - t0)
    arm.session_time_s = time.monotonic() - t0
    return arm


def check_reduced_mode(arm, cfg):
    """Le o estado do modo reduzido do controlador e confirma que e o configurado."""
    states = call(arm, 'get_reduced_states')
    rm = cfg['reduced_mode']
    on, boundary, tcp_speed, joint_speed = states[0], states[1], states[2], states[3]
    problems = []
    if not on:
        problems.append('modo reduzido desligado')
    if abs(float(tcp_speed) - rm['max_tcp_speed_mm_s']) > 0.5:
        problems.append(f'velocidade TCP {tcp_speed} != {rm["max_tcp_speed_mm_s"]}')
    if abs(float(joint_speed) - rm['max_joint_speed_deg_s']) > 0.5:
        problems.append(f'velocidade de junta {joint_speed} != {rm["max_joint_speed_deg_s"]}')
    if any(abs(float(a) - b) > 0.5 for a, b in zip(boundary, rm['tcp_boundary_mm'])):
        problems.append(f'fronteira {list(boundary)} != {rm["tcp_boundary_mm"]}')
    if problems:
        raise RobotError('modo reduzido nao confirmado: ' + '; '.join(problems))
    return states


def go_home(arm, cfg=None, speed=None):
    """Move o braco para a configuracao home (espaco das juntas) e devolve os angulos
    efetivamente atingidos, em graus."""
    cfg = cfg or load_config()
    speed = speed or cfg['motion']['joint_speed_deg_s']
    call(arm, 'set_servo_angle', angle=list(cfg['home_deg']), speed=speed, wait=True)
    return list(call(arm, 'get_servo_angle'))[:6]


def _shutdown(arm):
    try:
        arm.disconnect()
    except Exception:
        pass


def close_session(arm):
    """Termina sempre com disconnect(), mesmo depois de um erro."""
    logging.getLogger('lite6').info('close_session')
    _shutdown(arm)
