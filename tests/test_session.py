"""Testes unitarios de safe_session() e go_home(), sem robo (B.5.1 e T08-T10)."""

import os
import re
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from fake_arm import FakeArm  # noqa: E402

from lite6.config import load_config  # noqa: E402
from lite6.session import RobotError, call, go_home, safe_session  # noqa: E402


@pytest.fixture
def cfg():
    return load_config()


def session(cfg, ip=None, **fake):
    """safe_session() contra um FakeArm; devolve (o que safe_session devolveu, o FakeArm)."""
    holder = {}

    def factory(ip, **kwargs):
        holder['arm'] = FakeArm(ip, **fake, **kwargs)
        return holder['arm']
    return safe_session(cfg, ip=ip, arm_factory=factory), holder['arm']


def test_config_has_the_lab_limits(cfg):
    rm = cfg['reduced_mode']
    assert rm['max_joint_speed_deg_s'] <= 54 and rm['max_tcp_speed_mm_s'] <= 150
    x_max, x_min, y_max, y_min, z_max, z_min = rm['tcp_boundary_mm']
    assert x_max > x_min and y_max > y_min and z_max > z_min


def test_T01_sequence_is_clear_limits_enable_mode_state(cfg):
    arm, fake = session(cfg)
    n = fake.names()
    order = ['clean_warn', 'clean_error', 'set_reduced_mode', 'get_reduced_states',
             'set_tcp_load', 'motion_enable', 'set_mode', 'set_state']
    assert [n.index(x) for x in order] == sorted(n.index(x) for x in order)
    assert fake.kwargs['is_radian'] is False
    assert arm is fake


def test_T02_reduced_mode_values_come_from_config(cfg):
    _, fake = session(cfg)
    rm = cfg['reduced_mode']
    assert fake._rm == {'on': True, 'tcp': rm['max_tcp_speed_mm_s'],
                        'joint': rm['max_joint_speed_deg_s'], 'boundary': rm['tcp_boundary_mm']}


def test_T04_non_zero_code_raises(cfg):
    with pytest.raises(RobotError):
        session(cfg, fail={'motion_enable': 9})


def test_T04_refused_motion_raises_and_does_not_move(cfg):
    arm, fake = session(cfg)
    fake.fail['set_servo_angle'] = 11
    with pytest.raises(RobotError):
        call(arm, 'set_servo_angle', angle=[0, 0, -10, 0, 0, 0], speed=10, wait=True)
    assert fake.angles == [0.0] * 6


def test_T03_go_home_returns_reached_angles(cfg):
    arm, _ = session(cfg)
    assert go_home(arm, cfg) == cfg['home_deg']


def test_T08_no_ip_or_limits_in_python_source():
    for folder in ('lite6', 'scripts'):
        for name in os.listdir(os.path.join(ROOT, folder)):
            if name.endswith('.py'):
                src = open(os.path.join(ROOT, folder, name), encoding='utf-8').read()
                assert '192.168' not in src, f'{folder}/{name} tem um IP no codigo'


def test_T09_session_refuses_if_reduced_mode_is_not_confirmed(cfg):
    holder = {}

    def factory(ip, **kwargs):
        holder['arm'] = FakeArm(ip, reduced_ok=False, **kwargs)
        return holder['arm']
    with pytest.raises(RobotError, match='modo reduzido'):
        safe_session(cfg, arm_factory=factory)
    names = holder['arm'].names()
    assert 'motion_enable' not in names and names[-1] == 'disconnect'


def test_T10_session_refuses_collision_sensitivity_below_minimum(cfg):
    with pytest.raises(RobotError, match='sensibilidade'):
        session(cfg, collision_sensitivity=0)


def test_T10_code_never_writes_collision_sensitivity():
    pattern = re.compile(r'set_collision_sensitivity')
    for folder in ('lite6', 'scripts'):
        for name in os.listdir(os.path.join(ROOT, folder)):
            if name.endswith('.py'):
                src = open(os.path.join(ROOT, folder, name), encoding='utf-8').read()
                assert not pattern.search(src), f'{folder}/{name} altera a sensibilidade de colisao'


def test_simulator_ip_disables_client_joint_check(cfg):
    _, fake = session(cfg, ip='127.0.0.1')
    assert fake.kwargs['check_joint_limit'] is False
