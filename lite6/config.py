"""Leitura de config/robot.yaml."""

import os

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_PATH = os.path.join(ROOT, 'config', 'robot.yaml')

REQUIRED = ['robot', 'home_deg', 'reduced_mode', 'tcp_load', 'min_collision_sensitivity',
            'motion', 'logging']


def load_config(path=None):
    """Dicionario com a configuracao. O caminho vem do argumento, da variavel de
    ambiente LITE6_CONFIG, ou config/robot.yaml do repositorio, por esta ordem."""
    path = path or os.environ.get('LITE6_CONFIG') or DEFAULT_PATH
    with open(path, encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    missing = [k for k in REQUIRED if k not in cfg]
    if missing:
        raise KeyError(f'{path}: faltam as chaves {missing}')
    if len(cfg['home_deg']) != 6:
        raise ValueError('home_deg tem de ter 6 angulos')
    if len(cfg['reduced_mode']['tcp_boundary_mm']) != 6:
        raise ValueError('tcp_boundary_mm: [x_max, x_min, y_max, y_min, z_max, z_min]')
    return cfg


def log_dir(cfg):
    path = os.path.join(ROOT, cfg['logging']['dir'])
    os.makedirs(path, exist_ok=True)
    return path
