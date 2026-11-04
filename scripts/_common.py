"""Utilitarios comuns aos scripts: caminho do pacote, argumentos e CSV."""

import argparse
import csv
import datetime
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lite6.config import load_config, log_dir  # noqa: E402


def parse_args(description, extra=None):
    """Argumentos comuns: --sim (simulador de firmware em 127.0.0.1) e --config."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument('--sim', action='store_true', help='usar o simulador de firmware (127.0.0.1)')
    p.add_argument('--config', default=None, help='outro ficheiro de configuracao')
    if extra:
        extra(p)
    args = p.parse_args()
    cfg = load_config(args.config)
    if args.sim:
        cfg['robot']['ip'] = '127.0.0.1'
        cfg['robot']['simulator'] = True
    return args, cfg


def write_csv(cfg, name, rows):
    """Escreve rows (lista de dicts) em logs/<name>_<data>.csv e devolve o caminho."""
    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    path = os.path.join(log_dir(cfg), f'{name}_{stamp}.csv')
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return path


def fmt(values, nd=2):
    return '[' + ', '.join(f'{v:.{nd}f}' for v in values) + ']'
