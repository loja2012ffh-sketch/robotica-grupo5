"""Le (SO LEITURA) os parametros DH que o controlador do Lite 6 usa, e compara-os com
os nominais e com as poses do lw1_fk_real.csv.

Nao move o robo nem escreve nada nele: so chama get_version(), get_dh_params() e
le o TCP offset. Nunca chama set_dh_params().

No portatil do lab (Windows, PowerShell), ligado a rede do robo:

    python read_controller_dh.py 192.168.1.189

Guarda as leituras em controller_dh.json, ao lado deste ficheiro. Depois, em
qualquer sitio (nao precisa do robo), a analise repete-se com:

    python read_controller_dh.py --file controller_dh.json

Precisa de numpy e do xArm-Python-SDK: usa o instalado (import xarm) ou, se nao
houver, a pasta xArm-Python-SDK-master que esta na pasta ROBOTICA.
"""

import csv
import itertools
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
JSON_OUT = os.path.join(HERE, 'controller_dh.json')
REAL_CSV = os.path.join(HERE, '..', 'lw1_fk_real.csv')
SDK_DIR = os.path.normpath(os.path.join(HERE, '..', '..', '..', '..',
                                        'xArm-Python-SDK-master', 'xArm-Python-SDK-master'))

D2R = np.pi / 180
# Nominais (folha do fabricante), DH modificado: a [m], alpha [rad], d [m], theta_offset [rad]
NOMINAL = np.column_stack((
    [0.0, 0.0, 0.200, 0.087, 0.0, 0.0],
    np.array([0.0, -90.0, 180.0, 90.0, 90.0, -90.0]) * D2R,
    [0.2433, 0.0, 0.0, 0.2276, 0.0, 0.0615],
    np.array([0.0, -90.0, -90.0, 0.0, 0.0, 0.0]) * D2R,
))
NAMES = ['a_{i-1}', 'alpha_{i-1}', 'd_i', 'theta_off_i']
IS_LENGTH = [True, False, True, False]


# --- leitura no robo ------------------------------------------------------------------
def read_robot(ip):
    try:
        from xarm.wrapper import XArmAPI
    except ImportError:
        sys.path.insert(0, SDK_DIR)
        from xarm.wrapper import XArmAPI
    arm = XArmAPI(ip, is_radian=True)
    try:
        version = arm.get_version()
        code, dh = arm.get_dh_params()
        data = {'ip': ip, 'version': version, 'dh_code': code, 'dh_raw': [float(v) for v in dh],
                'tcp_offset': [float(v) for v in arm.tcp_offset]}
    finally:
        arm.disconnect()
    if code != 0:
        raise SystemExit(f'get_dh_params() devolveu o codigo {code}: {data}')
    with open(JSON_OUT, 'w') as f:
        json.dump(data, f, indent=2)
    print(f'lido e guardado em {JSON_OUT}')
    return data


# --- interpretacao ------------------------------------------------------------------------
def wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def interpret(raw):
    """A ordem e as unidades dos 4 valores por junta nao estao documentadas: escolhe a
    permutacao (e mm vs m) que mais se aproxima dos nominais."""
    best = None
    for perm in itertools.permutations(range(4)):
        T = raw[:, perm].copy()
        for k in range(4):
            if IS_LENGTH[k] and np.max(np.abs(T[:, k])) > 2.0:   # esta em mm
                T[:, k] /= 1000.0
        cost = 0.0
        for k in range(4):
            diff = T[:, k] - NOMINAL[:, k]
            cost += np.sum(np.abs(diff) / 0.005) if IS_LENGTH[k] else np.sum(np.abs(wrap(diff)) / 0.05)
        if best is None or cost < best[0]:
            best = (cost, perm, T)
    return best


def mdh(a, alpha, d, theta):
    ca, sa, ct, st = np.cos(alpha), np.sin(alpha), np.cos(theta), np.sin(theta)
    return np.array([[ct, -st, 0, a], [st * ca, ct * ca, -sa, -sa * d],
                     [st * sa, ct * sa, ca, ca * d], [0, 0, 0, 1.0]])


def fk(table, q):
    T = np.eye(4)
    for (a, alpha, d, off), qi in zip(table, q):
        T = T @ mdh(a, alpha, d, qi + off)
    return T


def errors(Tc, Tm):
    R = Tc[:3, :3].T @ Tm[:3, :3]
    s = np.linalg.norm([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2
    return np.linalg.norm(Tc[:3, 3] - Tm[:3, 3]) * 1000, np.degrees(np.arctan2(s, (np.trace(R) - 1) / 2))


def load_real(path):
    rows = []
    with open(path, newline='') as f:
        for r in csv.DictReader(f):
            q = np.array([float(r[f'q{i}']) for i in range(1, 7)])
            T = np.eye(4)
            T[:3, :3] = [[float(r[f'ctrl_r{i}{j}']) for j in (1, 2, 3)] for i in (1, 2, 3)]
            T[:3, 3] = [float(r[f'ctrl_{k}']) for k in 'xyz']
            rows.append((r['pose'], q, T))
    return rows


def analyse(data):
    raw = np.asarray(data['dh_raw'], dtype=float)[:24].reshape(6, 4)
    print(f"versao: {data.get('version')}   tcp_offset: {data.get('tcp_offset')}")
    print('\nvalores brutos de get_dh_params() (4 por junta):')
    for i, row in enumerate(raw, 1):
        print(f'   junta {i}: ' + '  '.join(f'{v:12.6f}' for v in row))

    cost, perm, table = interpret(raw)
    print(f'\nordem identificada: coluna bruta {perm} -> {NAMES}   (custo {cost:.2f})')
    print('\n i   a_{i-1} [mm]        alpha_{i-1} [deg]     d_i [mm]            theta_off [deg]')
    print('     ctrl    nom   dif   ctrl    nom    dif    ctrl    nom   dif   ctrl    nom    dif')
    for i in range(6):
        c, n = table[i], NOMINAL[i]
        print(f' {i + 1} '
              f'{c[0] * 1e3:7.3f} {n[0] * 1e3:6.1f} {(c[0] - n[0]) * 1e3:+6.3f} '
              f'{np.degrees(c[1]):7.3f} {np.degrees(n[1]):6.1f} {np.degrees(wrap(c[1] - n[1])):+7.4f} '
              f'{c[2] * 1e3:7.3f} {n[2] * 1e3:6.1f} {(c[2] - n[2]) * 1e3:+6.3f} '
              f'{np.degrees(c[3]):7.3f} {np.degrees(n[3]):6.1f} {np.degrees(wrap(c[3] - n[3])):+7.4f}')

    if not os.path.exists(REAL_CSV):
        print(f'\n(sem {REAL_CSV}: validacao saltada)')
        return
    print('\nlw1_fk_real.csv - pose do controlador vs. cinematica direta com:')
    print('            tabela nominal (a tua FK)     tabela lida do controlador')
    worst = np.zeros(4)
    for name, q, T in load_real(REAL_CSV):
        ep_n, eo_n = errors(fk(NOMINAL, q), T)
        ep_c, eo_c = errors(fk(table, q), T)
        worst = np.maximum(worst, [ep_n, eo_n, ep_c, eo_c])
        print(f'   {name:<8} {ep_n:7.3f} mm {eo_n:7.4f} deg       {ep_c:7.3f} mm {eo_c:7.4f} deg')
    print(f'   {"pior":<8} {worst[0]:7.3f} mm {worst[1]:7.4f} deg       {worst[2]:7.3f} mm {worst[3]:7.4f} deg')
    print('\nSe a coluna da direita for muito menor, o controlador usa estes parametros '
          'calibrados e a diferenca para a P1.4 vem dai, nao da tua tabela.')


def main(argv):
    if len(argv) >= 2 and argv[0] == '--file':
        with open(argv[1]) as f:
            data = json.load(f)
    elif len(argv) == 1:
        data = read_robot(argv[0])
    else:
        raise SystemExit(__doc__)
    analyse(data)


if __name__ == '__main__':
    main(sys.argv[1:])
