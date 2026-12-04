"""Metricas e graficos de execucoes do LW3 (ferramenta do grupo, sem ROS).

    python lw3_metricas.py registos/C1_fechada.csv [outros.csv ...] [--fonte tf|ctrl] [--out graficos]

Para cada registo do lw3_regista.py, durante o estado running (Tabela 3 do enunciado):
    e_r = sqrt((x - cx)^2 + (y - cy)^2) - r     erro radial
    e_z = z - cz                                erro de altura
    e_th = angulo de R_d^T R                     erro de orientacao (R_d: roll pi, pitch 0, yaw 0)
    e_s = || p(t) - p_d(t) ||                   erro de seguimento, p_d(t) = c + r (cos a, sin a, 0),
                                                a = alpha_dot * t, t desde a entrada em running
    qdot_i                                      velocidade de junta medida (/joint_states; se o
                                                topico nao a trouxer, diferencas finitas dos angulos)
A pose medida e a do tf (Gazebo) ou a do controlador (robo, --fonte ctrl, por omissao quando existe).
Escreve <out>/<nome>.png (vista de cima, erros e velocidades) e acrescenta uma linha a
<out>/resumo.csv com os maximos, o estado final e e_r, e_z no fim de cada volta (E.1).
"""

import argparse
import csv
import math
import os

import numpy as np

R_D = np.diag([1.0, -1.0, -1.0])
FINAL = ('done', 'singular', 'too_fast', 'unreachable')


def angle_of(R):
    s = np.linalg.norm([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2.0
    return math.atan2(s, (np.trace(R) - 1.0) / 2.0)


def load(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def f(row, k):
    v = row.get(k, '')
    return float(v) if v not in ('', None) else float('nan')


def analyse(path, fonte=None):
    rows = load(path)
    if not rows:
        raise ValueError(f'{path} esta vazio')
    if fonte is None:
        fonte = 'ctrl' if rows[0].get('robot') == 'real' and any(r.get('ctrl_x') for r in rows) else 'tf'
    c = np.array([f(rows[0], 'c_x'), f(rows[0], 'c_y'), f(rows[0], 'c_z')])
    r, w = f(rows[0], 'radius'), f(rows[0], 'alpha_dot')
    statuses = [x['status'] for x in rows]
    final = next((s for s in reversed(statuses) if s in FINAL), statuses[-1])
    run = [x for x in rows if x['status'] == 'running']
    if len(run) < 3:
        return {'nome': os.path.splitext(os.path.basename(path))[0], 'fonte': fonte, 'estado_final': final,
                'n': 0}, None
    t0 = f(run[0], 't')
    t = np.array([f(x, 't') - t0 for x in run])
    P = np.array([[f(x, f'{fonte}_{k}') for k in 'xyz'] for x in run])
    Rm = np.array([[[f(x, f'{fonte}_r{i}{j}') for j in (1, 2, 3)] for i in (1, 2, 3)] for x in run])
    Q = np.array([[f(x, f'q{i}') for i in range(1, 7)] for x in run])
    QD = np.array([[f(x, f'qd{i}') for i in range(1, 7)] for x in run])
    if np.all(np.isnan(QD)) or np.nanmax(np.abs(QD)) == 0.0:
        QD = np.gradient(Q, t, axis=0)
    ok = ~np.isnan(P).any(axis=1)
    t, P, Rm, QD = t[ok], P[ok], Rm[ok], QD[ok]

    alpha = w * t
    Pd = c + r * np.column_stack([np.cos(alpha), np.sin(alpha), np.zeros_like(alpha)])
    er = np.hypot(P[:, 0] - c[0], P[:, 1] - c[1]) - r
    ez = P[:, 2] - c[2]
    eth = np.array([angle_of(R_D.T @ R) for R in Rm])
    es = np.linalg.norm(P - Pd, axis=1)
    period = 2 * math.pi / w
    laps_end = []
    k = 1
    while k * period <= t[-1] + 0.05:      # a ultima volta acaba no instante do done
        i = int(np.argmin(np.abs(t - k * period)))
        laps_end.append((er[i], ez[i]))
        k += 1
    res = {
        'nome': os.path.splitext(os.path.basename(path))[0], 'fonte': fonte, 'estado_final': final,
        'n': len(t), 'duracao_s': t[-1],
        'max_abs_er_mm': np.abs(er).max() * 1e3, 'max_abs_ez_mm': np.abs(ez).max() * 1e3,
        'max_eth_deg': math.degrees(eth.max()), 'max_es_mm': es.max() * 1e3,
        'max_abs_qdot': np.nanmax(np.abs(QD)),
        'fim_volta_er_ez_mm': ' '.join(f'({a * 1e3:.2f},{b * 1e3:.2f})' for a, b in laps_end),
    }
    data = dict(t=t, P=P, Pd=Pd, er=er, ez=ez, eth=eth, es=es, QD=QD, c=c, r=r)
    return res, data


def plot(res, data, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    t, c, r = data['t'], data['c'], data['r']
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    a = np.linspace(0, 2 * math.pi, 400)
    ax[0, 0].plot((c[0] + r * np.cos(a)) * 1e3, (c[1] + r * np.sin(a)) * 1e3, 'k--', lw=1, label='desejada')
    ax[0, 0].plot(data['P'][:, 0] * 1e3, data['P'][:, 1] * 1e3, lw=1, label='medida')
    ax[0, 0].set_aspect('equal')
    ax[0, 0].set(xlabel='x [mm]', ylabel='y [mm]', title='Trajetória vista de cima')
    ax[0, 0].legend(fontsize=8)
    ax[0, 1].plot(t, data['er'] * 1e3, label='$e_r$')
    ax[0, 1].plot(t, data['ez'] * 1e3, label='$e_z$')
    ax[0, 1].plot(t, data['es'] * 1e3, label='$e_s$')
    ax[0, 1].set(xlabel='t [s]', ylabel='[mm]', title='Erros de posição')
    ax[0, 1].legend(fontsize=8)
    ax[1, 0].plot(t, np.degrees(data['eth']))
    ax[1, 0].set(xlabel='t [s]', ylabel=r'$e_\theta$ [°]', title='Erro de orientação')
    for i in range(6):
        ax[1, 1].plot(t, data['QD'][:, i], lw=1, label=f'$\\dot q_{i + 1}$')
    ax[1, 1].set(xlabel='t [s]', ylabel='[rad/s]', title='Velocidades de junta medidas')
    ax[1, 1].legend(fontsize=7, ncol=3)
    for x in ax.flat:
        x.grid(alpha=0.3)
    fig.suptitle(f"{res['nome']} ({res['fonte']}) — estado final {res['estado_final']}")
    fig.tight_layout()
    path = os.path.join(out, f"{res['nome']}.png")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('csv', nargs='+')
    p.add_argument('--fonte', choices=['tf', 'ctrl'])
    p.add_argument('--out', default='graficos')
    a = p.parse_args()
    import glob
    a.csv = sorted({f for pat in a.csv for f in (glob.glob(pat) or [pat])})   # *.csv tambem no Windows
    os.makedirs(a.out, exist_ok=True)
    resumo = os.path.join(a.out, 'resumo.csv')
    keys = ['nome', 'fonte', 'estado_final', 'n', 'duracao_s', 'max_abs_er_mm', 'max_abs_ez_mm',
            'max_eth_deg', 'max_es_mm', 'max_abs_qdot', 'fim_volta_er_ez_mm']
    new = not os.path.exists(resumo)
    with open(resumo, 'a', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        if new:
            w.writeheader()
        for path in a.csv:
            res, data = analyse(path, a.fonte)
            w.writerow({k: (f'{v:.4f}' if isinstance(v, float) else v) for k, v in res.items()})
            if data is None:
                print(f"{res['nome']}: sem fase running, estado final {res['estado_final']}")
                continue
            png = plot(res, data, a.out)
            print(f"{res['nome']} [{res['fonte']}] {res['estado_final']}: |er| {res['max_abs_er_mm']:.3f} mm, "
                  f"|ez| {res['max_abs_ez_mm']:.3f} mm, eth {res['max_eth_deg']:.4f} deg, "
                  f"es {res['max_es_mm']:.3f} mm, |qdot| {res['max_abs_qdot']:.3f} rad/s -> {png}")
            if res['fim_volta_er_ez_mm']:
                print(f"   fim de cada volta (er, ez) mm: {res['fim_volta_er_ez_mm']}")


if __name__ == '__main__':
    main()
