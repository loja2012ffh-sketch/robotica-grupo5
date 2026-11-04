"""Tabela DH modificada (Craig) do Lite 6 a partir de medicoes: angulos de junta + pose do end-effector.

So usa numpy. Corre no Windows ou no container:

    python dh_from_measurements.py medicoes.csv

O CSV (escrito por measure_dh.py) tem uma linha por medicao:
    label, q1..q6 (rad), T11..T44 (pose de link_eef em link_base, metros)
    label = home   -> q = 0
            J<i>   -> so a junta i rodada em relacao a home
            V<k>   -> configuracoes de validacao (qualquer q)

Metodo
    1. Eixo de cada junta. Rodar so a junta i de dq leva o end-effector de
       T_home para T_k = M T_home, e M = T_k T_home^-1 e uma rotacao pura em
       torno do eixo i:
           direcao  z_i = phi(R_M) / dq        (phi = vetor de rotacao)
           ponto    p_i resolve (I - R_M) p = t_M   (minimos quadrados)
    2. Referenciais {1}..{5} pelas regras de Craig (sec. 3.4), com {0} = link_base
       e {6} = link_eef impostos:
           origem de {i} = pe da normal comum entre os eixos i e i+1, no eixo i
           x_i = ao longo dessa normal comum
           eixos que se intersetam: x_i = +-(z_i x z_{i+1}), o mais proximo de x_{i-1}
           eixos paralelos: origem escolhida para que d_i = 0
    3. Parametros entre {i-1} e {i}:
           a_{i-1}     = (o_i - o_{i-1}) . x_{i-1}
           alpha_{i-1} = angulo de z_{i-1} para z_i em torno de x_{i-1}
           d_i         = (o_i - o_{i-1}) . z_i
           theta_i     = angulo de x_{i-1} para x_i em torno de z_i  (em q = 0: o offset)
    4. Validacao: a cinematica direta com a tabela obtida reproduz todas as
       poses medidas? (erros e_p, e_o como no LW1)
"""

import csv
import sys

import numpy as np

# Medicoes tem ruido: dois eixos que fazem menos de EPS_ANG entre si sao paralelos,
# e dois eixos a menos de EPS_DIST um do outro intersetam-se.
EPS_ANG = 0.01      # rad (~0.6 graus)
EPS_DIST = 0.5e-3   # m


# --- utilitarios ------------------------------------------------------------------
def rotation_vector(R):
    v = 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    s, c = np.linalg.norm(v), 0.5 * (np.trace(R) - 1.0)
    return v if s < 1e-12 else (np.arctan2(s, c) / s) * v


def signed_angle(a, b, axis):
    """Angulo de a para b em torno de axis (a, b perpendiculares a axis)."""
    return float(np.arctan2(np.cross(a, b) @ axis, a @ b))


def unit(v):
    return v / np.linalg.norm(v)


def mdh(a, alpha, d, theta):
    ca, sa, ct, st = np.cos(alpha), np.sin(alpha), np.cos(theta), np.sin(theta)
    return np.array([[ct, -st, 0, a],
                     [st * ca, ct * ca, -sa, -sa * d],
                     [st * sa, ct * sa, ca, ca * d],
                     [0, 0, 0, 1.0]])


def fk(table, q):
    T = np.eye(4)
    for (a, alpha, d, off), qi in zip(table, q):
        T = T @ mdh(a, alpha, d, qi + off)
    return T


def errors(Tc, Tm):
    R = Tc[:3, :3].T @ Tm[:3, :3]
    return np.linalg.norm(Tc[:3, 3] - Tm[:3, 3]), np.linalg.norm(rotation_vector(R))


def closest_points(p1, u1, p2, u2):
    """Pontos mais proximos entre as retas p1 + s u1 e p2 + t u2 (nao paralelas)."""
    w = p1 - p2
    b = u1 @ u2
    den = 1.0 - b * b
    s = (b * (u2 @ w) - (u1 @ w)) / den
    t = ((u2 @ w) - b * (u1 @ w)) / den
    return p1 + s * u1, p2 + t * u2


# --- leitura ----------------------------------------------------------------------
def load(path):
    rows = []
    with open(path, newline='') as f:
        for r in csv.DictReader(f):
            q = np.array([float(r[f'q{i}']) for i in range(1, 7)])
            T = np.array([float(r[f'T{i}{j}']) for i in range(1, 5) for j in range(1, 5)]).reshape(4, 4)
            rows.append((r['label'], q, T))
    return rows


# --- 1. eixos das juntas ----------------------------------------------------------
def joint_axes(rows):
    homes = [(q, T) for lab, q, T in rows if lab == 'home']
    q_home, T_home = homes[0]
    axes = []
    print('1. Eixos das juntas (no referencial {0}), medidos a partir de q = 0')
    for i in range(6):
        zs, A, b = [], [], []
        for lab, q, T in rows:
            if lab != f'J{i + 1}':
                continue
            dq = q[i] - q_home[i]
            M = T @ np.linalg.inv(T_home)
            phi = rotation_vector(M[:3, :3])
            zs.append(phi / dq)
            A.append(np.eye(3) - M[:3, :3])
            b.append(M[:3, 3])
            print(f'   J{i + 1}: dq = {np.degrees(dq):7.2f} deg   rotacao medida = '
                  f'{np.degrees(np.linalg.norm(phi)):7.2f} deg')
        z = unit(np.mean(zs, axis=0))
        p = np.linalg.lstsq(np.vstack(A), np.concatenate(b), rcond=None)[0]
        p = p - (p @ z) * z                 # ponto do eixo mais perto da origem
        axes.append((p, z))
        print(f'       eixo {i + 1}: direcao z = {np.round(z, 4)}, ponto = {np.round(p * 1000, 2)} mm')
    return q_home, T_home, axes


# --- 2. referenciais --------------------------------------------------------------
def frames(axes, T_home):
    o = [np.zeros(3)]
    x = [np.array([1.0, 0, 0])]
    z = [np.array([0, 0, 1.0])]
    foot_next = None                        # pe da normal comum anterior no eixo i
    for i in range(5):                      # referenciais {1}..{5}
        p_i, z_i = axes[i]
        p_n, z_n = axes[i + 1]
        if np.linalg.norm(np.cross(z_i, z_n)) < EPS_ANG:      # eixos paralelos
            base = foot_next if foot_next is not None else p_i + ((o[-1] - p_i) @ z_i) * z_i
            o_i = base                                         # d_i = 0
            w = p_n - o_i
            w = w - (w @ z_i) * z_i
            x_i = unit(w) if np.linalg.norm(w) > EPS_DIST else x[-1]
            foot_next = o_i + w
        else:
            c_i, c_n = closest_points(p_i, z_i, p_n, z_n)
            o_i = c_i
            if np.linalg.norm(c_n - c_i) > EPS_DIST:
                x_i = unit(c_n - c_i)
            else:                                              # intersetam-se
                x_i = unit(np.cross(z_i, z_n))
                if x_i @ x[-1] < 0:
                    x_i = -x_i
            foot_next = c_n
        o.append(o_i)
        x.append(x_i)
        z.append(z_i)
    o.append(T_home[:3, 3])                 # {6} = link_eef
    x.append(T_home[:3, 0])
    z.append(T_home[:3, 2])
    print(f'\n   z6 (link_eef) . eixo 6 = {z[6] @ axes[5][1]:+.6f}  (deve ser +1)')
    return o, x, z


# --- 3. parametros ----------------------------------------------------------------
def dh_table(o, x, z, q_home):
    table = []
    for i in range(1, 7):
        r = o[i] - o[i - 1]
        a = r @ x[i - 1]
        alpha = signed_angle(z[i - 1], z[i], x[i - 1])
        d = r @ z[i]
        theta = signed_angle(x[i - 1], x[i], z[i])
        table.append([a, alpha, d, theta - q_home[i - 1]])
    return np.array(table)


def main(path):
    rows = load(path)
    q_home, T_home, axes = joint_axes(rows)
    o, x, z = frames(axes, T_home)
    table = dh_table(o, x, z, q_home)

    print('\n2. Origens dos referenciais em q = 0 (mm)')
    for i, oi in enumerate(o):
        print(f'   {{{i}}}: {np.round(oi * 1000, 2)}')

    print('\n3. Tabela DH modificada')
    print('    i   a_{i-1} [mm]  alpha_{i-1} [deg]   d_i [mm]   theta_offset_i [deg]')
    for i, (a, al, d, off) in enumerate(table, start=1):
        print(f'    {i}   {a * 1000:10.2f}   {np.degrees(al):14.2f}   {d * 1000:9.2f}   {np.degrees(off):16.2f}')

    print('\n4. Validacao: cinematica direta da tabela vs. todas as poses medidas')
    worst_p = worst_o = 0.0
    for lab, q, T in rows:
        ep, eo = errors(fk(table, q), T)
        worst_p, worst_o = max(worst_p, ep), max(worst_o, eo)
        if lab.startswith('V'):
            print(f'   {lab:<6} e_p = {ep * 1000:8.4f} mm   e_o = {np.degrees(eo):8.5f} deg')
    print(f'   pior de todas as {len(rows)} poses: e_p = {worst_p * 1000:.4f} mm, '
          f'e_o = {np.degrees(worst_o):.5f} deg')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'medicoes.csv')
