"""LW0 parte 1, par. 5.1, exercicio 2: ler as gamas de junta reportadas pelo controlador
e compara-las com a especificacao (par. 1.2). Nao move o braco.

    python scripts/ex2_joint_ranges.py [--sim]
"""

from _common import parse_args, write_csv

from lite6.session import SPEC_JOINT_RANGES_DEG, call, close_session, safe_session


def main():
    _, cfg = parse_args(__doc__.splitlines()[0])
    arm = safe_session(cfg)
    try:
        states = call(arm, 'get_reduced_states')
        ranges = list(states[4]) if len(states) > 4 else []
        print('Gamas de junta do modo reduzido reportadas pelo controlador (graus):')
        rows = []
        for i, (lo_s, hi_s) in enumerate(SPEC_JOINT_RANGES_DEG):
            lo, hi = (ranges[2 * i], ranges[2 * i + 1]) if len(ranges) >= 2 * i + 2 else (None, None)
            # o controlador tambem responde se um vetor de juntas excede os limites
            out_lo = call(arm, 'is_joint_limit', _probe(i, lo_s))
            out_hi = call(arm, 'is_joint_limit', _probe(i, hi_s))
            print(f'  J{i + 1}: controlador [{lo}, {hi}]   especificacao [{lo_s}, {hi_s}]   '
                  f'extremos da especificacao fora do limite: {out_lo}/{out_hi}')
            rows.append({'junta': f'J{i + 1}', 'ctrl_min': lo, 'ctrl_max': hi,
                         'spec_min': lo_s, 'spec_max': hi_s,
                         'spec_min_fora_limite': out_lo, 'spec_max_fora_limite': out_hi})
        print('escrito:', write_csv(cfg, 'ex2_joint_ranges', rows))
    finally:
        close_session(arm)


def _probe(i, value):
    """Vetor de juntas com a junta i no valor dado e as restantes numa postura segura."""
    q = [0.0, 30.0, 60.0, 0.0, 60.0, 0.0]
    q[i] = value
    return q


if __name__ == '__main__':
    main()
