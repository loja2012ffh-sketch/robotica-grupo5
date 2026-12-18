"""Straight-line Cartesian motion with the velocity law, and primitive P1 (place a mark).

A motion is a chain of straight segments of the TCP in the board frame. Each
segment has a trapezoidal speed profile from v0 to v1 with cruise speed at most
vmax and acceleration `accel`, so the speed is continuous from one segment to
the next. The velocity law (Challenge 3.2, FR-04) comes from the chain itself:

    transit   0 -> v_peak -> v_descent       free motion at h_fly, peak v_peak
    descent   v_descent -> v_contact         vertical, monotonic decrease
    approach  v_contact (constant)           final approach segment, ends in contact
                                             (the mark in the supply, the board)

The chain is sampled every `dt`; every sample is solved by the inverse
kinematics of LW2 (select_solution: nearest to the previous sample, so the arm
configuration does not change along the motion) and checked: reachable inside
the joint ranges (FR-05 b), joint speed below qdot_max and smallest singular value
of the Jacobian above sigma_min (FR-07). A failed check rejects the whole plan
before anything moves.
"""

import math
from dataclasses import dataclass, field

import numpy as np

from lite6_kinematics.forward_kinematics import forward_kinematics
from lite6_ik.inverse_kinematics import inverse_kinematics, select_solution
from lite6_velocity.velocity_control import jacobian

from .geometry import tool_transform


# --- speed profile -------------------------------------------------------------
def trapezoid(L, v0, v1, vmax, a, dt):
    """Times t (s) and arc lengths s (m) of a trapezoidal profile over length L.

    Starts at speed v0, ends at v1, cruises at most at vmax, accelerates at a.
    The first sample is t = 0 (s = 0), the last is t = T (s = L).
    """
    if L <= 1e-9:
        return np.array([0.0]), np.array([0.0])
    vpk = min(vmax, math.sqrt(a * L + 0.5 * (v0 * v0 + v1 * v1)))
    if vpk < max(v0, v1) - 1e-9:
        raise ValueError(f'segment of {L * 1000:.1f} mm too short to go from {v0} to {v1} m/s')
    vpk = max(vpk, v0, v1)
    t1, t3 = (vpk - v0) / a, (vpk - v1) / a
    d1, d3 = (vpk ** 2 - v0 ** 2) / (2 * a), (vpk ** 2 - v1 ** 2) / (2 * a)
    d2 = max(L - d1 - d3, 0.0)
    t2 = d2 / vpk
    T = t1 + t2 + t3
    n = max(int(math.ceil(T / dt)), 1)
    t = np.linspace(0.0, T, n + 1)
    s = np.empty_like(t)
    for k, tk in enumerate(t):
        if tk <= t1:
            s[k] = v0 * tk + 0.5 * a * tk ** 2
        elif tk <= t1 + t2:
            s[k] = d1 + vpk * (tk - t1)
        else:
            u = tk - t1 - t2
            s[k] = d1 + d2 + vpk * u - 0.5 * a * u ** 2
    s[-1] = L
    return t, np.clip(s, 0.0, L)


@dataclass
class Segment:
    label: str
    p0: np.ndarray          # (x, y, h) in {B}
    p1: np.ndarray
    v0: float
    v1: float
    vmax: float
    heading0: float = 0.0   # rad, tool x axis in the board plane
    heading1: float = 0.0
    tilt0: float = 0.0      # rad, tool turned about the board x axis (0: vertical; only T-08 b)
    tilt1: float = 0.0


@dataclass
class Plan:
    ok: bool = True
    reason: str = ''
    t: list = field(default_factory=list)          # s
    q: list = field(default_factory=list)          # (6,) rad
    p: list = field(default_factory=list)          # (3,) TCP in {S}
    label: list = field(default_factory=list)
    sigma_min: float = math.inf     # smallest singular value of J (reported)
    mu_min: float = math.inf        # smallest conditioning along the commanded motion (FR-07)
    qdot_max: float = 0.0

    @property
    def duration(self):
        return self.t[-1] if self.t else 0.0

    def fail(self, reason):
        self.ok, self.reason = False, reason
        return self


def tcp_from_q(q, cfg):
    return forward_kinematics(q) @ tool_transform(cfg)


def task_conditioning(q, T_from, T_to, tool_length, ell):
    """Conditioning of the arm along the commanded motion T_from -> T_to (FR-07), in m/rad.

    The commanded twist dx (TCP displacement, tool rotation scaled by the length ell) is mapped
    to the joint motion it needs, dq = J+ dx' (J+ the pseudo-inverse of the Jacobian of the
    flange); mu = |dx| / |dq| is how far the TCP moves per radian of joint motion. sigma_min(J)
    goes to 0 at every wrist alignment (q5 = 0), also when the motion does not need the lost
    direction (a vertical descent with the tool vertical: dq stays bounded); mu goes to 0 only
    when the commanded motion itself needs the lost direction, which is the singularity that
    matters for this motion.
    """
    dp = T_to[:3, 3] - T_from[:3, 3]
    dR = T_from[:3, :3].T @ T_to[:3, :3]
    angle = math.acos(max(-1.0, min(1.0, (np.trace(dR) - 1.0) / 2.0)))
    if angle < 1e-9:
        w = np.zeros(3)
    else:
        axis = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]]) / (2 * math.sin(angle))
        w = T_from[:3, :3] @ axis * angle                     # rotation vector in {S}
    r = T_from[:3, :3] @ np.array([0.0, 0.0, tool_length])   # flange -> TCP
    dp_flange = dp - np.cross(w, r)
    dx = np.concatenate([dp_flange, w])
    size = math.sqrt(float(dp @ dp) + (ell * float(w @ w) ** 0.5) ** 2)
    if size < 1e-12:
        return math.inf
    dq = np.linalg.pinv(jacobian(q), rcond=1e-12) @ dx
    n = float(np.linalg.norm(dq))
    return math.inf if n < 1e-15 else size / n


def plan_segments(board, cfg, segments, q_start, keep_partial=False):
    """Sample, solve and check a chain of segments, starting at configuration q_start.

    With keep_partial, a plan stopped by the conditioning check (FR-07) keeps the samples before
    the threshold: the arm can be taken up to there and then abort (singularity test, T-08 b).
    """
    lim = cfg['limits']
    dt, a = float(cfg['motion']['dt']), float(cfg['velocity']['accel'])
    T_tool_inv = np.linalg.inv(tool_transform(cfg))
    L_tool = float(cfg['tool']['length'])
    ell = float(lim.get('rot_length', 0.1))
    mu_min = float(lim.get('mu_min', 0.0))
    plan = Plan()
    q_prev = np.asarray(q_start, dtype=float)
    t_prev = 0.0
    plan.t.append(0.0)
    plan.q.append(q_prev.copy())
    plan.p.append(tcp_from_q(q_prev, cfg)[:3, 3])
    plan.label.append('start')
    for seg in segments:
        d = np.asarray(seg.p1, dtype=float) - np.asarray(seg.p0, dtype=float)
        L = float(np.linalg.norm(d))
        L_path = L if L > 1e-6 else ell * abs(seg.tilt1 - seg.tilt0)    # a turn on the spot
        T_prev = board.tcp_pose(seg.p0[:2], seg.p0[2], seg.heading0, seg.tilt0)
        try:
            ts, ss = trapezoid(L_path, seg.v0, seg.v1, seg.vmax, a, dt)
        except ValueError as e:
            return plan.fail(f'{seg.label}: {e}')
        for tk, sk in zip(ts[1:], ss[1:]):
            f = sk / L_path if L_path > 0 else 1.0
            pb = seg.p0 + f * d
            heading = seg.heading0 + f * (seg.heading1 - seg.heading0)
            tilt = seg.tilt0 + f * (seg.tilt1 - seg.tilt0)
            T_tcp = board.tcp_pose(pb[:2], pb[2], heading, tilt)
            q = select_solution(inverse_kinematics(T_tcp @ T_tool_inv), q_prev)
            t = t_prev + tk
            if q is None:
                return plan.fail(f'{seg.label}: unreachable or outside the joint ranges at t={t:.2f}s')
            qdot = float(np.max(np.abs(q - q_prev))) / max(t - plan.t[-1], 1e-6)
            sigma = float(np.linalg.svd(jacobian(q), compute_uv=False)[-1])
            mu = task_conditioning(q_prev, T_prev, T_tcp, L_tool, ell)
            T_prev = T_tcp
            if mu < mu_min:                         # FR-07: stop before the singular configuration
                why = (f'{seg.label}: SINGULARITY AHEAD, conditioning {mu:.4f} m/rad < mu_min {mu_min} '
                       f'at t={t:.2f}s (sigma_min(J) {sigma:.4f}, q5 {math.degrees(q[4]):.1f} deg)')
                if not keep_partial:
                    plan.t, plan.q, plan.p, plan.label = plan.t[:1], plan.q[:1], plan.p[:1], plan.label[:1]
                return plan.fail(why)
            plan.qdot_max = max(plan.qdot_max, qdot)
            plan.sigma_min = min(plan.sigma_min, sigma)
            plan.mu_min = min(plan.mu_min, mu)
            if qdot > float(lim['qdot_max']):
                return plan.fail(f'{seg.label}: joint speed {qdot:.2f} rad/s > qdot_max at t={t:.2f}s')
            if sigma < float(lim['sigma_min']):
                return plan.fail(f'{seg.label}: sigma_min {sigma:.3f} < {lim["sigma_min"]} at t={t:.2f}s')
            plan.t.append(t)
            plan.q.append(q)
            plan.p.append(T_tcp[:3, 3])
            plan.label.append(seg.label)
            q_prev = q
        t_prev += ts[-1]
    return plan


# --- home ------------------------------------------------------------------------
def home_q(board, cfg):
    """Home configuration (FR-01): the IK solution of the home pose nearest to home.q_seed_deg."""
    h = cfg['home']
    T = board.tcp_pose(h['xy'], float(h['h']), math.radians(float(h['heading_deg'])))
    seed = np.radians(np.asarray(h['q_seed_deg'], dtype=float))
    q = select_solution(inverse_kinematics(T @ np.linalg.inv(tool_transform(cfg))), seed)
    if q is None:
        raise ValueError('the home pose has no solution inside the joint ranges')
    return q


def home_in_board(cfg):
    """Home TCP (x, y, h) and heading, in {B}."""
    h = cfg['home']
    return np.array([h['xy'][0], h['xy'][1], float(h['h'])]), math.radians(float(h['heading_deg']))


def wrap_near(angle, ref, period=2 * math.pi):
    """angle + k * period nearest to ref."""
    return ref + (angle - ref + period / 2) % period - period / 2


# --- touching and survey ---------------------------------------------------------



def plan_goto(board, cfg, place, h, q_start):
    """From home, transit above `place` (cell, supply place or [x, y] in {B}) and descend to the
    TCP height h above the board; stay there (touching the reference points, T-01)."""
    hd = cfg['heights']
    v = cfg['velocity']
    p_home, hd_home = home_in_board(cfg)
    try:
        c = np.asarray(place, dtype=float) if not isinstance(place, str) else board.place_b(place)
    except ValueError as e:
        return Plan().fail(str(e))
    ht = float(hd['h_fly'])
    top, bottom = np.array([c[0], c[1], max(ht, h)]), np.array([c[0], c[1], h])
    segments = [Segment('transit', p_home, top, 0.0, 0.0, float(v['v_peak']), hd_home, hd_home),
                Segment('descent', top, bottom, 0.0, 0.0, float(v['v_descent']), hd_home, hd_home)]
    return plan_segments(board, cfg, segments, q_start)


# --- primitive P1: grasp in the supply, fly, place on the cell ----------------------
def _approach_down(at_xy, h_from, h_to, gap, v, heading):
    """Descent from h_from to h_to + gap (v_descent -> v_contact), then gap at v_contact (FR-04)."""
    vd, vc = float(v['v_descent']), float(v['v_contact'])
    p0 = np.array([at_xy[0], at_xy[1], h_from])
    p1 = np.array([at_xy[0], at_xy[1], h_to + gap])
    p2 = np.array([at_xy[0], at_xy[1], h_to])
    return [Segment('descent', p0, p1, vd, vc, vd, heading, heading),
            Segment('approach', p1, p2, vc, vc, vc, heading, heading)]


def transfer_steps(board, cfg, p_from, heading_from, src_xy, dst_xy, heading):
    """Steps that move the piece at src_xy (board frame) to dst_xy, starting at TCP p_from.

    Returns a list of ('move', [segments]) and ('grip', 'open'|'close'|'release'), and the TCP at the end
    (above dst_xy at h_fly, gripper open).
    """
    v, h, g = cfg['velocity'], cfg['heights'], cfg['grasp']
    vp, vd = float(v['v_peak']), float(v['v_descent'])
    hf, hg, gap = float(h['h_fly']), float(g['h_grasp']), float(g['gap'])
    h_place = hg + float(g['place_lift'])
    above_src = np.array([src_xy[0], src_xy[1], hf])
    above_dst = np.array([dst_xy[0], dst_xy[1], hf])
    steps = [('grip', 'open'),
             ('move', [Segment('transit', np.asarray(p_from), above_src, 0.0, vd, vp, heading_from, heading)]
              + _approach_down(src_xy, hf, hg, gap, v, heading)),
             ('grip', 'close'),
             ('move', [Segment('lift', np.array([src_xy[0], src_xy[1], hg]), above_src, 0.0, 0.0, vd, heading, heading),
                       Segment('fly', above_src, above_dst, 0.0, vd, vp, heading, heading)]
              + _approach_down(dst_xy, hf, h_place, gap, v, heading)),
             ('grip', 'release'),
             ('move', [Segment('retract', np.array([dst_xy[0], dst_xy[1], h_place]), above_dst, 0.0, 0.0, vd,
                               heading, heading)])]
    return steps, above_dst



def plan_steps(board, cfg, steps, q_start):
    """Plan every 'move' of a list of steps in turn (each starts where the previous ends).

    Returns (list of ('move', Plan) / ('grip', ...), ok, reason). Nothing is executed if any
    move is rejected (FR-07).
    """
    out, q = [], np.asarray(q_start, dtype=float)
    for kind, arg in steps:
        if kind == 'grip':
            out.append((kind, arg))
            continue
        plan = plan_segments(board, cfg, arg, q)
        if not plan.ok:
            return out, False, plan.reason
        out.append((kind, plan))
        q = np.asarray(plan.q[-1])
    return out, True, ''


def manipulation_steps(board, cfg, transfers):
    """Home -> every (src_xy, dst_xy) transfer in turn -> home: the steps of P1."""
    p_home, hd_home = home_in_board(cfg)
    heading = hd_home                       # the same heading at every place: no wrist turn in flight
    steps, p, hd = [], p_home, hd_home
    for src, dst in transfers:
        st, p = transfer_steps(board, cfg, p, hd, src, dst, heading)
        steps += st
        hd = heading
    steps.append(('move', [Segment('return', p, p_home, 0.0, 0.0, float(cfg['velocity']['v_peak']), hd, hd_home)]))
    return steps


def place_steps(board, cfg, supply, cell):
    """P1: the mark at supply place `supply` onto `cell`, from home to home."""
    return manipulation_steps(board, cfg, [(board.place_b(supply), board.centre_b(cell))])


def singular_test_segments(board, cfg):
    """T-08 b: from home, above `from` at height h, then towards `to` at the same height with the
    tool rolled by roll_deg about the board x axis: the wrist approaches its alignment (q5 -> 0)
    and the conditioning along the motion drops; the plan must stop before mu_min (FR-07)."""
    st = cfg['singular_test']
    p_home, hd = home_in_board(cfg)
    a = board.place_b(st['from']) if isinstance(st['from'], str) else np.asarray(st['from'], dtype=float)
    z = np.asarray(st['to'], dtype=float) if not isinstance(st['to'], str) else board.place_b(st['to'])
    h = float(st['h'])
    p0, p1 = np.array([a[0], a[1], h]), np.array([z[0], z[1], h])
    v = float(st['v'])
    return [Segment('transit', p_home, p0, 0.0, 0.0, float(cfg['velocity']['v_peak']), hd, hd),
            Segment('towards alignment', p0, p1, 0.0, 0.0, v, hd, hd, 0.0, math.radians(float(st['roll_deg'])))]
