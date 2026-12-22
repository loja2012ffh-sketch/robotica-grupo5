"""Geometry of the challenge: configuration, tool frame and board frame (FR-02).

Frames
------
{S}  link_base of the robot (the frame of the forward kinematics, {0}).
{6}  flange, the last frame of forward_kinematics().
{T}  TCP: {6} translated by tool.length along z6 (tips of the closed gripper).
{B}  board: origin at the centre of the grid, on the surface the marks stand on (the table);
     x from the robot outwards, y to the robot's left, z up.
     Cell (file i = a..c from the robot's left, rank j = 1..3 outwards), counted from 0:
     centre (x, y) = ((j - 1) c, (1 - i) c), c = 60 mm.

S_B T is fitted (least squares) to the reference points touched with the TCP (board.reference:
their place in {B} and the TCP read with `challenge where`). Every TCP pose of the primitive is
built in {B} (position, heading in the board plane, tool axis along -z_B) and mapped to {S}.
"""

import math
import os

import numpy as np

FILES = 'abc'


# --- configuration -----------------------------------------------------------
def config_path(path=None):
    """The configuration file: `path`, else the installed one, else the source one."""
    if path:
        return path
    try:
        from ament_index_python.packages import get_package_share_directory
        return os.path.join(get_package_share_directory('lite6_challenge'), 'config', 'challenge.yaml')
    except Exception:       # no ROS: the file next to the sources
        here = os.path.dirname(os.path.abspath(__file__))
        return os.path.join(here, '..', 'config', 'challenge.yaml')


def load_config(path=None):
    import yaml
    with open(config_path(path), encoding='utf-8') as f:
        return yaml.safe_load(f)


# --- transforms ----------------------------------------------------------------
def transform(R=None, p=None):
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R
    if p is not None:
        T[:3, 3] = np.asarray(p, dtype=float).reshape(3)
    return T


def tool_down(heading):
    """Rotation of a vertical tool pointing down, its x axis at `heading` (rad) in the plane."""
    c, s = math.cos(heading), math.sin(heading)
    return np.array([[c, s, 0.0],
                     [s, -c, 0.0],
                     [0.0, 0.0, -1.0]])


def tool_transform(cfg):
    """^6 T_TCP: the TCP is tool.length along z6."""
    return transform(p=[0.0, 0.0, float(cfg['tool']['length'])])


# --- board frame (FR-02) -----------------------------------------------------
def fit_frame(model_points, measured_points, level=False):
    """Rigid transform T (Kabsch, least squares) with measured ~= T * model; >= 3 points.

    level: the board plane is taken parallel to the base plane (rotation about z only). Points touched
    by hand give the plane a false tilt of a few tenths of a degree, enough to make the wrist swing
    where a vertical descent crosses q5 = 0."""
    A = np.asarray(model_points, dtype=float)
    B = np.asarray(measured_points, dtype=float)
    if len(A) < 3:
        raise ValueError('the board frame needs at least three reference points')
    ca, cb = A.mean(axis=0), B.mean(axis=0)
    H = (A - ca).T @ (B - cb)
    if level:
        H[2, :] = H[:, 2] = 0.0
        H[2, 2] = 1.0
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    T = transform(R, cb - R @ ca)
    residual = np.linalg.norm((A @ R.T + T[:3, 3]) - B, axis=1)
    return T, residual


class Board:
    """The board frame S_B T and every place the primitive needs: cells and supply places."""

    def __init__(self, cfg):
        b = cfg['board']
        self.cell = float(b['cell'])
        ref = b['reference']
        model = [r['board'] for r in ref.values()]
        measured = [r['base'] for r in ref.values()]
        self.T, self.residual = fit_frame(model, measured, bool(b.get('level', False)))
        self.supply = {name: np.array(xy, dtype=float) for name, xy in b['supply'].items()}
        # named points in {B} (x, y, z): the reference points and the check points of T-01
        self.points = {n: np.array(r['board'], dtype=float) for n, r in ref.items()}
        self.points.update({n: np.array(v, dtype=float) for n, v in b.get('check_points', {}).items()})

    # cells
    @staticmethod
    def parse(name):
        name = name.strip().lower()
        if len(name) != 2 or name[0] not in FILES or name[1] not in '123':
            raise ValueError(f'not a cell: {name!r} (a1 .. c3)')
        return FILES.index(name[0]), int(name[1]) - 1

    @staticmethod
    def cells():
        return [f + str(r + 1) for r in range(3) for f in FILES]

    def centre_b(self, name):
        """Centre of a cell on the surface the marks stand on, in {B} (x, y)."""
        i, j = self.parse(name)
        return np.array([(j - 1) * self.cell, (1 - i) * self.cell])

    def place_b(self, name):
        """(x, y) in {B} of a cell (a1..c3), a supply place (x1..x5, o1..o4) or a named point (r1.., k1..)."""
        name = name.strip().lower()
        if name in self.supply:
            return self.supply[name].copy()
        if name in getattr(self, 'points', {}):
            return self.points[name][:2].copy()
        return self.centre_b(name)

    # board -> base
    def to_base(self, xy, h):
        """Point (x, y) of the board plane at height h above it, in {S}."""
        return (self.T @ np.array([xy[0], xy[1], h, 1.0]))[:3]

    def tcp_pose(self, xy, h, heading, tilt=0.0):
        """S_TCP T: TCP at (x, y, h) in {B}, tool axis along -z_B, x axis at `heading` in {B};
        `tilt` (rad) turns the tool about the board x axis (only the singularity test, T-08 b)."""
        c, s_ = math.cos(tilt), math.sin(tilt)
        Rx = np.array([[1.0, 0.0, 0.0], [0.0, c, -s_], [0.0, s_, c]])
        return self.T @ transform(Rx @ tool_down(heading), [xy[0], xy[1], h])
