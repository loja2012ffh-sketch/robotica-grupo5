"""Geometry of the challenge: configuration, tool frame and board frame (FR-02).

Frames
------
{S}  link_base of the robot (the frame of the forward kinematics, {0}).
{6}  flange, the last frame of forward_kinematics().
{T}  TCP: {6} translated by tool.length along z6 (tip of the closed gripper).
{B}  board: origin at the centre of the playing area, on the playing surface;
     x from White's side to Black's side, y towards the a-file, z up.
     Square (file i, rank j), counted from 0: centre (x, y) = ((j - 3.5) s, (3.5 - i) s).

Every TCP pose used by the primitives is built in {B} (position and heading in
the board plane, tool axis along -z_B) and mapped to {S} with S_B T.
"""

import math
import os

import numpy as np

FILES = 'abcdefgh'

# Corners of the 240 mm playing area in {B}, for the touched reference points.
CORNERS = {'a1': (-1.0, 1.0), 'h1': (-1.0, -1.0), 'a8': (1.0, 1.0), 'h8': (1.0, -1.0)}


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
def fit_frame(model_points, measured_points):
    """Rigid transform T (Kabsch, least squares) with measured ~= T * model; >= 3 points."""
    A = np.asarray(model_points, dtype=float)
    B = np.asarray(measured_points, dtype=float)
    if len(A) < 3:
        raise ValueError('the board frame needs at least three reference points')
    ca, cb = A.mean(axis=0), B.mean(axis=0)
    H = (A - ca).T @ (B - cb)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    T = transform(R, cb - R @ ca)
    residual = np.linalg.norm((A @ R.T + T[:3, 3]) - B, axis=1)
    return T, residual


class Board:
    """The board frame S_B T and every pose the primitives need, in {S}."""

    def __init__(self, cfg):
        b = cfg['board']
        self.square = float(b['square'])
        half = 4.0 * self.square
        names = list(b['touch_points'])
        model = [[CORNERS[n][0] * half, CORNERS[n][1] * half, 0.0] for n in names]
        measured = [b['touch_points'][n] for n in names]
        self.T, self.residual = fit_frame(model, measured)
        self.reserve = {c: [np.array(p, dtype=float) for p in v] for c, v in b['reserve'].items()}
        self.bin = np.array(b['bin'], dtype=float)
        self.bin_pitch = float(b.get('bin_pitch', 0.03))
        self.bin_columns = int(b.get('bin_columns', 5))

    def bin_slot(self, k):
        """Place of the k-th captured piece in the bin (board frame x, y)."""
        return self.bin + self.bin_pitch * np.array([k % self.bin_columns, k // self.bin_columns])

    # squares
    @staticmethod
    def parse(name):
        name = name.strip().lower()
        if len(name) != 2 or name[0] not in FILES or name[1] not in '12345678':
            raise ValueError(f'not a square: {name!r}')
        return FILES.index(name[0]), int(name[1]) - 1

    @staticmethod
    def is_dark(name):
        i, j = Board.parse(name)
        return (i + j) % 2 == 0

    def centre_b(self, name):
        """Centre of a square on the playing surface, in {B} (x, y)."""
        i, j = self.parse(name)
        return np.array([(j - 3.5) * self.square, (3.5 - i) * self.square])

    # board -> base
    def to_base(self, xy, h):
        """Point (x, y) of the board plane at height h above it, in {S}."""
        return (self.T @ np.array([xy[0], xy[1], h, 1.0]))[:3]

    def tcp_pose(self, xy, h, heading):
        """S_TCP T: TCP at (x, y, h) in {B}, tool axis along -z_B, x axis at `heading` in {B}."""
        return self.T @ transform(tool_down(heading), [xy[0], xy[1], h])

    def dark_squares(self):
        return [f + str(r + 1) for r in range(8) for f in FILES if self.is_dark(f + str(r + 1))]
