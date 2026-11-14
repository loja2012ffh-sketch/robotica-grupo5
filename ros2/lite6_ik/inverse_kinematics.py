"""Labwork 2 - algebraic inverse kinematics of the UFACTORY Lite 6, as a ROS 2 node.

THIS IS THE ONLY FILE YOU EDIT IN LABWORK 2.

Implement the following, replacing every ``raise NotImplementedError``:

    Part B - the maths (no ROS needed)
        inverse_kinematics(T_d)                    every distinct solution for a pose
        select_solution(solutions, q_current)      the solution that is executed

    Part B - the node
        IkNode                                     reads a desired pose, publishes
                                                   the selected joint angles

Run the node with ``ros2 run lite6_ik ik_node``.

``transform_from_pose``, ``JOINT_LIMITS``, the constants ``TOL_SAME`` and
``TOL_WRIST`` and ``main`` below are PROVIDED: already implemented, do not edit
them.

Keep the function and class names, arguments and return types exactly as they
are: the checker node (``ik_check``), the study program (``ik_study``), the
tests in ``test/`` and the instructor's grader all use them by name.

Conventions - those of Labwork 1:

    * Frame {0} coincides with the ROS frame ``link_base``; frame {6} with
      ``link_eef``. The desired pose T_d is the pose of {6} in {0}.
    * Joint angles in RADIANS, in the controller's convention, as published on
      /joint_states (q = 0 is the controller's zero configuration).
    * Lengths in METRES.

Allowed imports: ``numpy`` and ``math`` for the maths, ``forward_kinematics``
from your own ``lite6_kinematics.forward_kinematics`` (already imported below),
and ``rclpy``, ``sensor_msgs`` and ``geometry_msgs`` for the node (already
imported below). Nothing else - no MoveIt, no kinematics library, no URDF
parser, no tf. ``test/test_inverse_kinematics.py`` checks the imports.
"""

import math

import numpy as np

from lite6_kinematics.forward_kinematics import forward_kinematics

try:
    import rclpy
    from geometry_msgs.msg import PoseStamped
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from sensor_msgs.msg import JointState
except ImportError:         # the maths and its unit tests also run without ROS
    rclpy = None
    Node = object

JOINT_NAMES = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6']
BASE_FRAME = 'link_base'

# -----------------------------------------------------------------------------
# Part A - the algebraic solution, from the modified DH table of Labwork 1
# (a2 = 0.200, a3 = 0.087, d1 = 0.2433, d4 = 0.2276, d6 = 0.0615 m;
#  theta2 = q2 - 90 deg, theta3 = q3 - 90 deg, the other offsets zero).
#
# 1. Wrist centre. The axes of joints 4, 5 and 6 meet at the wrist centre W,
#    and the origin of {6} is d6 from W along z6:   W = p_d - d6 * R_d[:, 2].
# 2. q1. With d2 = d3 = 0, W lies in the vertical plane through z0 that turns
#    with q1:  q1 = atan2(Wy, Wx)  or  atan2(Wy, Wx) + pi  (shoulder front/back).
#    In that plane  r = cos(q1) Wx + sin(q1) Wy  (signed),  s = Wz - d1.
# 3. q3. From the product of the transforms {1}..{4}:
#        r = X c2 - Y s2,   s = -X s2 - Y c2,
#        X = a2 + a3 c3 + d4 s3,   Y = d4 c3 - a3 s3     (ci, si of theta_i)
#    so r^2 + s^2 = a2^2 + a3^2 + d4^2 + 2 a2 (a3 c3 + d4 s3), and with
#    L = sqrt(a3^2 + d4^2), phi = atan2(d4, a3):
#        cos(theta3 - phi) = K / L,  K = (r^2 + s^2 - a2^2 - a3^2 - d4^2) / (2 a2)
#        theta3 = phi +- acos(K / L)                         (elbow up / down)
#    Reach (Part A.3): T_d is reachable iff |K / L| <= 1 (with a rounding tolerance).
# 4. q2. With X and Y known, the linear system in (c2, s2) gives
#        theta2 = atan2(-Y r - X s, X r - Y s).
# 5. Wrist. R_36 = R_03^T R_d. With alpha3 = 90, alpha4 = 90, alpha5 = -90:
#        Rx(90)^T R_36 = Rz(theta4) Ry(-theta5) Rz(theta6),
#    ZYZ Euler angles (a, b, c) with q4 = a, q5 = -b, q6 = c:
#        b = +-atan2(sqrt(M02^2 + M12^2), M22)                (wrist / flipped wrist)
#        a = atan2(M12 / sin b, M02 / sin b),  c = atan2(M21 / sin b, -M20 / sin b)
#    Singularity (Part A.4): sin b ~ 0 (axes 4 and 6 aligned, q5 = 0) fixes only
#    q4 + q6 = atan2(M10, M00); by convention q4 = 0. Axes opposed (q5 = pi):
#    q4 = 0, q6 = -atan2(-M10, -M00).
# At most 2 (shoulder) x 2 (elbow) x 2 (wrist) = 8 solutions (Part A.2); 7 when
# one arm configuration has its wrist singular.
# -----------------------------------------------------------------------------
_D1, _A2, _A3, _D4, _D6 = 0.2433, 0.200, 0.087, 0.2276, 0.0615
_L = math.hypot(_A3, _D4)           # distance from axis 3 to the wrist centre
_PHI = math.atan2(_D4, _A3)
_REACH_TOL = 1e-9                   # relative tolerance on |K / L| <= 1 (stretched/folded arm)


def _wrap(angle):
    """Angle in (-pi, pi]."""
    a = math.fmod(angle + math.pi, 2.0 * math.pi)
    if a <= 0.0:
        a += 2.0 * math.pi
    return a - math.pi


def _same(q_a, q_b):
    """Same solution: no angle differs by more than TOL_SAME, modulo 2 pi."""
    return all(abs(_wrap(a - b)) <= TOL_SAME for a, b in zip(q_a, q_b))


def _arm_solutions(T_d):
    """(q1, q2, q3) that put the wrist centre in place: up to 4 arm configurations."""
    p, R = T_d[:3, 3], T_d[:3, :3]
    W = p - _D6 * R[:, 2]
    s = W[2] - _D1
    base = math.atan2(W[1], W[0])
    arms = []
    for q1 in (base, base + math.pi):                          # shoulder front / back
        r = math.cos(q1) * W[0] + math.sin(q1) * W[1]
        K = (r * r + s * s - _A2 * _A2 - _A3 * _A3 - _D4 * _D4) / (2.0 * _A2)
        ratio = K / _L
        if abs(ratio) > 1.0 + _REACH_TOL:
            return []                                          # out of reach
        delta = math.acos(max(-1.0, min(1.0, ratio)))
        for th3 in (_PHI + delta, _PHI - delta):               # elbow up / down
            c3, s3 = math.cos(th3), math.sin(th3)
            X = _A2 + _A3 * c3 + _D4 * s3
            Y = _D4 * c3 - _A3 * s3
            th2 = math.atan2(-Y * r - X * s, X * r - Y * s)
            arms.append((q1, th2 + math.pi / 2.0, th3 + math.pi / 2.0))
    return arms


def _wrist_solutions(T_d, q1, q2, q3):
    """(q4, q5, q6) for one arm configuration: 2 solutions, or 1 if the wrist is singular."""
    R03 = forward_kinematics([q1, q2, q3, 0.0, 0.0, 0.0], all_frames=True)[3][:3, :3]
    R36 = R03.T @ T_d[:3, :3]
    M = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]]) @ R36   # Rx(90)^T R36
    sb = math.hypot(M[0, 2], M[1, 2])
    b = math.atan2(sb, M[2, 2])                 # angle between the axes of joints 4 and 6
    if b < TOL_WRIST:                           # aligned: q5 = 0, only q4 + q6 is fixed
        return [(0.0, 0.0, math.atan2(M[1, 0], M[0, 0]))]
    if b > math.pi - TOL_WRIST:                 # opposed: q5 = pi (outside joint 5's range)
        return [(0.0, math.pi, -math.atan2(-M[1, 0], -M[0, 0]))]
    sols = []
    for sign in (1.0, -1.0):                    # wrist / flipped wrist
        bb = sign * b
        sbb = math.sin(bb)
        a = math.atan2(M[1, 2] / sbb, M[0, 2] / sbb)
        c = math.atan2(M[2, 1] / sbb, -M[2, 0] / sbb)
        sols.append((a, -bb, c))
    return sols


# =============================================================================
# Part B - the maths
# =============================================================================
def inverse_kinematics(T_d) -> list:
    """Every distinct joint vector that puts the end-effector at T_d.

    The solution is closed-form, from the expressions of Part A: no iterative
    or optimisation method.

    Args:
        T_d: (4, 4) desired pose of {6} in {0}; translation in metres.

    Returns:
        A list of (6,) float arrays, joint angles in radians, order
        joint1..joint6, one array per distinct solution (in any order). The
        empty list if T_d is out of the robot's reach.

    Conventions of Part A:
        * every angle is in (-pi, pi]; the joint ranges JOINT_LIMITS are NOT
          applied here: a solution outside them is still returned;
        * two solutions in which no angle differs by more than TOL_SAME
          (angles compared modulo 2 pi) are the same solution: only one of
          them is returned;
        * if the angle between the axes of joints 4 and 6 is smaller than
          TOL_WRIST, those axes are aligned and every solution returned has
          q4 = 0.
    """
    T_d = np.asarray(T_d, dtype=float)
    solutions = []
    for q1, q2, q3 in _arm_solutions(T_d):
        for q4, q5, q6 in _wrist_solutions(T_d, q1, q2, q3):
            q = np.array([_wrap(v) for v in (q1, q2, q3, q4, q5, q6)])
            if not any(_same(q, other) for other in solutions):
                solutions.append(q)
    return solutions


def select_solution(solutions, q_current):
    """The solution that is executed, chosen among `solutions`.

    Args:
        solutions: list of (6,) joint vectors (rad), as inverse_kinematics()
                   returns them. Their angles may be any real numbers: this
                   function must not assume they are in (-pi, pi].
        q_current: six joint angles (rad), the current configuration of the arm.

    Returns:
        A (6,) float array, the selected joint vector, or None if no solution
        is executable (no solutions at all, or all discarded). The inputs are
        not modified.

    The rule is the one of Part A: in each solution, every angle q_i is
    replaced by the value q_i + 2 pi k (k an integer) that lies inside the
    range of joint i (JOINT_LIMITS) and is closest to q_current[i]; a solution
    for which no such value exists is discarded. Among the solutions that
    remain, the one at the smallest euclidean distance from q_current is
    selected, and the returned vector is that solution with the replaced angles.
    """
    q_current = np.asarray(q_current, dtype=float).reshape(6)
    best, best_dist = None, math.inf
    for sol in solutions:
        candidate = np.empty(6)
        for i, (qi, qa) in enumerate(zip(np.asarray(sol, dtype=float).reshape(6), q_current)):
            lower, upper = JOINT_LIMITS[i]
            k_lo = math.ceil((lower - qi) / (2.0 * math.pi))
            k_hi = math.floor((upper - qi) / (2.0 * math.pi))
            if k_lo > k_hi:
                break                                       # no q_i + 2 pi k in the range
            k = min(max(round((qa - qi) / (2.0 * math.pi)), k_lo), k_hi)
            candidate[i] = qi + 2.0 * math.pi * k
        else:
            dist = float(np.linalg.norm(candidate - q_current))
            if dist < best_dist:
                best, best_dist = candidate, dist
    return best


# =============================================================================
# Part B - the node
# =============================================================================
class IkNode(Node):
    """Solves the inverse kinematics of every desired pose it receives.

    Subscribes   target_topic         geometry_msgs/PoseStamped  (/lite6_ik/target)
                 joint_states_topic   sensor_msgs/JointState     (/joint_states)
    Publishes    solution_topic       sensor_msgs/JointState     (/lite6_ik/solution)

    The target is the pose of link_eef in link_base (header.frame_id is
    BASE_FRAME). For each target received, the node computes the solutions and
    selects one from the latest joint angles received. If there is a selected
    solution it publishes a JointState:
        name             JOINT_NAMES
        position         the selected solution, in the order of JOINT_NAMES
        header.stamp     the stamp of the TARGET it answers (copy it:
                         ik_check matches the solution to the target by it)
    Otherwise it publishes nothing and logs why:
        unreachable      the pose has no solution at all
        out_of_range     it has solutions, but all of them were discarded

    The topic names are constructor arguments so that the tests can run the
    node on private topics: use them, do not write the names again.
    """

    def __init__(self, target_topic='/lite6_ik/target', joint_states_topic='/joint_states',
                 solution_topic='/lite6_ik/solution'):
        super().__init__('ik_node')
        self.q = None                   # latest joint angles, order JOINT_NAMES
        self.pub = self.create_publisher(JointState, solution_topic, 10)
        self.sub_state = self.create_subscription(
            JointState, joint_states_topic, self.on_joint_state, 10)
        self.sub_target = self.create_subscription(
            PoseStamped, target_topic, self.on_target, 10)

    def on_joint_state(self, msg):
        """Called for every JointState: keep the latest joint angles."""
        index = {name: k for k, name in enumerate(msg.name)}
        if not all(n in index for n in JOINT_NAMES) or len(msg.position) < len(msg.name):
            return                      # not a state of our arm: ignore it
        self.q = np.array([msg.position[index[n]] for n in JOINT_NAMES], dtype=float)

    def on_target(self, msg):
        """Called for every desired pose: solve it and publish the solution."""
        if self.q is None:
            self.get_logger().warn('target received before any joint state: ignored')
            return
        solutions = inverse_kinematics(transform_from_pose(msg))
        if not solutions:
            self.get_logger().info('unreachable')
            return
        q = select_solution(solutions, self.q)
        if q is None:
            self.get_logger().info(f'out_of_range ({len(solutions)} solutions, all discarded)')
            return

        out = JointState()
        out.header.stamp = msg.header.stamp
        out.name = list(JOINT_NAMES)
        out.position = [float(v) for v in q]
        self.pub.publish(out)
        self.get_logger().info(f'{len(solutions)} solutions; published the closest')


# =============================================================================
# PROVIDED - DO NOT EDIT. Already implemented; nothing below is yours to change.
# =============================================================================
TOL_SAME = 1e-6     # rad - two solutions closer than this in every angle are the same
TOL_WRIST = 1e-6    # rad - angle between the axes of joints 4 and 6 below which they are aligned

# Joint ranges (rad) of the xarm_description model of the Lite 6, one row per
# joint, [lower, upper].
JOINT_LIMITS = np.array([
    [-math.pi * 0.99, math.pi * 0.99],
    [-2.61799, 2.61799],
    [-0.061087, math.pi * 0.99],
    [-math.pi * 0.99, math.pi * 0.99],
    [-2.1642, 2.1642],
    [-math.pi * 0.99, math.pi * 0.99],
])


def transform_from_pose(msg) -> np.ndarray:
    """(4, 4) transform of a geometry_msgs/PoseStamped.

    The quaternion is normalised first, so a slightly off unit quaternion still
    gives a rotation matrix.
    """
    p, o = msg.pose.position, msg.pose.orientation
    n = math.sqrt(o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w)
    x, y, z, w = o.x / n, o.y / n, o.z / n, o.w / n
    T = np.eye(4)
    T[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    T[:3, 3] = (p.x, p.y, p.z)
    return T


def main(args=None):
    """Entry point of ``ros2 run lite6_ik ik_node``."""
    if rclpy is None:
        raise SystemExit('ROS 2 is not available here: run this inside the container.')
    rclpy.init(args=args)
    node = None
    status = 0
    try:
        node = IkNode()
        node.get_logger().info('ik_node running: desired poses in, joint angles out')
        rclpy.spin(node)
    except NotImplementedError as e:
        print(f'\n{e}\nImplement it in lite6_ik/inverse_kinematics.py first.')
        status = 1
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return status


if __name__ == '__main__':
    raise SystemExit(main())
