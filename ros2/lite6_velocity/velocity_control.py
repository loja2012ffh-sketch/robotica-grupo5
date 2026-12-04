"""Labwork 3 - velocity control of the UFACTORY Lite 6 along a circle, as a ROS 2 node.

THIS IS THE ONLY FILE YOU EDIT IN LABWORK 3.

Implement the following, replacing every ``raise NotImplementedError``:

    Part A - the task
        circle_reference(t, c, r, alpha_dot)      desired pose and velocity at time t

    Part B - the control
        jacobian(q)                               the 6x6 Jacobian of {6} in {0}
        open_loop_step(q, V_d)                    joint velocities, open loop
        closed_loop_step(q, T_d, V_d, kp)         joint velocities, closed loop
        VelocityNode                              the node that moves the arm

    The constants KP, DT, QDOT_MAX and SIGMA_MIN below are chosen by the group
    (Part B and analysis E.2).

Run the node with ``ros2 run lite6_velocity vel_node`` (in Gazebo add
``--ros-args -p use_sim_time:=true``).

``pose_error``, ``rotation_vector``, ``load_circle``, ``JOINT_NAMES``,
``TRAJECTORY_TOPIC`` and ``main`` below are PROVIDED: already implemented, do
not edit them.

Keep the function and class names, arguments and return types exactly as they
are: the instructor's grader uses them by name.

Conventions - those of Labworks 1 and 2:

    * Frame {0} coincides with the ROS frame ``link_base``; frame {6} with
      ``link_eef``.
    * Joint angles in RADIANS, in the controller's convention, as published on
      /joint_states; joint velocities in rad/s.
    * Lengths in METRES, linear velocities in m/s, angular velocities in rad/s,
      time in seconds.

Allowed imports: ``numpy`` and ``math`` for the maths; ``forward_kinematics``
from your own Labwork 1 and ``inverse_kinematics`` and ``select_solution``
from your own Labwork 2 (already imported below); and, for the node,
``rclpy``, ``sensor_msgs``, ``geometry_msgs``, ``std_msgs``,
``trajectory_msgs`` and ``builtin_interfaces`` (already imported below).
Nothing else - no MoveIt, no kinematics library, no URDF parser, no tf.
"""

import math
import os

import numpy as np

from lite6_kinematics.forward_kinematics import forward_kinematics
from lite6_ik.inverse_kinematics import inverse_kinematics, select_solution

try:
    import rclpy
    from builtin_interfaces.msg import Duration
    from geometry_msgs.msg import PoseStamped
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from sensor_msgs.msg import JointState
    from std_msgs.msg import String
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
except ImportError:         # the maths also runs without ROS
    rclpy = None
    Node = object

JOINT_NAMES = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6']
BASE_FRAME = 'link_base'
TRAJECTORY_TOPIC = '/lite6_traj_controller/joint_trajectory'
_R_DOWN = np.diag([1.0, -1.0, -1.0])    # roll pi, pitch 0, yaw 0: tool vertical, pointing down

# --- chosen by the group (Part B, analysis E.2): replace each None ------------
KP = 10.0               # 1/s   gain of the closed loop (KP * DT = 0.2: stable with one period of latency)
DT = 0.02               # s     control period (50 Hz)
QDOT_MAX = 0.8          # rad/s largest joint velocity the node may command (reduced mode: 0.94)
SIGMA_MIN = 0.06        # smallest singular value of J below which the node stops (C1, C2 ~0.12; C3 0.03)


# =============================================================================
# PROVIDED - do not edit
# =============================================================================
def rotation_vector(R) -> np.ndarray:
    """Rotation vector phi(R) = theta * u of a 3x3 rotation matrix.

    u is the unit axis of the rotation and theta in [0, pi] its angle, so the
    result has norm theta; the zero vector for the identity. Expressed in the
    frame in which R is expressed.
    """
    R = np.asarray(R, dtype=float)
    v = 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    s = np.linalg.norm(v)                   # sin(theta)
    c = 0.5 * (np.trace(R) - 1.0)           # cos(theta)
    theta = math.atan2(s, c)
    if s > 1e-6 or (s > 0.0 and c > 0.0):
        return (theta / s) * v
    if c > 0.0:                             # R is the identity
        return v
    M = 0.5 * (R + np.eye(3))               # theta = pi: R = 2 u u^T - I
    i = int(np.argmax(np.diag(M)))
    u = M[:, i] / math.sqrt(M[i, i])
    return math.pi * u


def pose_error(T_c, T_d) -> np.ndarray:
    """Error between a current pose T_c and a desired pose T_d, both (4, 4) in {0}.

    Returns the (6,) array [p_d - p_c ; phi(R_d R_c^T)]: the vector from the
    current to the desired position (m), then the rotation vector (rad) of the
    rotation that takes the current orientation to the desired one, expressed
    in {0}.
    """
    T_c = np.asarray(T_c, dtype=float)
    T_d = np.asarray(T_d, dtype=float)
    e = np.zeros(6)
    e[:3] = T_d[:3, 3] - T_c[:3, 3]
    e[3:] = rotation_vector(T_d[:3, :3] @ T_c[:3, :3].T)
    return e


def load_circle(name):
    """(c, r) of circle ``name`` in config/lw3_circles.yaml: centre (3,) in m, radius in m."""
    import yaml
    try:
        from ament_index_python.packages import get_package_share_directory
        path = os.path.join(get_package_share_directory('lite6_velocity'), 'config', 'lw3_circles.yaml')
    except Exception:       # outside ROS: the source tree
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            'config', 'lw3_circles.yaml')
    with open(path) as f:
        circles = yaml.safe_load(f)['circles']
    if name not in circles:
        raise KeyError(f'circle {name!r} is not in {path}: {sorted(circles)}')
    return np.asarray(circles[name]['center'], dtype=float), float(circles[name]['radius'])


# =============================================================================
# Part A - the task
# =============================================================================
def circle_reference(t, c, r, alpha_dot):
    """Desired pose and velocity of {6} at time t on the circle of Part A.

    Args:
        t:         time since the start of the circle (s).
        c:         (3,) centre of the circle in {0} (m).
        r:         radius (m).
        alpha_dot: angular rate of the point on the circle (rad/s).

    Returns:
        (T_d, V_d): T_d the (4, 4) desired pose of {6} in {0}; V_d the (6,)
        desired velocity [v; w] in {0}: v (m/s) the linear velocity of the
        origin of {6}, w (rad/s) its angular velocity.
    """
    c = np.asarray(c, dtype=float).reshape(3)
    alpha = alpha_dot * t
    ca, sa = math.cos(alpha), math.sin(alpha)
    T_d = np.eye(4)
    T_d[:3, :3] = _R_DOWN                       # roll pi, pitch 0, yaw 0
    T_d[:3, 3] = c + r * np.array([ca, sa, 0.0])
    V_d = np.zeros(6)                           # constant orientation: w = 0
    V_d[:3] = r * alpha_dot * np.array([-sa, ca, 0.0])
    return T_d, V_d


# =============================================================================
# Part B - the control
# =============================================================================
def jacobian(q) -> np.ndarray:
    """The Jacobian J(q) of {6}, expressed in {0}.

    Args:
        q: six joint angles (rad), order joint1..joint6.

    Returns:
        (6, 6) array J such that, for the joint velocities dq (rad/s),
        [v; w] = J(q) @ dq, where v (rows 0-2) is the linear velocity (m/s) of
        the origin of {6} and w (rows 3-5) its angular velocity (rad/s), both
        expressed in {0}. How J is obtained is the group's choice.
    """
    # Geometric Jacobian from the frames of the forward kinematics: every joint is
    # revolute about z_i, so column i is [z_i x (p_6 - o_i); z_i], all in {0}.
    frames = forward_kinematics(np.asarray(q, dtype=float).reshape(6), all_frames=True)
    p_e = frames[6][:3, 3]
    J = np.zeros((6, 6))
    for i in range(6):
        z_i = frames[i + 1][:3, 2]
        o_i = frames[i + 1][:3, 3]
        J[:3, i] = np.cross(z_i, p_e - o_i)
        J[3:, i] = z_i
    return J


def open_loop_step(q, V_d) -> np.ndarray:
    """Joint velocities of the open-loop law of Part B.

    Args:
        q:   six joint angles (rad), the current configuration.
        V_d: (6,) desired velocity [v; w] in {0} (m/s, rad/s).

    Returns:
        (6,) joint velocities (rad/s).
    """
    return np.linalg.solve(jacobian(q), np.asarray(V_d, dtype=float).reshape(6))


def closed_loop_step(q, T_d, V_d, kp) -> np.ndarray:
    """Joint velocities of the closed-loop law of Part B.

    Args:
        q:   six joint angles (rad), the current configuration.
        T_d: (4, 4) desired pose of {6} in {0}.
        V_d: (6,) desired velocity [v; w] in {0} (m/s, rad/s).
        kp:  gain (1/s).

    Returns:
        (6,) joint velocities (rad/s). The error is pose_error(), which is
        provided.
    """
    q = np.asarray(q, dtype=float).reshape(6)
    e = pose_error(forward_kinematics(q), T_d)
    return np.linalg.solve(jacobian(q), np.asarray(V_d, dtype=float).reshape(6) + kp * e)


# =============================================================================
# Part B - the node
# =============================================================================
class VelocityNode(Node):
    """Moves the end-effector along a circle by velocity control.

    ROS parameters (name, default):
        circle      'C1'        a circle of config/lw3_circles.yaml (load_circle())
        center      [0, 0, 0]   centre (m) of a circle of the group's own; used,
        radius      0.0         with radius (m), when radius > 0
        alpha_dot   pi/2        rad/s
        law         'closed'    'open' or 'closed'
        kp          KP          1/s
        dt          DT          s, the control period
        laps        3
        qdot_max    QDOT_MAX    rad/s
        sigma_min   SIGMA_MIN
        start_time  5.0         s, duration of the motion to the start of the circle
        cmd_state   False       robot only: integrate from the last commanded angles
                                (/joint_states arrives at ~10 Hz on the real arm)
        delay       0.0         s, robot only (with cmd_state): age of the measured
                                angles; the closed-loop error uses T_d(t - delay)

    Subscribes   /joint_states         sensor_msgs/JointState (joints picked by name)
    Publishes    TRAJECTORY_TOPIC      trajectory_msgs/JointTrajectory
                 /lite6_vel/reference  geometry_msgs/PoseStamped, frame BASE_FRAME
                 /lite6_vel/status     std_msgs/String, durability TRANSIENT_LOCAL

    Behaviour, with every time taken from the node's clock:
        1. When the first joint angles are received, it selects, with the
           group's Labwork 2 functions, the solution for the start of the
           circle (t = 0) nearest to the current angles, sends it as a
           trajectory of one point reached in start_time, and publishes the
           status 'moving_to_start'. With no executable solution it publishes
           'unreachable' and does nothing more.
        2. Once start_time has elapsed and every joint is within 1e-2 rad of
           that solution, it publishes 'running'; t = 0 is that instant.
        3. Every dt seconds, with q the latest angles received on
           /joint_states: it publishes T_d(t) on /lite6_vel/reference;
           if the smallest singular value of jacobian(q) is below sigma_min it
           publishes 'singular' and stops; it computes the joint velocities
           dq with the law chosen; if any |dq_i| exceeds qdot_max it publishes
           'too_fast' and stops; otherwise it sends q + dt * dq as a trajectory
           of one point reached in dt.
        4. After laps full turns of the circle it publishes 'done' and stops.
    Stopping means sending nothing more: the controller holds the last target.
    """

    def __init__(self):
        super().__init__('vel_node')
        self.declare_parameter('circle', 'C1')
        self.declare_parameter('center', [0.0, 0.0, 0.0])
        self.declare_parameter('radius', 0.0)
        self.declare_parameter('alpha_dot', math.pi / 2)
        self.declare_parameter('law', 'closed')
        self.declare_parameter('kp', KP)
        self.declare_parameter('dt', DT)
        self.declare_parameter('laps', 3)
        self.declare_parameter('qdot_max', QDOT_MAX)
        self.declare_parameter('sigma_min', SIGMA_MIN)
        self.declare_parameter('start_time', 5.0)
        self.declare_parameter('cmd_state', False)
        self.declare_parameter('delay', 0.0)

        p = lambda name: self.get_parameter(name).value     # noqa: E731
        radius = float(p('radius'))
        if radius > 0.0:
            self.c, self.r = np.asarray(p('center'), dtype=float).reshape(3), radius
        else:
            self.c, self.r = load_circle(p('circle'))
        self.alpha_dot = float(p('alpha_dot'))
        self.law = str(p('law'))
        if self.law not in ('open', 'closed'):
            raise ValueError(f"law must be 'open' or 'closed', not {self.law!r}")
        self.kp = float(p('kp'))
        self.dt = float(p('dt'))
        self.laps = int(p('laps'))
        self.qdot_max = float(p('qdot_max'))
        self.sigma_min = float(p('sigma_min'))
        self.start_time = float(p('start_time'))
        # Real robot with slow /joint_states (default report_type, ~10 Hz): integrate from
        # the last commanded angles instead of the stale measured ones; closed loop keeps
        # the pose error from the measured angles.
        self.cmd_state = bool(p('cmd_state'))
        self.q_cmd = None
        # Age (s) of the measured angles on the real robot: the closed-loop error compares
        # them with the reference of that instant, T_d(t - delay), not with T_d(t).
        self.delay = float(p('delay'))
        self.duration = self.laps * 2.0 * math.pi / abs(self.alpha_dot)

        self.q = None                   # latest joint angles, order JOINT_NAMES
        self.q_start = None             # solution of the start of the circle
        self.state = 'waiting'
        self.t_sent_start = None        # node time when the move to the start was sent
        self.t0 = None                  # node time of t = 0 on the circle

        self.traj_pub = self.create_publisher(JointTrajectory, TRAJECTORY_TOPIC, 10)
        self.ref_pub = self.create_publisher(PoseStamped, '/lite6_vel/reference', 10)
        self.status_pub = self.create_publisher(
            String, '/lite6_vel/status',
            QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_subscription(JointState, '/joint_states', self.on_joint_state, 50)
        self.timer = self.create_timer(self.dt, self.on_timer)
        self.get_logger().info(
            f'vel_node: centre {np.round(self.c, 3).tolist()} m, radius {self.r} m, law {self.law}, '
            f'kp {self.kp}, dt {self.dt}, laps {self.laps}, qdot_max {self.qdot_max}, '
            f'sigma_min {self.sigma_min}')

    # --- helpers -------------------------------------------------------------
    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def set_state(self, state, detail=''):
        self.state = state
        self.status_pub.publish(String(data=state))
        self.get_logger().info(f'{state} {detail}'.strip())

    def send(self, q_target, duration):
        """One-point trajectory to q_target, reached `duration` seconds after it is received.

        Positions only: the trajectory controller rejects a trajectory that ends with a
        non-zero velocity (allow_nonzero_velocity_at_trajectory_end is false by default).
        """
        point = JointTrajectoryPoint()
        point.positions = [float(v) for v in q_target]
        sec = int(duration)
        point.time_from_start = Duration(sec=sec, nanosec=int(round((duration - sec) * 1e9)))
        msg = JointTrajectory()
        msg.joint_names = list(JOINT_NAMES)
        msg.points = [point]
        self.traj_pub.publish(msg)

    def publish_reference(self, T_d):
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = BASE_FRAME
        x, y, z, w = _quaternion(T_d[:3, :3])
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = (float(v) for v in T_d[:3, 3])
        msg.pose.orientation.x, msg.pose.orientation.y = float(x), float(y)
        msg.pose.orientation.z, msg.pose.orientation.w = float(z), float(w)
        self.ref_pub.publish(msg)

    # --- callbacks -----------------------------------------------------------
    def on_joint_state(self, msg):
        index = {name: k for k, name in enumerate(msg.name)}
        if not all(n in index for n in JOINT_NAMES) or len(msg.position) < len(msg.name):
            return
        self.q = np.array([msg.position[index[n]] for n in JOINT_NAMES], dtype=float)
        # Wait until the trajectory controller has subscribed: a trajectory published
        # before discovery is lost and the arm would never move to the start.
        if self.state == 'waiting' and self.traj_pub.get_subscription_count() > 0:
            self.go_to_start()

    def go_to_start(self):
        """Step 1: the solution for t = 0 nearest to the current angles."""
        T_start, _ = circle_reference(0.0, self.c, self.r, self.alpha_dot)
        self.q_start = select_solution(inverse_kinematics(T_start), self.q)
        if self.q_start is None:
            self.set_state('unreachable', 'no executable solution for the start of the circle')
            return
        self.send(self.q_start, self.start_time)
        self.t_sent_start = self.now()
        self.set_state('moving_to_start', f'q = {np.round(self.q_start, 3).tolist()}')

    def on_timer(self):
        if self.q is None:
            return
        if self.state == 'moving_to_start':
            # Step 2: start time elapsed and every joint within 1e-2 rad of the start.
            elapsed = self.now() - self.t_sent_start
            if elapsed >= self.start_time and np.abs(self.q - self.q_start).max() < 1e-2:
                self.t0 = self.now()
                self.q_cmd = self.q_start.copy()
                self.set_state('running')
            elif elapsed >= self.start_time + 2.0:
                # not there 2 s after the deadline: the trajectory was lost, send it again
                self.send(self.q_start, self.start_time)
                self.t_sent_start = self.now()
                self.get_logger().warn('start not reached: trajectory to the start sent again')
                return
            else:
                return
        if self.state != 'running':
            return                      # waiting, done or stopped: send nothing

        t = self.now() - self.t0
        if t >= self.duration:          # Step 4
            self.set_state('done', f'{self.laps} laps in {t:.2f} s')
            return
        # Step 3.
        q = self.q_cmd.copy() if self.cmd_state else self.q.copy()
        T_d, V_d = circle_reference(t, self.c, self.r, self.alpha_dot)
        self.publish_reference(T_d)
        sigma = float(np.linalg.svd(jacobian(q), compute_uv=False)[-1])
        if sigma < self.sigma_min:
            self.set_state('singular', f'sigma_min(J) = {sigma:.4f} < {self.sigma_min} at t = {t:.2f} s')
            return
        if self.law == 'open':
            dq = open_loop_step(q, V_d)
        else:
            if self.cmd_state:
                T_m, _ = circle_reference(max(t - self.delay, 0.0), self.c, self.r, self.alpha_dot)
                e = pose_error(forward_kinematics(self.q), T_m)
                dq = np.linalg.solve(jacobian(q), V_d + self.kp * e)
            else:
                dq = closed_loop_step(q, T_d, V_d, self.kp)
        if np.abs(dq).max() > self.qdot_max:
            i = int(np.argmax(np.abs(dq)))
            self.set_state('too_fast', f'|qdot{i + 1}| = {abs(dq[i]):.3f} > {self.qdot_max} rad/s '
                                       f'at t = {t:.2f} s')
            return
        self.q_cmd = q + self.dt * dq
        self.send(self.q_cmd, self.dt)


def _quaternion(R):
    """Unit quaternion (x, y, z, w) of a rotation matrix, w >= 0."""
    t = R[0, 0] + R[1, 1] + R[2, 2]
    if t > 0.0:
        s = 2.0 * math.sqrt(t + 1.0)
        w, x, y, z = s / 4.0, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w, x, y, z = (R[2, 1] - R[1, 2]) / s, s / 4.0, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w, x, y, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, s / 4.0, (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, s / 4.0
    q = np.array([x, y, z, w]) / math.sqrt(x * x + y * y + z * z + w * w)
    return q if q[3] >= 0.0 else -q


def main(args=None):
    """PROVIDED. Entry point of ``ros2 run lite6_velocity vel_node``."""
    if rclpy is None:
        raise RuntimeError('ROS 2 (rclpy) is not available')
    rclpy.init(args=args)
    node = VelocityNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
