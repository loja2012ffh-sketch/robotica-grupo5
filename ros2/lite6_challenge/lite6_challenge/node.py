"""Challenge node (tic-tac-toe): runs one command on the arm (simulation or robot) and exits.

    ros2 run lite6_challenge challenge home              # FR-01: (robot: safe session) and home
    ros2 run lite6_challenge challenge session           # FR-01 on the robot: the safe session only
    ros2 run lite6_challenge challenge place x1 b2       # P1: the mark on supply place x1 onto b2
    ros2 run lite6_challenge challenge game new O [--empty x2,o3]   # the robot plays O (FR-05, FR-06)
    ros2 run lite6_challenge challenge game show
    ros2 run lite6_challenge challenge game opponent b2  # validate and record the opponent's mark
    ros2 run lite6_challenge challenge game robot [b2]   # the robot plays (its own choice if no cell)
    ros2 run lite6_challenge challenge game turn b2      # T-06: opponent's b2, then the robot's reply,
                                                         # timed from the input to home (PR-06)
    ros2 run lite6_challenge challenge gripper close     # or open, or stop (robot: motor off)
    ros2 run lite6_challenge challenge singular          # T-08 b: a motion towards the wrist alignment,
                                                         # stopped before mu_min (FR-07), then home
    ros2 run lite6_challenge challenge goto b2 0.030     # TCP 30 mm above b2 (or x1, or X,Y in {B}), stays
    ros2 run lite6_challenge challenge enable            # FR-08: re-enable after a stop (nothing moves before)
    ros2 run lite6_challenge challenge putdown x2        # after a stop in flight: put the held mark down there
    ros2 run lite6_challenge challenge where             # TCP now, in link_base and in the board frame
                                                         # (to read the touched points of FR-02)
    ros2 run lite6_challenge challenge where k1          # T-01: error of the TCP now against point k1
    ros2 run lite6_challenge challenge touch k1          # T-01: the system touches k1 and reports the error
Parameters (--ros-args -p name:=value):
    config    path of the configuration file (default: the installed challenge.yaml)
    dry_run   true: plan, check and log, but send nothing to the arm
    log_dir   where the logs go (default ~/shared/challenge/registos)

On the robot (session.real: true) every command that moves opens the safe session first
(ufactory.py, FR-01) and the gripper is the Lite 6 gripper of the xarm_api driver.

Stop (FR-08): Ctrl+C, or from another terminal
    ros2 topic pub --once /challenge/stop std_msgs/msg/Empty {}
holds the arm where it is, ends the command and latches the stop (config stop.file; on the robot also
set_state(4)): every command that moves is refused until  challenge enable.

The plan is checked before anything moves (motion.plan_segments: reach, joint ranges,
joint speed, singular values) and is sent as one JointTrajectory sampled every dt,
so the controller follows it without waiting for /joint_states. Every command is
logged: the planned samples, the measured joint angles, and one line in moves.csv.
"""

import math
import os
import sys
import time

import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Empty
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from .geometry import Board, config_path, load_config
from .motion import (Plan, Segment, home_in_board, home_q, place_steps, plan_goto, plan_segments,
                     plan_steps, singular_test_segments, tcp_from_q)
from .rules import Game
from .ufactory import SessionError, UFactory

JOINT_NAMES = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6']
TRAJECTORY_TOPIC = '/lite6_traj_controller/joint_trajectory'
AT_GOAL = 0.01          # rad, every joint this close to the last sample: the motion is over
SETTLE = 1.0            # s, the last point is held this long at the end of every trajectory


def _duration(t):
    sec = int(t)
    return Duration(sec=sec, nanosec=int(round((t - sec) * 1e9)))


class ChallengeNode(Node):
    def __init__(self):
        super().__init__('lite6_challenge')
        self.declare_parameter('config', '')
        self.declare_parameter('dry_run', False)
        self.declare_parameter('log_dir', os.path.expanduser('~/shared/challenge/registos'))
        self.cfg_file = config_path(self.get_parameter('config').value or None)
        self.cfg = load_config(self.cfg_file)
        self.board = Board(self.cfg)
        self.dry_run = bool(self.get_parameter('dry_run').value)
        self.log_dir = self.get_parameter('log_dir').value
        os.makedirs(self.log_dir, exist_ok=True)

        self.q = None
        self.stopped = False
        self.t_stop = None              # node clock when the stop arrived (FR-08: stop time)
        self.stop_file = os.path.expanduser(self.cfg['stop']['file'])
        self.t_start_wall = None        # wall time when the logged motion started
        self.recording = None           # list of (t, q, finger, effort) while a motion runs
        self.t0 = 0.0
        self.traj_pub = self.create_publisher(JointTrajectory, TRAJECTORY_TOPIC, 10)
        self.gripper_pub = self.create_publisher(JointTrajectory, self.cfg['gripper']['topic'], 10)
        self.finger = None
        self.create_subscription(JointState, '/joint_states', self.on_joint_state, 50)
        self.create_subscription(Empty, '/challenge/stop', self.on_stop, 10)
        self.uf = None                  # real robot: services of the xarm_api driver (ufactory.py)
        self.real = bool(self.cfg['session'].get('real', False))
        g = self.cfg['gripper']
        if self.real and not self.dry_run:
            self.uf = UFactory(self, self.cfg)
        self.get_logger().info(f'config {self.cfg_file}; board residual '
                               f'{np.round(self.board.residual * 1000, 2).tolist()} mm'
                               + ('; REAL ROBOT' if self.real else '; simulation')
                               + ('; DRY RUN' if self.dry_run else ''))

    # --- stop latch (FR-08) -------------------------------------------------------
    def latched(self):
        """Reason of a stop still in force, or None: nothing moves until `challenge enable`."""
        if not os.path.exists(self.stop_file):
            return None
        with open(self.stop_file, encoding='utf-8') as f:
            return f.read().strip() or 'stopped'

    def latch(self, reason):
        os.makedirs(os.path.dirname(self.stop_file), exist_ok=True)
        with open(self.stop_file, 'w', encoding='utf-8') as f:
            f.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")} {reason}\n')
        if self.uf is not None:          # the controller itself refuses motion until set_state(0)
            try:
                from xarm_msgs.srv import SetInt16
                self.uf.call('set_state', SetInt16, check=False, data=4)
            except Exception as e:
                self.get_logger().error(f'set_state(4) not sent: {e}')

    def enable(self):
        """Clear the stop latch (the operator's explicit re-enable) and open the session."""
        why = self.latched()
        if why:
            os.remove(self.stop_file)
            self.get_logger().warn(f'RE-ENABLED (was: {why})')
            self.log('enable', Plan(), [], 'enabled', f'was: {why}')
        else:
            self.get_logger().info('not stopped: nothing to re-enable')
        return self.open_session()

    def open_session(self, force=False):
        """FR-01 on the robot (nothing to do in simulation or in a dry run); refused while stopped."""
        why = self.latched()
        if why:
            self.get_logger().error(f'STOPPED ({why}): nothing moves until  challenge enable')
            return False
        if self.uf is None:
            return True
        try:
            self.uf.open(force)
            return True
        except SessionError as e:
            self.get_logger().error(f'SAFE SESSION FAILED, nothing moves: {e}')
            return False

    def now(self):
        """Node clock: simulation time with -p use_sim_time:=true (Gazebo slower than real time)."""
        return self.get_clock().now().nanoseconds * 1e-9

    # --- callbacks -----------------------------------------------------------
    def on_joint_state(self, msg):
        index = {n: k for k, n in enumerate(msg.name)}
        if not all(n in index for n in JOINT_NAMES):
            return
        self.q = np.array([msg.position[index[n]] for n in JOINT_NAMES], dtype=float)
        j = self.cfg['gripper']['joint']
        if j in index:
            self.finger = float(msg.position[index[j]])
        if self.recording is not None:
            effort = [msg.effort[index[n]] for n in JOINT_NAMES] if len(msg.effort) == len(msg.name) else None
            self.recording.append((self.now() - self.t0, self.q.copy(), self.finger, effort))

    def on_stop(self, _msg):
        self.get_logger().warn('STOP received')
        if not self.stopped:
            self.t_stop = self.now()
        self.stopped = True

    # --- arm -------------------------------------------------------------------
    def wait_ready(self, timeout=15.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.05)
            if self.q is not None and (self.dry_run or self.traj_pub.get_subscription_count() > 0):
                return True
        self.get_logger().error('no /joint_states or no trajectory controller')
        return False

    def hold(self):
        """Stop where the arm is (FR-08)."""
        if self.q is None or self.dry_run:
            return
        point = JointTrajectoryPoint(positions=[float(v) for v in self.q], time_from_start=_duration(0.2))
        try:
            self.traj_pub.publish(JointTrajectory(joint_names=list(JOINT_NAMES), points=[point]))
        except Exception as e:      # context already shut down by Ctrl+C
            self.get_logger().error(f'hold not sent: {e}')

    def send(self, plan):
        t, q = np.asarray(plan.t), np.asarray(plan.q)
        msg = JointTrajectory(joint_names=list(JOINT_NAMES))
        for k in range(1, len(t)):
            if k < len(t) - 1:
                v = (q[k + 1] - q[k - 1]) / (t[k + 1] - t[k - 1])
            else:
                v = np.zeros(6)
            msg.points.append(JointTrajectoryPoint(
                positions=[float(x) for x in q[k]], velocities=[float(x) for x in v],
                time_from_start=_duration(float(t[k]))))
        # Settle: the last point again, SETTLE seconds later, so the arm reaches it before the
        # controller checks the goal (otherwise "goal_time_tolerance exceeded: holding position").
        msg.points.append(JointTrajectoryPoint(
            positions=[float(x) for x in q[-1]], velocities=[0.0] * 6,
            time_from_start=_duration(float(t[-1]) + SETTLE)))
        self.traj_pub.publish(msg)

    def gripper(self, close, expect_piece=False):
        """Close (True) or open (False) the gripper and wait until the fingers stop.

        With expect_piece, a closed gripper must have stopped on the handle (FR-07: grasp failure
        if the fingers closed on nothing).
        """
        g = self.cfg['gripper']
        target = float(g['closed'] if close else g['open'])
        if self.dry_run:
            return True
        if self.uf is not None:         # Lite 6 gripper: no finger feedback, a missed mark is not detected
            try:
                ok = self.uf.gripper(close, hold=expect_piece)
            except SessionError as e:
                self.get_logger().error(f'gripper: {e}')
                return False
            self.get_logger().info(f'gripper {"closed" if close else "open"}' + ('' if ok else f': {self.uf.fault()}'))
            return ok
        if self.gripper_pub.get_subscription_count() == 0:
            if not g.get('required', True):
                self.get_logger().warn(f'no gripper controller on {g["topic"]}: fingers left as they are')
                return True
            self.get_logger().error(f'no gripper controller on {g["topic"]} (simulation started with add_gripper:=true?)')
            return False
        point = JointTrajectoryPoint(positions=[target], time_from_start=_duration(float(g['time'])))
        self.gripper_pub.publish(JointTrajectory(joint_names=[g['joint']], points=[point]))
        t0, last, still = self.now(), None, 0.0
        while self.now() - t0 < float(g['time']) + 4.0:
            rclpy.spin_once(self, timeout_sec=0.02)
            if self.finger is None:
                continue
            if last is not None and abs(self.finger - last) < 2e-5:
                still += 0.02
            else:
                still = 0.0
            last = self.finger
            if self.now() - t0 > float(g['time']) and still > 0.3:
                break
        f = self.finger if self.finger is not None else float('nan')
        self.get_logger().info(f'gripper {"closed" if close else "open"}: finger {f * 1000:.1f} mm')
        if close and expect_piece and not (f > float(g['empty_below'])):
            self.get_logger().error(f'GRASP FAILURE: fingers closed to {f * 1000:.1f} mm, no mark between them')
            return False
        return True

    def stop_and_measure(self, why):
        """Hold, latch the stop (FR-08) and measure the time from the stop command to zero motion:
        the first instant after which no joint moves more than 0.03 deg for 0.2 s."""
        self.hold()
        self.latch(why)
        t_cmd = self.t_stop if self.t_stop is not None else self.now()
        own = [] if self.uf is not None else [(self.now(), self.q.copy())]
        end = self.now() + 3.0
        try:
            while self.now() < end:
                if self.uf is not None:     # robot: /joint_states freezes after a stop, ask the controller
                    qr = self.uf.servo_angles()
                    if qr is not None:
                        own.append((self.now(), np.array(qr)))
                        self.q = np.array(qr)
                else:
                    rclpy.spin_once(self, timeout_sec=0.02)
                    own.append((self.now(), self.q.copy()))
                if self.recording and self.uf is None:       # the samples since the stop command, also those before the hold
                    samples = [(t + self.t0, q) for t, q, *_ in self.recording if t + self.t0 >= t_cmd - 1e-3]
                else:
                    samples = own
                if not samples:
                    continue
                t_last = samples[-1][0]
                for k, (tk, qk) in enumerate(samples):
                    if t_last - tk < 0.2:
                        break
                    window = [q for t, q in samples[k:]]
                    if max(float(np.max(np.abs(q - qk))) for q in window) < math.radians(0.03):
                        travel = np.linalg.norm(tcp_from_q(qk, self.cfg)[:3, 3]
                                                - tcp_from_q(samples[0][1], self.cfg)[:3, 3])
                        self.stop_travel = travel
                        self.get_logger().warn(f'stop: {len(samples)} samples since the command, '
                                               f'TCP travelled {travel * 1000:.1f} mm after it')
                        return max(0.0, tk - t_cmd)
        except Exception:
            pass
        return float('nan')

    def holding(self):
        """Simulation: a mark between the closed fingers (after a stop in flight). The robot's
        gripper has no feedback: None."""
        if self.uf is not None or self.finger is None:
            return None
        g = self.cfg['gripper']
        return float(g['empty_below']) < self.finger < float(g['open']) - 0.001

    def run_steps(self, board_steps, name):
        """Execute planned steps (('move', Plan) / ('grip', 'open'|'close')); abort to home on a fault."""
        carrying = False
        for k, (kind, arg) in enumerate(board_steps):
            if kind == 'grip':
                ok = self.gripper(arg == 'close', expect_piece=(arg == 'close'))
                carrying = ok and arg == 'close'
            else:
                ok = self.execute(arg, f'{name} [{k}]', carrying=carrying)
            if self.stopped and not self.latched():     # stopped during a gripper step
                self.hold()
                self.latch('operator stop during ' + name)
                print('STOP: received during a gripper step (arm still); nothing moves until  challenge enable',
                      flush=True)
            if not ok or self.stopped:
                self.get_logger().error(f'{name}: aborted at step {k} ({kind})')
                if not self.stopped:                  # FR-07: retreat to home
                    t_fault = self.now()
                    if self.uf is not None and self.uf.fault() and not self.open_session():
                        return False                  # the controller refuses: stays where it is
                    self.gripper(False)
                    if self.go_home('abort home', note_fn=lambda: f'recovery {self.now() - t_fault:.1f} s'):
                        print(f'RECOVERED: home {self.now() - t_fault:.1f} s after the fault', flush=True)
                return False
        return True

    def execute(self, plan, name, carrying=False, note_fn=None):
        """Send a checked plan, record the measured angles until it ends; log it. True if done."""
        if not plan.ok:
            self.get_logger().error(f'{name}: REJECTED, nothing sent: {plan.reason}')
            self.log(name, plan, [], 'rejected', plan.reason)
            return False
        self.get_logger().info(f'{name}: {plan.duration:.1f} s, sigma_min {plan.sigma_min:.4f}, '
                               f'conditioning {plan.mu_min:.4f} m/rad, qdot_max {plan.qdot_max:.2f} rad/s')
        if self.dry_run:
            self.log(name, plan, [], 'dry_run')
            return True
        self.recording, self.t0 = [], self.now()
        self.t_start_wall = time.time()
        self.send(plan)
        q_end = np.asarray(plan.q[-1])
        outcome = 'done'
        regoal_sent = False
        try:
            while True:
                rclpy.spin_once(self, timeout_sec=0.02)
                el = self.now() - self.t0
                if self.stopped:
                    outcome = f'stopped in {self.stop_and_measure("operator stop during " + name):.3f} s'
                    print(f'STOP: {outcome}; nothing moves until  challenge enable', flush=True)
                    break
                fault = self.uf.fault() if self.uf is not None else None
                if fault:                               # FR-07: controller error during the motion
                    self.hold()
                    outcome = f'fault: {fault}'
                    self.get_logger().error(f'{name}: {fault}')
                    break
                # FR-07: carrying a mark, fingers closing below the handle = the mark slipped out
                if carrying and self.finger is not None and self.finger < float(self.cfg['gripper']['empty_below']):
                    self.hold()
                    outcome = 'grasp lost'
                    self.get_logger().error(f'{name}: GRASP LOST, fingers at {self.finger * 1000:.1f} mm')
                    break
                if el > plan.duration and np.max(np.abs(self.q - q_end)) < AT_GOAL:
                    break
                # The controller aborts ("goal_time_tolerance exceeded: holding position") when the
                # arm is still more than its tolerance from the last point: send that point again.
                if not regoal_sent and el > plan.duration + SETTLE + 0.5:
                    err = float(np.max(np.abs(self.q - q_end)))
                    self.get_logger().warn(f'{name}: {math.degrees(err):.2f} deg from the end after the '
                                           f'trajectory, last point sent again')
                    self.traj_pub.publish(JointTrajectory(joint_names=list(JOINT_NAMES), points=[
                        JointTrajectoryPoint(positions=[float(v) for v in q_end], velocities=[0.0] * 6,
                                             time_from_start=_duration(2.0))]))
                    regoal_sent = True
                if el > 2.0 * plan.duration + SETTLE + 5.0:
                    outcome = 'timeout'
                    self.hold()
                    break
        except (KeyboardInterrupt, Exception) as e:     # Ctrl+C: hold, still log (FR-08)
            self.hold()
            if isinstance(e, KeyboardInterrupt):
                outcome = 'stopped (Ctrl+C)'
                self.latch(f'Ctrl+C during {name}')
            else:
                outcome = f'error: {e}'
        meas, self.recording = self.recording, None
        err = float(np.max(np.abs(self.q - q_end)))
        print(f'{name}: {outcome}, final joint error {math.degrees(err):.2f} deg', flush=True)
        self.log(name, plan, meas, outcome, note_fn() if note_fn else '')
        return outcome == 'done'

    def joint_plan(self, q_target):
        """Joint-space move (quintic, rest to rest) from the current angles to q_target."""
        q0, q1 = self.q.copy(), np.asarray(q_target, dtype=float)
        qdot = 0.5 * float(self.cfg['limits']['qdot_max'])
        T = max(2.0, 1.875 * float(np.max(np.abs(q1 - q0))) / qdot)     # peak of a quintic: 1.875 dq/T
        dt = float(self.cfg['motion']['dt'])
        plan = Plan()
        for t in np.linspace(0.0, T, int(math.ceil(T / dt)) + 1):
            s = t / T
            f = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
            q = q0 + f * (q1 - q0)
            plan.t.append(float(t))
            plan.q.append(q)
            plan.p.append(tcp_from_q(q, self.cfg)[:3, 3])
            plan.label.append('joint')
        plan.qdot_max = 1.875 * float(np.max(np.abs(q1 - q0))) / T
        return plan

    def settle(self, timeout=2.0):
        """Wait until the measured joints are still (< 0.02 deg over 0.3 s): the home angles of T-06."""
        end, ref, since = time.monotonic() + timeout, None, 0.0
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.05)
            if self.q is None:
                continue
            if ref is None or np.max(np.abs(self.q - ref)) > math.radians(0.02):
                ref, since = self.q.copy(), time.monotonic()
            elif time.monotonic() - since > 0.3:
                return True
        return False

    def go_home(self, name='home', note_fn=None):
        """To home; from a low pose, first straight up to h_fly (a joint move from down there sweeps
        the marks next to the TCP off their cells)."""
        q_h = home_q(self.board, self.cfg)
        b = self.board
        p_b = (np.linalg.inv(b.T) @ tcp_from_q(self.q, self.cfg))[:3, 3]
        h_fly = float(self.cfg['heights']['h_fly'])
        T_b = np.linalg.inv(b.T) @ tcp_from_q(self.q, self.cfg)
        vertical = T_b[2, 2] < -math.cos(math.radians(1.0))      # tool within 1 deg of vertical
        if p_b[2] < h_fly - 0.005 and vertical:
            v = self.cfg['velocity']
            _, hd = home_in_board(self.cfg)
            T = np.linalg.inv(b.T) @ tcp_from_q(self.q, self.cfg)
            heading = math.atan2(T[1, 0], T[0, 0])
            up = plan_segments(b, self.cfg, [Segment('lift', p_b, np.array([p_b[0], p_b[1], h_fly]), 0.0, 0.0,
                                                     float(v['v_descent']), heading, heading)], self.q)
            if not self.execute(up, f'{name}: up first'):
                return False
        if np.max(np.abs(self.q - q_h)) < AT_GOAL:
            self.log('home', Plan(t=[0.0], q=[q_h], p=[tcp_from_q(q_h, self.cfg)[:3, 3]], label=['home']),
                     [], 'done', 'already at home')
            return True
        plan = self.joint_plan(q_h)
        if self.uf is not None:         # robot: after hand guiding the tool may be low and tilted
            z_min = min(float((np.linalg.inv(b.T) @ np.append(p, 1.0))[2]) for p in plan.p)
            if z_min < 0.040:
                plan.fail(f'the way home passes {z_min * 1000:.0f} mm over the table (< 40 mm): '
                          'raise the tool by hand first')
        return self.execute(plan, name, note_fn=note_fn)

    # --- primitive P1 -------------------------------------------------------------
    def place(self, supply, cell, name=None):
        """P1 from home to home: plan it all first (FR-05 b, FR-07), then execute."""
        b = self.board
        name = name or f'place {supply} {cell}'
        if self.holding():
            self.get_logger().error(f'{name}: REFUSED, a mark is still in the gripper (stopped in flight?): '
                                    f'put it down first with  challenge putdown <cell or supply place>')
            return False
        try:
            steps = place_steps(b, self.cfg, supply, cell)
            steps, ok, reason = plan_steps(b, self.cfg, steps, home_q(b, self.cfg))
        except ValueError as e:
            ok, reason = False, str(e)
        if not ok:
            self.get_logger().error(f'{name}: REJECTED, nothing sent: {reason}')
            self.log(name, Plan().fail(reason), [], 'rejected', reason)
            return False
        return self.go_home() and self.run_steps(steps, name)

    def singular_test(self):
        """T-08 b: execute the motion up to where the conditioning would fall below mu_min, abort, home."""
        plan = plan_segments(self.board, self.cfg, singular_test_segments(self.board, self.cfg),
                             home_q(self.board, self.cfg), keep_partial=True)
        if plan.ok:
            self.get_logger().warn('singular test: the motion never reached mu_min (raise roll_deg or mu_min)')
            return self.go_home() and self.execute(plan, 'singular test') and self.go_home()
        self.get_logger().warn(f'singular test: planned up to the threshold, {plan.duration:.1f} s; {plan.reason}')
        partial = Plan(t=plan.t, q=plan.q, p=plan.p, label=plan.label, sigma_min=plan.sigma_min,
                       mu_min=plan.mu_min, qdot_max=plan.qdot_max)
        if not (self.go_home() and self.execute(partial, 'singular test (up to the threshold)')):
            return False
        self.get_logger().error(f'ABORT (FR-07): {plan.reason}; retreating to home')
        self.log('singular test abort', Plan().fail(plan.reason), [], 'aborted', plan.reason)
        t_fault = self.now()
        self.go_home('abort home', note_fn=lambda: f'recovery {self.now() - t_fault:.1f} s')
        return True

    def putdown(self, place):
        """After a stop in flight: carry the mark still in the gripper to `place` and put it down
        (from where the arm is: up to h_fly, over the place, down, open, up, home)."""
        b, v = self.board, self.cfg['velocity']
        try:
            dst = b.place_b(place)
        except ValueError as e:
            self.get_logger().error(str(e))
            return False
        T_b = np.linalg.inv(b.T) @ tcp_from_q(self.q, self.cfg)
        p0 = T_b[:3, 3]
        hd = math.atan2(T_b[1, 0], T_b[0, 0])
        hf, hg = float(self.cfg['heights']['h_fly']), float(self.cfg['grasp']['h_grasp'])
        h_place = hg + float(self.cfg['grasp']['place_lift'])
        top = np.array([p0[0], p0[1], max(hf, p0[2])])
        above = np.array([dst[0], dst[1], hf])
        vd, vc, gap = float(v['v_descent']), float(v['v_contact']), float(self.cfg['grasp']['gap'])
        segs = []
        if np.linalg.norm(top - p0) > 1e-3:
            segs.append(Segment('lift', p0, top, 0.0, 0.0, vd, hd, hd))
        if np.linalg.norm(above - top) > 1e-3:
            segs.append(Segment('fly', top, above, 0.0, 0.0, float(v['v_peak']), hd, hd))
        segs += [Segment('descent', above, np.array([dst[0], dst[1], h_place + gap]), 0.0, vc, vd, hd, hd),
                Segment('approach', np.array([dst[0], dst[1], h_place + gap]), np.array([dst[0], dst[1], h_place]),
                        vc, vc, vc, hd, hd)]
        plan = plan_segments(b, self.cfg, segs, self.q)
        if not (self.execute(plan, f'putdown {place}', carrying=True) and self.gripper(False)):
            return False
        up = plan_segments(b, self.cfg, [Segment('retract', np.array([dst[0], dst[1], h_place]), above, 0.0, 0.0,
                                                 vd, hd, hd)], self.q)
        return self.execute(up, f'putdown {place} retract') and self.go_home()

    def touch(self, name):
        """T-01: from home, above the named point, then down onto it (+ board.touch_above); stays."""
        b = self.board
        if name not in b.points:
            self.get_logger().error(f'no point {name!r}: ' + ', '.join(b.points))
            return False
        pt = b.points[name]
        plan = plan_goto(b, self.cfg, pt[:2], float(pt[2]) + float(self.cfg['board'].get('touch_above', 0.0)),
                         home_q(b, self.cfg))
        return self.go_home() and self.execute(plan, f'touch {name}')

    def report_point(self, name):
        """T-01: the TCP now (touching a point) against the predicted position of `name`."""
        b = self.board
        T = tcp_from_q(self.q, self.cfg)
        meas_b = (np.linalg.inv(b.T) @ T)[:3, 3]
        pred_b = b.points[name]
        pred_s = b.to_base(pred_b[:2], pred_b[2])
        e = meas_b - pred_b
        print(f'{name}: predicted {np.round(pred_s * 1000, 1).tolist()} mm, measured '
              f'{np.round(T[:3, 3] * 1000, 1).tolist()} mm (link_base)')
        print(f'{name}: error {np.linalg.norm(e) * 1000:.2f} mm (horizontal {np.linalg.norm(e[:2]) * 1000:.2f}, '
              f'vertical {e[2] * 1000:+.2f}); T-01 pass < 4 mm')
        path = os.path.join(self.log_dir, 't01.csv')
        new = not os.path.exists(path)
        with open(path, 'a', encoding='utf-8') as f:
            if new:
                f.write('stamp,point,pred_x,pred_y,pred_z,meas_x,meas_y,meas_z,error_mm,horizontal_mm,vertical_mm\n')
            f.write(f'{time.strftime("%Y%m%d_%H%M%S")},{name},' + ','.join(f'{v:.5f}' for v in pred_s) + ','
                    + ','.join(f'{v:.5f}' for v in T[:3, 3])
                    + f',{np.linalg.norm(e) * 1000:.3f},{np.linalg.norm(e[:2]) * 1000:.3f},{e[2] * 1000:.3f}\n')
        return True

    # --- logs (FR-08) -------------------------------------------------------------
    def log(self, name, plan, meas, outcome, reason=''):
        stamp = time.strftime('%Y%m%d_%H%M%S')
        base = os.path.join(self.log_dir, f'{stamp}_{name.replace(" ", "_")}')
        if plan.t:
            with open(base + '_plan.csv', 'w', encoding='utf-8') as f:
                f.write('t,segment,q1,q2,q3,q4,q5,q6,x,y,z\n')
                for t, lab, q, p in zip(plan.t, plan.label, plan.q, plan.p):
                    f.write(f'{t:.4f},{lab},' + ','.join(f'{v:.6f}' for v in q) + ','
                            + ','.join(f'{v:.6f}' for v in p) + '\n')
        if meas:
            with open(base + '_meas.csv', 'w', encoding='utf-8') as f:
                f.write('t,q1,q2,q3,q4,q5,q6,finger,e1,e2,e3,e4,e5,e6\n')
                for t, q, fg, eff in meas:
                    finger = '' if fg is None else f'{fg:.6f}'
                    f.write(f'{t:.4f},' + ','.join(f'{v:.6f}' for v in q) + f',{finger},'
                            + ','.join('' if eff is None else f'{e:.4f}' for e in (eff or [None] * 6)) + '\n')
        if self.uf is not None:          # controller codes of this command (T-08 d)
            st = self.uf.state
            calls = ' '.join(f'{n}:{r}' for n, _, r in self.uf.calls)
            reason = (reason + ' ' if reason else '') + (
                f'[controller err={st.err} warn={st.warn} state={st.state} mode={st.mode}; {calls}]'
                if st is not None else f'[no robot_states; {calls}]')
            self.uf.calls = []
        summary = os.path.join(self.log_dir, 'moves.csv')
        header = ('stamp,t_start,t_end,command,outcome,duration,sigma_min,mu_min,qdot_max,'
                  'q_end_deg,q_measured_deg,reason\n')
        if os.path.exists(summary):
            with open(summary, encoding='utf-8') as f:
                if f.readline() != header:          # an older format: keep it aside
                    os.replace(summary, summary.replace('.csv', f'_old_{stamp}.csv'))
        new = not os.path.exists(summary)
        t_end = time.time()
        t_start = self.t_start_wall if (meas and self.t_start_wall) else t_end
        self.t_start_wall = None
        with open(summary, 'a', encoding='utf-8') as f:
            if new:
                f.write(header)
            q_end = ' '.join(f'{v:.2f}' for v in np.degrees(plan.q[-1])) if plan.q else ''
            q_meas = ' '.join(f'{v:.3f}' for v in np.degrees(self.q)) if self.q is not None else ''
            sig = f'{plan.sigma_min:.4f}' if math.isfinite(plan.sigma_min) else ''
            mu = f'{plan.mu_min:.4f}' if math.isfinite(plan.mu_min) else ''
            f.write(f'{stamp},{t_start:.3f},{t_end:.3f},{name},"{outcome}",{plan.duration:.2f},{sig},{mu},'
                    f'{plan.qdot_max:.3f},{q_end},{q_meas},"{reason}"\n')


def game_command(node, args):
    """game new X|O [--empty x2,o3] | show | opponent CELL | robot [CELL] | turn CELL   (state in game.file)."""
    path = os.path.expanduser(node.cfg['game']['file'])
    if args[0] == 'new':
        if len(args) < 2:
            print(game_command.__doc__)
            return 1
        empty = []
        if '--empty' in args:
            k = args.index('--empty')
            empty = [e for e in (args[k + 1] if k + 1 < len(args) else '').split(',') if e]
        try:
            g = Game.new(args[1], empty)
        except ValueError as e:
            print(f'REFUSED: {e}')
            return 1
        g.save(path)
        print(f'new game in {path}')
        print(g.show())
        return 0
    if not os.path.exists(path):
        print(f'no game in {path}: start one with  game new X|O')
        return 1
    g = Game.load(path)
    if args[0] == 'show':
        print(g.show())
        return 0
    if args[0] == 'opponent' and len(args) == 2:      # the opponent placed a mark by hand: validate it
        try:
            g.opponent(args[1])
        except ValueError as e:
            node.get_logger().error(f'REFUSED, nothing moves: {e}')
            node.log(f'game opponent {args[1]}', Plan().fail(str(e)), [], 'refused', str(e))
            return 1
        g.save(path)
        node.log(f'game opponent {args[1]}', Plan(), [], 'recorded')
        print(g.show())
        if g.result() is not None:
            print(f'GAME OVER: {g.outcome_text()}')
        return 0
    if args[0] == 'robot':
        return robot_move(node, g, path, args[1] if len(args) > 1 else None)
    if args[0] == 'turn' and len(args) == 2:            # T-06: one turn, timed from the input to home
        t_in = time.time()
        try:
            g.opponent(args[1])
        except ValueError as e:
            node.get_logger().error(f'REFUSED, nothing moves: {e}')
            node.log(f'game opponent {args[1]}', Plan().fail(str(e)), [], 'refused', str(e))
            return 1
        g.save(path)
        node.log(f'game opponent {args[1]}', Plan(), [], 'recorded')
        if g.result() is not None:
            print(g.show())
            print(f'GAME OVER: {g.outcome_text()}')
            return 0
        code = robot_move(node, g, path)
        node.settle()
        cycle = time.time() - t_in
        q = np.degrees(node.q) if node.q is not None else []
        print(f'PR-06 cycle time {cycle:.1f} s (input to home); home q (deg) '
              + ' '.join(f'{v:.3f}' for v in q), flush=True)
        node.log(f'turn {args[1]}', Plan(), [], f'turn {"done" if code == 0 else "failed"}, cycle {cycle:.1f} s',
                 f'speed mode: {"reduced" if node.real else "simulation"}')
        return code
    print(game_command.__doc__)
    return 1


def robot_move(node, g, path, cell=None):
    """The robot's turn: choose (or check) the cell, take the next occupied supply place, P1."""
    try:
        cell = cell.strip().lower() if cell else g.choose()
        reason = g.check(cell, g.robot_mark)
        if reason:
            raise ValueError(reason)
        slot = g.next_supply()                        # FR-05 c: an empty supply is refused here
    except ValueError as e:
        node.get_logger().error(f'REFUSED, nothing moves: {e}')
        node.log(f'game robot {cell or ""}', Plan().fail(str(e)), [], 'refused', str(e))
        return 1
    print(f'robot plays {g.robot_mark} on {cell}, from supply place {slot}', flush=True)
    if not node.wait_ready() or not node.open_session():
        return 1
    if not node.place(slot, cell, f'game robot {slot} {cell}'):
        return 1
    g.robot(cell, slot)
    g.save(path)
    print(g.show())
    if g.result() is not None:
        print(f'GAME OVER: {g.outcome_text()}')
    return 0


def main(args=None):
    rclpy.init(args=args)
    argv = rclpy.utilities.remove_ros_args(sys.argv)[1:]
    node = ChallengeNode()
    code = 1
    try:
        if not argv:
            print(__doc__)
        elif argv[0] == 'game' and len(argv) >= 2:      # validated before the arm is touched (FR-06)
            code = game_command(node, argv[1:])
        elif not node.wait_ready():
            pass
        elif argv[0] == 'enable':                       # FR-08: the explicit re-enable after a stop
            code = 0 if node.enable() else 1
        elif argv[0] != 'where' and not node.open_session(force=argv[0] == 'session'):     # FR-01 before any motion; refused while stopped
            pass
        elif argv[0] == 'session':
            code = 0
        elif argv[0] == 'where' and len(argv) == 2:     # T-01: error at a touched point
            code = 0 if (argv[1] in node.board.points and node.report_point(argv[1])) else 1
            if code:
                print('points: ' + ', '.join(node.board.points))
        elif argv[0] == 'touch' and len(argv) == 2:
            touched = node.touch(argv[1])
            code = 0 if (argv[1] in node.board.points and node.report_point(argv[1]) and touched) else 1
        elif argv[0] == 'where':
            T = tcp_from_q(node.q, node.cfg)
            p_b = (np.linalg.inv(node.board.T) @ T)[:3, 3]
            print(f'q (deg)        {np.round(np.degrees(node.q), 2).tolist()}')
            print(f'TCP link_base  {np.round(T[:3, 3], 4).tolist()} m')
            print(f'TCP board      {np.round(p_b, 4).tolist()} m')
            code = 0
        elif argv[0] == 'gripper' and argv[1:] == ['stop'] and node.uf is not None:
            node.uf.gripper_stop()
            code = 0
        elif argv[0] == 'gripper' and len(argv) == 2 and argv[1] in ('open', 'close'):
            code = 0 if node.gripper(argv[1] == 'close') else 1
        elif argv[0] == 'goto' and len(argv) == 3:
            w, h = argv[1].lower(), float(argv[2])
            place = [float(v) for v in w.split(',')] if ',' in w else w
            if node.go_home():
                plan = plan_goto(node.board, node.cfg, place, h, home_q(node.board, node.cfg))
                code = 0 if node.execute(plan, f'goto {w} {h}') else 1
                T = tcp_from_q(node.q, node.cfg)
                p_b = (np.linalg.inv(node.board.T) @ T)[:3, 3]
                print(f'TCP board (measured) {np.round(p_b * 1000, 1).tolist()} mm, commanded height {h * 1000:.1f} mm')
        elif argv[0] == 'putdown' and len(argv) == 2:
            code = 0 if node.putdown(argv[1].lower()) else 1
        elif argv[0] == 'place' and len(argv) == 3:
            code = 0 if node.place(argv[1].lower(), argv[2].lower()) else 1
        elif argv[0] == 'home':
            code = 0 if node.go_home() else 1
        elif argv[0] == 'singular':
            code = 0 if node.singular_test() else 1
        else:
            print(__doc__)
    except KeyboardInterrupt:
        node.hold()
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    sys.exit(code)


if __name__ == '__main__':
    main()
