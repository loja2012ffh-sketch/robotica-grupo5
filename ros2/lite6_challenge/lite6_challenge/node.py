"""Challenge node (tic-tac-toe): runs one command on the arm (simulation or robot) and exits.

    ros2 run lite6_challenge challenge home              # FR-01: (robot: safe session) and home
    ros2 run lite6_challenge challenge session           # FR-01 on the robot: the safe session only
    ros2 run lite6_challenge challenge place x1 b2       # P1: the mark on supply place x1 onto b2
    ros2 run lite6_challenge challenge game new O [--empty x2,o3]   # the robot plays O (FR-05, FR-06)
    ros2 run lite6_challenge challenge game show
    ros2 run lite6_challenge challenge game opponent b2  # validate and record the opponent's mark
    ros2 run lite6_challenge challenge game robot [b2]   # the robot plays (its own choice if no cell)
    ros2 run lite6_challenge challenge gripper close     # or open
    ros2 run lite6_challenge challenge singular          # T-08 b: a motion towards the wrist alignment,
                                                         # stopped before mu_min (FR-07), then home
    ros2 run lite6_challenge challenge goto b2 0.030     # TCP 30 mm above b2 (or x1, or X,Y in {B}), stays
    ros2 run lite6_challenge challenge where             # TCP now, in link_base and in the board frame
                                                         # (to read the touched points of FR-02)
Parameters (--ros-args -p name:=value):
    config    path of the configuration file (default: the installed challenge.yaml)
    dry_run   true: plan, check and log, but send nothing to the arm
    log_dir   where the logs go (default ~/shared/challenge/registos)

On the robot (session.real: true) every command that moves opens the safe session first
(ufactory.py, FR-01) and the gripper is the Lite 6 gripper of the xarm_api driver.

Stop (FR-08): Ctrl+C, or from another terminal
    ros2 topic pub --once /challenge/stop std_msgs/msg/Empty {}
holds the arm where it is and ends the command.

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
from .motion import (Plan, home_q, place_steps, plan_goto, plan_segments, plan_steps,
                     singular_test_segments, tcp_from_q)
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
        self.recording = None           # list of (t, q) while a motion runs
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

    def open_session(self):
        """FR-01 on the robot; nothing to do in simulation or in a dry run."""
        if self.uf is None:
            return True
        try:
            self.uf.open()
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
            self.recording.append((self.now() - self.t0, self.q.copy(), self.finger))

    def on_stop(self, _msg):
        self.get_logger().warn('STOP received')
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
                ok = self.uf.gripper(close)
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

    def run_steps(self, board_steps, name):
        """Execute planned steps (('move', Plan) / ('grip', 'open'|'close')); abort to home on a fault."""
        carrying = False
        for k, (kind, arg) in enumerate(board_steps):
            if kind == 'grip':
                ok = self.gripper(arg == 'close', expect_piece=(arg == 'close'))
                carrying = ok and arg == 'close'
            else:
                ok = self.execute(arg, f'{name} [{k}]', carrying=carrying)
            if not ok or self.stopped:
                self.get_logger().error(f'{name}: aborted at step {k} ({kind})')
                if not self.stopped:                  # FR-07: retreat to home
                    if self.uf is not None and self.uf.fault() and not self.open_session():
                        return False                  # the controller refuses: stays where it is
                    self.gripper(False)
                    self.execute(self.joint_plan(home_q(self.board, self.cfg)), 'abort home')
                return False
        return True

    def execute(self, plan, name, carrying=False):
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
        self.send(plan)
        q_end = np.asarray(plan.q[-1])
        outcome = 'done'
        regoal_sent = False
        try:
            while True:
                rclpy.spin_once(self, timeout_sec=0.02)
                el = self.now() - self.t0
                if self.stopped:
                    self.hold()
                    outcome = 'stopped'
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
            outcome = 'stopped (Ctrl+C)' if isinstance(e, KeyboardInterrupt) else f'error: {e}'
        meas, self.recording = self.recording, None
        err = float(np.max(np.abs(self.q - q_end)))
        print(f'{name}: {outcome}, final joint error {math.degrees(err):.2f} deg', flush=True)
        self.log(name, plan, meas, outcome)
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

    def go_home(self):
        q_h = home_q(self.board, self.cfg)
        if np.max(np.abs(self.q - q_h)) < AT_GOAL:
            return True
        return self.execute(self.joint_plan(q_h), 'home')

    # --- primitive P1 -------------------------------------------------------------
    def place(self, supply, cell, name=None):
        """P1 from home to home: plan it all first (FR-05 b, FR-07), then execute."""
        b = self.board
        name = name or f'place {supply} {cell}'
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
        q_h = home_q(self.board, self.cfg)
        self.execute(self.joint_plan(q_h), 'abort home')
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
                f.write('t,q1,q2,q3,q4,q5,q6,finger\n')
                for t, q, fg in meas:
                    finger = '' if fg is None else f'{fg:.6f}'
                    f.write(f'{t:.4f},' + ','.join(f'{v:.6f}' for v in q) + f',{finger}\n')
        if self.uf is not None:          # controller codes of this command (T-08 d)
            st = self.uf.state
            calls = ' '.join(f'{n}:{r}' for n, _, r in self.uf.calls)
            reason = (reason + ' ' if reason else '') + (
                f'[controller err={st.err} warn={st.warn} state={st.state} mode={st.mode}; {calls}]'
                if st is not None else f'[no robot_states; {calls}]')
            self.uf.calls = []
        summary = os.path.join(self.log_dir, 'moves.csv')
        new = not os.path.exists(summary)
        with open(summary, 'a', encoding='utf-8') as f:
            if new:
                f.write('stamp,command,outcome,duration,sigma_min,qdot_max,q_end_deg,reason\n')
            q_end = ' '.join(f'{v:.2f}' for v in np.degrees(plan.q[-1])) if plan.q else ''
            sig = f'{plan.sigma_min:.4f}' if math.isfinite(plan.sigma_min) else ''
            f.write(f'{stamp},{name},{outcome},{plan.duration:.2f},{sig},{plan.qdot_max:.3f},'
                    f'{q_end},"{reason}"\n')


def game_command(node, args):
    """game new X|O [--empty x2,o3] | show | opponent CELL | robot [CELL]   (state in game.file)."""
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
        elif argv[0] != 'where' and not node.open_session():     # FR-01 before any motion
            pass
        elif argv[0] == 'session':
            code = 0
        elif argv[0] == 'where':
            T = tcp_from_q(node.q, node.cfg)
            p_b = (np.linalg.inv(node.board.T) @ T)[:3, 3]
            print(f'q (deg)        {np.round(np.degrees(node.q), 2).tolist()}')
            print(f'TCP link_base  {np.round(T[:3, 3], 4).tolist()} m')
            print(f'TCP board      {np.round(p_b, 4).tolist()} m')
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
