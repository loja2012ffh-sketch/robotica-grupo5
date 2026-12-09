"""Challenge node: runs one command on the arm (simulation or robot) and exits.

    ros2 run lite6_challenge challenge home              # FR-01: (robot: safe session) and home
    ros2 run lite6_challenge challenge session           # FR-01 on the robot: the safe session only
    ros2 run lite6_challenge challenge slide c3 d4       # P1: push the piece on c3 to d4, back home
    ros2 run lite6_challenge challenge gripper close     # or open
    ros2 run lite6_challenge challenge capture c3 e5 [g7 ...] [--promote]   # P2 chain + P3
    ros2 run lite6_challenge challenge transfer c3 d4    # pick and place (also binK, reserve_wK, reserve_bK)
    ros2 run lite6_challenge challenge game new|show     # the game (state in game.file, FR-08)
    ros2 run lite6_challenge challenge game opponent c6-d5   # validate and record the opponent's move
    ros2 run lite6_challenge challenge game robot [c3-d4]    # the robot plays (first legal move if none)
    ros2 run lite6_challenge challenge goto e5 0.004     # TCP 4 mm above e5, and stays there
    ros2 run lite6_challenge challenge where             # TCP now, in link_base and in the board frame
                                                         # (to read the touched points of FR-02)
Parameters (--ros-args -p name:=value):
    config    path of the configuration file (default: the installed challenge.yaml)
    dry_run   true: plan, check and log, but send nothing to the arm
    log_dir   where the logs go (default ~/shared/challenge/registos)

On the robot (session.real: true) every command that moves opens the safe session first
(ufactory.py, FR-01) and the gripper is the Lite 6 gripper of the xarm_api driver.

Stop (FR-10): Ctrl+C, or from another terminal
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
from .motion import (Plan, capture_transfers, home_q, manipulation_steps, plan_goto, plan_slide,
                     plan_steps, promotion_transfers, slide_clearance, tcp_from_q)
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
        self.sim = None                 # simulated grasp (Gazebo): sim_attach.py
        self.uf = None                  # real robot: services of the xarm_api driver (ufactory.py)
        self.real = bool(self.cfg['session'].get('real', False))
        g = self.cfg['gripper']
        if self.real and not self.dry_run:
            self.uf = UFactory(self, self.cfg)
        elif g.get('sim_attach', False) and not self.dry_run:
            try:
                from .sim_attach import SimAttach
                self.sim = SimAttach(self.get_logger(), float(self.cfg['tool']['length']),
                                     float(g.get('sim_attach_radius', 0.006)))
            except Exception as e:
                self.get_logger().error(f'simulated grasp not available: {e}')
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
        """Stop where the arm is (FR-10)."""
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

        With expect_piece, a closed gripper must have stopped on the peg (FR-09: grasp failure
        if the fingers closed on nothing).
        """
        g = self.cfg['gripper']
        target = float(g['closed'] if close else g['open'])
        if self.dry_run:
            return True
        if self.uf is not None:         # Lite 6 gripper: no finger feedback, a missed peg is not detected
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
        if not close and self.sim:
            self.sim.detach()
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
        if close and expect_piece and self.sim:         # simulation: the attached piece decides
            if not (f > float(g['empty_below'])):
                self.get_logger().warn(f'simulation: fingers at {f * 1000:.1f} mm (the box fingers miss the peg)')
            if not self.sim.attach():
                self.get_logger().error('GRASP FAILURE: no piece under the tips')
                return False
            # the joint holds the piece: the fingers let go of the peg (fingers in contact with a piece
            # fixed to link6 pulled the arm off its path, up to 30 deg), so they open while carrying
            hold = float(g['open'])
            self.gripper_pub.publish(JointTrajectory(joint_names=[g['joint']], points=[
                JointTrajectoryPoint(positions=[hold], time_from_start=_duration(0.2))]))
            return True
        if close and expect_piece and not (f > float(g['empty_below'])):
            self.get_logger().error(f'GRASP FAILURE: fingers closed to {f * 1000:.1f} mm, no peg between them')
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
                if not self.stopped:                  # FR-09: retreat to home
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
                               f'qdot_max {plan.qdot_max:.2f} rad/s')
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
                if fault:                               # FR-09: controller error during the motion
                    self.hold()
                    outcome = f'fault: {fault}'
                    self.get_logger().error(f'{name}: {fault}')
                    break
                # FR-09: carrying a piece, fingers closing below the peg = the piece slipped out
                if carrying and not self.sim and self.finger is not None and self.finger < float(self.cfg['gripper']['empty_below']):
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
        except (KeyboardInterrupt, Exception) as e:     # Ctrl+C: hold, still log (FR-10)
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

    # --- primitives --------------------------------------------------------------
    def slide(self, o, d):
        """P1 from home to home (FR-07: a rejected plan moves nothing)."""
        plan = plan_slide(self.board, self.cfg, o, d)
        if not plan.ok:
            self.execute(plan, f'slide {o} {d}')
            return False
        return self.go_home() and self.gripper(True) and self.execute(plan, f'slide {o} {d}')

    def run_transfers(self, transfers, name):
        """P2 / P3: plan every transfer first (FR-07), then execute them from home to home."""
        b = self.board
        steps, ok, reason = plan_steps(b, self.cfg, manipulation_steps(b, self.cfg, transfers), home_q(b, self.cfg))
        if not ok:
            self.get_logger().error(f'{name}: REJECTED, nothing sent: {reason}')
            self.log(name, Plan().fail(reason), [], 'rejected', reason)
            return False
        return self.go_home() and self.run_steps(steps, name)

    # --- logs (FR-10) -------------------------------------------------------------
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
        if self.uf is not None:          # controller codes of this command (T-14)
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
    """game new | show | opponent MOVE | robot [MOVE]   (state in game.file, FR-08)."""
    path = os.path.expanduser(node.cfg['game']['file'])
    if args[0] == 'new':
        Game().save(path)
        print(f'new game in {path}')
        print(Game().text())
        return 0
    if not os.path.exists(path):
        print(f'no game in {path}: start one with  game new')
        return 1
    g = Game.load(path)
    side = 'white' if g.turn == 'w' else 'black'
    if args[0] == 'show':
        print(g.text())
        w = g.winner()
        print(f'{side} to move; legal: ' + ', '.join(str(m) for m in g.legal_moves())
              + (f'  -- game over, {"white" if w == "w" else "black"} wins' if w else ''))
        return 0
    if args[0] not in ('opponent', 'robot'):
        print(game_command.__doc__)
        return 1
    if g.winner():
        print('game over')
        return 1
    try:                                                # FR-08: validate, refuse an illegal move
        move = g.parse_move(args[1]) if len(args) > 1 else g.legal_moves()[0]
    except ValueError as e:
        node.get_logger().error(f'REFUSED ({side} to move): {e}')
        node.log(f'game {args[0]} {args[1] if len(args) > 1 else ""}', Plan().fail(str(e)), [], 'refused', str(e))
        return 1
    if args[0] == 'opponent':                           # the opponent moved by hand: record it
        g.apply(move)
        g.save(path)
        print(f'{side}: {move} recorded\n{g.text()}')
        return 0
    ok = robot_move(node, g, move)
    if ok:
        g.save(path)
        print(f'{side}: {move} played\n{g.text()}')
    return 0 if ok else 1


def robot_move(node, g, move):
    """Play `move` on the cell; update the bin and reserve counters of g (not saved here)."""
    b, cfg = node.board, node.cfg
    colour_ = g.board[move.path[0]].lower()
    promote = g.promotes(move)
    name = f'game {move}'
    if move.is_capture:
        transfers, _ = capture_transfers(b, cfg, move.path, promote, g.bin_used, colour_, g.reserve_used[colour_])
        ok = node.run_transfers(transfers, name)
    else:
        o, d = move.path
        clear = slide_clearance(b, cfg, o, d, set(g.board))
        if clear >= float(cfg['game']['clearance']):
            print(f'{move}: P1 slide (fingers clear of the other pieces by {clear * 1000:.1f} mm)')
            ok = node.slide(o, d)
        else:
            print(f'{move}: pick and place (a slide would hit a neighbour: {clear * 1000:.1f} mm)')
            ok = node.run_transfers([(b.centre_b(o), b.centre_b(d))], name + ' (pick and place)')
        if ok and promote:
            ok = node.run_transfers(promotion_transfers(b, d, g.bin_used, colour_, g.reserve_used[colour_]),
                                    name + ' promotion')
    if ok:
        g.bin_used += len(move.captured) + (1 if promote else 0)
        if promote:
            g.reserve_used[colour_] += 1
        g.apply(move)
    return ok


def main(args=None):
    rclpy.init(args=args)
    argv = rclpy.utilities.remove_ros_args(sys.argv)[1:]
    node = ChallengeNode()
    code = 1
    try:
        if not argv:
            print(__doc__)
        elif argv[0] == 'game' and len(argv) >= 2 and argv[1] != 'robot':     # no arm motion
            code = game_command(node, argv[1:])
        elif not node.wait_ready():
            pass
        elif argv[0] not in ('where',) and not node.open_session():     # FR-01 before any motion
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
            sq, h = argv[1].lower(), float(argv[2])
            if node.go_home():
                plan = plan_goto(node.board, node.cfg, sq, h, home_q(node.board, node.cfg))
                code = 0 if node.execute(plan, f'goto {sq} {h}') else 1
                T = tcp_from_q(node.q, node.cfg)
                p_b = (np.linalg.inv(node.board.T) @ T)[:3, 3]
                print(f'TCP board (measured) {np.round(p_b * 1000, 1).tolist()} mm, commanded height {h * 1000:.1f} mm')
        elif argv[0] in ('capture', 'transfer') and len(argv) >= 3:
            b = node.board
            words = [w.lower() for w in argv[1:]]
            promote = '--promote' in words
            words = [w for w in words if w != '--promote']
            if argv[0] == 'capture':                    # P2 chain, then P3 removal / promotion
                transfers, captured = capture_transfers(b, node.cfg, words, promote)
                name = 'capture ' + '-'.join(words) + (' promote' if promote else '')
                print(f'captured: {captured}')
            else:                                       # pick and place: square, binK, reserve_wK, reserve_bK
                def where(w):
                    if w.startswith('bin'):
                        return b.bin_slot(int(w[3:] or 0))
                    if w.startswith('reserve_'):
                        return b.reserve[w[8]][int(w[9:] or 0)]
                    return b.centre_b(w)
                transfers = [(where(words[0]), where(words[1]))]
                name = f'transfer {words[0]} {words[1]}'
            code = 0 if node.run_transfers(transfers, name) else 1
        elif argv[0] == 'home':
            code = 0 if node.go_home() else 1
        elif argv[0] == 'slide' and len(argv) == 3:
            code = 0 if node.slide(argv[1].lower(), argv[2].lower()) else 1
        elif argv[0] == 'game' and len(argv) >= 2:
            code = game_command(node, argv[1:])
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
