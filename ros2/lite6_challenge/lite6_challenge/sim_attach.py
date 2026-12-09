"""Simulated grasp (Gazebo only): hold the piece with a fixed joint while the gripper is closed.

The contact grip of the simulated Lite gripper on the piece's peg does not hold (bullet-featherstone),
so src/xarm_description gives the robot one DetachableJoint per piece, driven by gz.msgs.Empty on
/g5/attach/<model> and /g5/detach/<model>. The plugin attaches every piece when it loads, so all of
them are detached when this starts. The piece to attach is the one under the finger tips when the
gripper has closed on a peg (the FR-09 check on the finger opening still runs first).
On the robot set gripper.sim_attach: false.
"""

import time

import numpy as np

PIECES = ['white_a1', 'white_c1', 'white_e1', 'white_g1', 'white_b2', 'white_d2', 'white_f2', 'white_h2',
          'white_a3', 'white_c3', 'white_e3', 'white_g3', 'black_b6', 'black_d6', 'black_f6', 'black_h6',
          'black_a7', 'black_c7', 'black_e7', 'black_g7', 'black_b8', 'black_d8', 'black_f8', 'black_h8']


def _T(p):
    x, y, z, w = p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w
    T = np.eye(4)
    T[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    T[:3, 3] = [p.position.x, p.position.y, p.position.z]
    return T


class SimAttach:
    def __init__(self, logger, tool_length, radius, world='default', robot='UF_ROBOT', link='link6'):
        from gz.msgs10.empty_pb2 import Empty
        from gz.msgs10.pose_v_pb2 import Pose_V
        from gz.transport13 import Node
        self.log, self.Empty = logger, Empty
        self.tool_length, self.radius = tool_length, radius
        self.robot, self.link = robot, link
        self.poses = {}
        self.node = Node()
        self.node.subscribe(Pose_V, f'/world/{world}/dynamic_pose/info', self._on_poses)
        self.pub = {(k, n): self.node.advertise(f'/g5/{k}/{n}', Empty) for n in PIECES for k in ('attach', 'detach')}
        self.held = None
        time.sleep(0.5)                                 # gz transport discovery before the first publish
        for n in PIECES:
            self.pub[('detach', n)].publish(Empty())
        self.log.info('simulation: every piece detached from the gripper')

    def _on_poses(self, msg):
        for p in msg.pose:
            if p.name in (self.robot, self.link) or p.name in PIECES:
                self.poses[p.name] = _T(p)

    def tips(self):
        """Finger tips in the world (link poses in dynamic_pose are relative to the model)."""
        if self.robot not in self.poses or self.link not in self.poses:
            return None
        return (self.poses[self.robot] @ self.poses[self.link] @ np.array([0.0, 0.0, self.tool_length, 1.0]))[:3]

    def attach(self):
        """Attach the piece under the tips; its name, or None."""
        tip = self.tips()
        if tip is None:
            self.log.error('simulation: no gripper pose from Gazebo, nothing attached')
            return None
        best, dist = None, np.inf
        for n in PIECES:
            if n in self.poses:
                p = self.poses[n][:3, 3]
                d = float(np.hypot(*(p[:2] - tip[:2])))
                if d < dist and abs(p[2] - tip[2]) < 0.03:
                    best, dist = n, d
        if best is None or dist > self.radius:
            self.log.error(f'simulation: no piece under the tips (nearest {best}, {dist * 1000:.1f} mm)')
            return None
        self.pub[('attach', best)].publish(self.Empty())
        self.held = best
        self.log.info(f'simulation: {best} attached ({dist * 1000:.1f} mm from the tips)')
        return best

    def detach(self):
        if self.held:
            self.pub[('detach', self.held)].publish(self.Empty())
            self.log.info(f'simulation: {self.held} detached')
            self.held = None
