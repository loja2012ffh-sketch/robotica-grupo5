"""Medicoes para a Parte A.2 do LW1, no Gazebo: roda uma junta de cada vez e regista
os angulos de junta (/joint_states) e a pose de link_eef em link_base (tf).

So le os angulos e a pose do end-effector: nao le o URDF nem nada do modelo.

Dentro do container, com `lab sim-lite` a correr noutro terminal:

    python3 ~/shared/dh_medicao/measure_dh.py

Escreve ~/shared/dh_medicao/medicoes.csv; depois:

    python3 ~/shared/dh_medicao/dh_from_measurements.py ~/shared/dh_medicao/medicoes.csv

Apenas para o Gazebo: no robo real, as medicoes fazem-se a mao (UFACTORY Studio).
"""

import csv
import os
import time

import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import JointState
from tf2_ros import Buffer, TransformListener
from trajectory_msgs.msg import JointTrajectoryPoint

JOINT_NAMES = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6']
ACTION = '/lite6_traj_controller/follow_joint_trajectory'
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'medicoes.csv')

# Angulos (graus) de cada junta, rodada sozinha a partir de q = 0.
# A junta 3 so vai ate -3.5 graus para baixo: so angulos positivos.
SWEEPS = {
    1: [-30, -15, 15, 30],
    2: [-30, -15, 15, 30],
    3: [10, 20, 30, 45],
    4: [-45, -20, 20, 45],
    5: [-45, -20, 20, 45],
    6: [-60, -30, 30, 60],
}
# Configuracoes quaisquer para validar a tabela no fim (graus).
VALIDATION = [
    [20, 30, 60, 10, 50, -20],
    [-40, 10, 80, -30, 40, 60],
    [60, -10, 40, 45, -30, 90],
    [-90, 45, 100, 0, 70, -45],
    [120, 20, 30, -60, 20, 30],
]


def matrix(ts):
    t, q = ts.transform.translation, ts.transform.rotation
    x, y, z, w = q.x, q.y, q.z, q.w
    T = np.eye(4)
    T[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    T[:3, 3] = (t.x, t.y, t.z)
    return T


class Measure(Node):
    def __init__(self):
        super().__init__('measure_dh')
        self.q = None
        self.create_subscription(JointState, '/joint_states', self.on_state, 100)
        self.tf = Buffer()
        self.tf_listener = TransformListener(self.tf, self)
        self.action = ActionClient(self, FollowJointTrajectory, ACTION)

    def on_state(self, msg):
        index = {n: i for i, n in enumerate(msg.name)}
        if all(n in index for n in JOINT_NAMES):
            self.q = np.array([msg.position[index[n]] for n in JOINT_NAMES])

    def spin_for(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.05)

    def move_to(self, q_deg):
        q = np.radians(q_deg)
        duration = max(2.0, float(np.max(np.abs(q - self.q))) / 0.5)
        point = JointTrajectoryPoint()
        point.positions = [float(v) for v in q]
        point.velocities = [0.0] * 6
        sec = int(duration)
        point.time_from_start = Duration(sec=sec, nanosec=int((duration - sec) * 1e9))
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = JOINT_NAMES
        goal.trajectory.points = [point]
        future = self.action.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, future)
        handle = future.result()
        if not handle.accepted:
            raise RuntimeError('goal rejected')
        result = handle.get_result_async()
        rclpy.spin_until_future_complete(self, result)
        self.spin_for(1.0)                  # parado, e tf atualizado

    def sample(self, label):
        T = matrix(self.tf.lookup_transform('link_base', 'link_eef', Time()))
        row = {'label': label}
        row.update({f'q{i + 1}': float(self.q[i]) for i in range(6)})
        row.update({f'T{i + 1}{j + 1}': float(T[i, j]) for i in range(4) for j in range(4)})
        p = T[:3, 3] * 1000
        print(f'  {label:<5} q = {np.round(np.degrees(self.q), 2)} deg   p = {np.round(p, 2)} mm')
        return row


def main():
    rclpy.init()
    node = Measure()
    print('a espera do controlador e de /joint_states ...')
    node.action.wait_for_server()
    while node.q is None:
        rclpy.spin_once(node, timeout_sec=0.1)
    node.spin_for(1.0)

    rows = []
    home = [0.0] * 6
    try:
        node.move_to(home)
        rows.append(node.sample('home'))
        for j, angles in SWEEPS.items():
            for a in angles:
                q = list(home)
                q[j - 1] = a
                node.move_to(q)
                rows.append(node.sample(f'J{j}'))
            node.move_to(home)
        for k, q in enumerate(VALIDATION, start=1):
            node.move_to(q)
            rows.append(node.sample(f'V{k}'))
        node.move_to(home)
    finally:
        if rows:
            with open(OUT, 'w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
            print(f'\nescrito: {OUT}')
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
