"""Registo de uma execucao do LW3 (ferramenta do grupo, fora do pacote lite6_velocity).

Corre ao lado do vel_node e grava, a 100 Hz no relogio do no (use_sim_time no Gazebo):
  * o estado do vel_node (/lite6_vel/status) e a pose desejada (/lite6_vel/reference);
  * os angulos e as velocidades de junta (/joint_states);
  * a pose medida de link_eef em link_base pelo tf;
  * no robo, a pose reportada pelo controlador (/ufactory/robot_states, offset do TCP removido).
Para sozinho 1 s depois de done / singular / too_fast / unreachable (ou com Ctrl+C) e escreve
~/shared/lw3/registos/<nome>.csv. Os parametros da circunferencia vao em todas as linhas, para
o lw3_metricas.py.

Gazebo (lancar ANTES do vel_node):
    python3 ~/shared/lw3/lw3_regista.py --ros-args -p use_sim_time:=true -p nome:=C1_fechada -p circle:=C1
Robo:
    python3 ~/shared/lw3/lw3_regista.py --ros-args -p robot:=real -p nome:=C1_fechada_real -p circle:=C1
Circunferencia propria: -p center:="[0.22, -0.10, 0.20]" -p radius:=0.05 em vez de circle.
"""

import csv
import math
import os
import sys

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener

from lite6_kinematics.checking import (controller_eef_pose, pose_stamped_to_matrix,
                                       transform_stamped_to_matrix)

JOINT_NAMES = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6']
FINAL = ('done', 'singular', 'too_fast', 'unreachable')


def _flat(prefix, T):
    out = {f'{prefix}_x': T[0, 3], f'{prefix}_y': T[1, 3], f'{prefix}_z': T[2, 3]}
    out.update({f'{prefix}_r{i + 1}{j + 1}': T[i, j] for i in range(3) for j in range(3)})
    return out


class Recorder(Node):
    def __init__(self):
        super().__init__('lw3_recorder')
        self.declare_parameter('nome', 'registo')
        self.declare_parameter('robot', 'sim')
        self.declare_parameter('circle', 'C1')
        self.declare_parameter('center', [0.0, 0.0, 0.0])
        self.declare_parameter('radius', 0.0)
        self.declare_parameter('alpha_dot', math.pi / 2)
        self.declare_parameter('rate', 100.0)
        self.declare_parameter('out_dir', os.path.expanduser('~/shared/lw3/registos'))
        p = lambda n: self.get_parameter(n).value                       # noqa: E731
        self.name, self.robot = str(p('nome')), str(p('robot'))
        if float(p('radius')) > 0.0:
            self.c, self.r, self.circle = np.asarray(p('center'), float), float(p('radius')), 'propria'
        else:
            from lite6_velocity.velocity_control import load_circle
            self.circle = str(p('circle'))
            self.c, self.r = load_circle(self.circle)
        self.alpha_dot = float(p('alpha_dot'))
        self.out_dir = str(p('out_dir'))

        self.status, self.t_final, self.started = 'waiting', None, False
        self.js, self.ref, self.robot_msg = None, None, None
        self.rows = []
        self.tf = Buffer()
        self.tf_listener = TransformListener(self.tf, self)
        self.create_subscription(JointState, '/joint_states', self.on_js, 100)
        self.create_subscription(PoseStamped, '/lite6_vel/reference', self.on_ref, 10)
        self.create_subscription(String, '/lite6_vel/status', self.on_status,
                                 QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        if self.robot == 'real':
            from xarm_msgs.msg import RobotMsg
            self.create_subscription(RobotMsg, '/ufactory/robot_states', self.on_robot, 10)
        self.create_timer(1.0 / float(p('rate')), self.on_timer)
        self.t_created = None           # definido no primeiro tick, quando o relogio ja e valido
        self.get_logger().info(f'a registar {self.name} ({self.robot}), circunferencia {self.circle} '
                               f'c={np.round(self.c, 3).tolist()} r={self.r}')

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_js(self, msg):
        self.js = msg

    def on_ref(self, msg):
        self.ref = msg

    def on_robot(self, msg):
        self.robot_msg = msg

    def on_status(self, msg):
        if self.t_created is None or self.now() - self.t_created < 1.0:
            # historico guardado (TRANSIENT_LOCAL) de um vel_node antigo: chega todo de uma vez
            self.get_logger().warn(f'estado antigo ignorado: {msg.data} (ha um vel_node anterior aberto?)')
            return
        if msg.data == 'moving_to_start':
            self.started = True
        elif not self.started:
            # estado guardado (TRANSIENT_LOCAL) de um vel_node anterior que ficou aberto
            self.get_logger().warn(f'estado antigo ignorado: {msg.data} (fechar o vel_node anterior)')
            return
        self.status = msg.data
        self.get_logger().info(f'estado: {msg.data}')
        if msg.data in FINAL and self.t_final is None:
            self.t_final = self.now()

    def on_timer(self):
        if self.t_created is None:
            self.t_created = self.now()
        if self.js is None:
            return
        idx = {n: k for k, n in enumerate(self.js.name)}
        if not all(n in idx for n in JOINT_NAMES):
            return
        row = {'t': self.now(), 'status': self.status, 'robot': self.robot, 'circle': self.circle,
               'c_x': self.c[0], 'c_y': self.c[1], 'c_z': self.c[2], 'radius': self.r,
               'alpha_dot': self.alpha_dot}
        row.update({f'q{i + 1}': self.js.position[idx[n]] for i, n in enumerate(JOINT_NAMES)})
        vel = self.js.velocity if len(self.js.velocity) == len(self.js.name) else None
        row.update({f'qd{i + 1}': (vel[idx[n]] if vel else float('nan')) for i, n in enumerate(JOINT_NAMES)})
        try:
            T = transform_stamped_to_matrix(self.tf.lookup_transform('link_base', 'link_eef', Time()))
            row.update(_flat('tf', T))
        except Exception:
            row.update(_flat('tf', np.full((4, 4), np.nan)))
        if self.ref is not None:
            row.update({f'ref_{k}': v for k, v in
                        zip('xyz', pose_stamped_to_matrix(self.ref)[:3, 3])})
        if self.robot_msg is not None:
            row.update(_flat('ctrl', controller_eef_pose(self.robot_msg.pose, self.robot_msg.offset)))
        self.rows.append(row)
        if self.t_final is not None and self.now() - self.t_final > 1.0:
            raise SystemExit(0)

    def write(self):
        if not self.rows:
            print('nada registado')
            return
        os.makedirs(self.out_dir, exist_ok=True)
        path = os.path.join(self.out_dir, f'{self.name}.csv')
        keys = []
        for r in self.rows:
            keys += [k for k in r if k not in keys]
        with open(path, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(self.rows)
        print(f'escrito: {path} ({len(self.rows)} linhas, estado final {self.status})')


def main():
    rclpy.init(args=sys.argv)
    node = Recorder()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException, SystemExit):
        pass
    finally:
        node.write()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
