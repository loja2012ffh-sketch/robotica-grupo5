"""Analise E.3 do LW3 (ferramenta do grupo): segue a circunferencia enviando, em cada periodo, a
solucao da cinematica inversa do LW2 para T_d(t_k), em vez de integrar velocidades.

Mesmo comportamento e mesmos topicos do vel_node (moving_to_start, running, done), para o
lw3_regista.py servir igual. Em cada periodo envia select_solution(inverse_kinematics(T_d(t_k)),
q), a atingir em dt; nao ha limite de velocidade nem verificacao de singularidade: o alvo e o
que a IK der. Em C1, C2 e na circunferencia propria cada ponto tem uma unica solucao dentro das
gamas (a do pulso virado tem q4 = +-180 deg, fora de +-178.2 deg), por isso nao ha mudanca de
configuracao; numa circunferencia em que a solucao mais proxima mude de ramo, o alvo salta
dezenas de graus num periodo e as velocidades comandadas disparam.

    python3 ~/shared/lw3/lw3_ik_segue.py --ros-args -p use_sim_time:=true -p circle:=C1 -p laps:=3

So no Gazebo.
"""

import sys

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException

from lite6_ik.inverse_kinematics import inverse_kinematics, select_solution
from lite6_velocity import velocity_control as vc


class IkFollower(vc.VelocityNode):
    """VelocityNode cujo passo de controlo envia a solucao da IK em vez de q + dt*qdot."""

    def on_timer(self):
        if self.q is None:
            return
        if self.state == 'moving_to_start':
            return super().on_timer()
        if self.state != 'running':
            return
        t = self.now() - self.t0
        if t >= self.duration:
            self.set_state('done', f'{self.laps} laps in {t:.2f} s')
            return
        T_d, _ = vc.circle_reference(t, self.c, self.r, self.alpha_dot)
        self.publish_reference(T_d)
        q_next = select_solution(inverse_kinematics(T_d), self.q)
        if q_next is None:
            self.set_state('unreachable', f'sem solucao executavel a t = {t:.2f} s')
            return
        dq = (q_next - self.q) / self.dt
        if np.abs(dq).max() > 1.0:
            self.get_logger().warn(f'salto: |qdot| = {np.abs(dq).max():.2f} rad/s a t = {t:.2f} s')
        self.send(q_next, self.dt)


def main():
    rclpy.init(args=sys.argv)
    node = IkFollower()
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
