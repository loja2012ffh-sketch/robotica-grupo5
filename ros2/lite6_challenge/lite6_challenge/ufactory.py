"""Real Lite 6, through the services of the xarm_api driver that `lab real` starts.

    FR-01  open(): errors cleared, reduced mode and TCP boundary set and read back, TCP load,
           motion enabled, servo mode (the one the ros2_control hardware streams in), ready state
    P1     gripper(close): the Lite 6 gripper (open/close_lite6_gripper, no position feedback)
    FR-07  fault(): the controller error code of /ufactory/robot_states, read during every motion

The gripper and reduced-mode services are off in the driver by default: start the driver with
config/ufactory_services.yaml (see the README), or open() stops and says which one is missing.
The same commands as LW0 (lite6/session.py), in the units of the driver (is_radian=true).
"""

import math
import time

import rclpy

SERVO_MODE = 1          # the mode uf_robot_hardware streams joint positions in
READY = 0               # set_state: ready to move
CONTROLLER = 'lite6_traj_controller'


class SessionError(RuntimeError):
    """A service is missing, timed out, or returned a code other than 0."""


class UFactory:
    def __init__(self, node, cfg):
        from xarm_msgs.msg import RobotMsg
        self.node, self.cfg = node, cfg
        s = cfg['session']
        self.ns = '/' + s['ns'].strip('/')
        self.timeout = float(s.get('service_timeout', 5.0))
        self.clients = {}
        self.calls = []                 # (service, request, ret) of this command: logged (T-14)
        self.state = None               # last xarm_msgs/RobotMsg
        node.create_subscription(RobotMsg, f'{self.ns}/robot_states', self.on_state, 10)

    def on_state(self, msg):
        self.state = msg

    def log(self, text):
        self.node.get_logger().info(text)

    # --- services ------------------------------------------------------------------
    def call(self, name, srv, check=True, **fields):
        cli = self.clients.get(name)
        if cli is None:
            cli = self.clients[name] = self.node.create_client(srv, f'{self.ns}/{name}')
        if not cli.wait_for_service(timeout_sec=self.timeout):
            raise SessionError(f'service {self.ns}/{name} not available: driver started without '
                               f'extra_robot_api_params_path:=.../config/ufactory_services.yaml?')
        future = cli.call_async(srv.Request(**fields))
        rclpy.spin_until_future_complete(self.node, future, timeout_sec=self.timeout)
        if not future.done():
            raise SessionError(f'{self.ns}/{name}: no answer in {self.timeout:.0f} s')
        res = future.result()
        self.calls.append((name, fields, int(res.ret)))
        self.log(f'{name} {fields or ""} -> ret {res.ret} {res.message}')
        if check and res.ret != 0:
            raise SessionError(f'{name} {fields or ""} returned {res.ret} ({res.message}); '
                               f'controller error {self.error_code()}')
        return res

    def error_code(self):
        return None if self.state is None else int(self.state.err)

    def fault(self):
        """Controller error or state that stops motion (FR-07), or None."""
        st = self.state
        if st is None:
            return None
        if st.err != 0:
            return f'controller error C{st.err}'
        if st.state >= 4:
            return f'controller state {st.state} (4 stopped, 5 configuration changed)'
        return None

    # --- trajectory controller ------------------------------------------------------
    def _manager(self, name, srv, **fields):
        cli = self.clients.get(name)
        if cli is None:
            cli = self.clients[name] = self.node.create_client(srv, f'/controller_manager/{name}')
        if not cli.wait_for_service(timeout_sec=self.timeout):
            raise SessionError(f'/controller_manager/{name} not available (lab real running?)')
        future = cli.call_async(srv.Request(**fields))
        rclpy.spin_until_future_complete(self.node, future, timeout_sec=self.timeout)
        if not future.done():
            raise SessionError(f'/controller_manager/{name}: no answer in {self.timeout:.0f} s')
        return future.result()

    def controller_active(self):
        from controller_manager_msgs.srv import ListControllers
        return any(c.name == CONTROLLER and c.state == 'active'
                   for c in self._manager('list_controllers', ListControllers).controller)

    def ensure_controller(self, settle=0.0):
        """The driver deactivates the trajectory controller when it sees the robot leave the ready state
        (setting up the session does that for an instant) and does not always reactivate it: a
        trajectory sent then is ignored. Wait `settle` for the driver, then activate it if needed."""
        from controller_manager_msgs.srv import SwitchController
        end = time.monotonic() + settle
        while time.monotonic() < end:
            rclpy.spin_once(self.node, timeout_sec=0.05)
        if self.controller_active():
            return
        self._manager('switch_controller', SwitchController, activate_controllers=[CONTROLLER],
                      strictness=SwitchController.Request.BEST_EFFORT)
        end = time.monotonic() + 0.5
        while time.monotonic() < end:
            rclpy.spin_once(self.node, timeout_sec=0.05)
        if not self.controller_active():
            raise SessionError(f'{CONTROLLER} is not active and could not be activated: restart lab real')
        self.log(f'{CONTROLLER} was inactive: activated')

    # --- FR-01 ---------------------------------------------------------------------
    def is_open(self):
        """The safe session is already on: reduced mode, servo mode, ready, no error."""
        from xarm_msgs.srv import GetInt16
        end = time.monotonic() + 1.0
        self.state = None
        while self.state is None and time.monotonic() < end:
            rclpy.spin_once(self.node, timeout_sec=0.05)
        if self.state is None or self.fault() or self.state.mode != SERVO_MODE:
            return False
        return self.call('get_reduced_mode', GetInt16).data == 1

    def open(self, force=False):
        """Safe session; raises SessionError (and nothing moves) if any step fails.

        If it is already on, it is checked and left alone (force: set up again)."""
        if not force and self.is_open():
            self.ensure_controller()
            self.log('safe session already open: reduced mode on, servo mode, ready, controller active')
            return 0.0
        from xarm_msgs.srv import (Call, GetInt16, SetFloat32, SetInt16, SetInt16ById,
                                   SetInt16List, SetTcpLoad)
        s = self.cfg['session']
        rm = s['reduced_mode']
        t0 = time.monotonic()
        self.call('clean_warn', Call)
        self.call('clean_error', Call)
        # limits before the servos are enabled
        self.call('set_reduced_max_joint_speed', SetFloat32, data=math.radians(float(rm['max_joint_speed_deg_s'])))
        self.call('set_reduced_max_tcp_speed', SetFloat32, data=float(rm['max_tcp_speed_mm_s']))
        self.call('set_reduced_tcp_boundary', SetInt16List, datas=[int(v) for v in rm['tcp_boundary_mm']])
        self.call('set_fence_mode', SetInt16, data=1)
        self.call('set_reduced_mode', SetInt16, data=1)
        on = self.call('get_reduced_mode', GetInt16).data
        if on != 1:
            raise SessionError(f'reduced mode reads {on} after set_reduced_mode(1)')
        try:                                # a stop must not switch the gripper off: it would drop the mark
            self.call('config_tgpio_reset_when_stop', SetInt16, data=0)
        except SessionError as e:
            self.node.get_logger().warn(f'a stop may open the gripper: {e}')
        self.call('motion_enable', SetInt16ById, id=8, data=1)
        self.call('set_mode', SetInt16, data=SERVO_MODE)
        self.call('set_state', SetInt16, data=READY)
        load = s['tcp_load']                # refused (code 9) in the stopped state: only after set_state(0)
        self.call('set_tcp_load', SetTcpLoad, weight=float(load['weight_kg']),
                  center_of_gravity=[float(v) for v in load['center_of_gravity_mm']])
        self.call('set_state', SetInt16, data=READY)
        end = time.monotonic() + 2.0                        # the controller reports the new state
        while time.monotonic() < end:
            rclpy.spin_once(self.node, timeout_sec=0.05)
            st = self.state
            if st is not None and st.mode == SERVO_MODE and st.state < 4 and st.err == 0:
                break
        problem = self.fault() if self.state is not None else 'no robot_states from the driver'
        if problem is None and self.state.mode != SERVO_MODE:
            problem = f'mode {self.state.mode}, expected {SERVO_MODE}'
        if problem:
            raise SessionError(f'not ready after the session: {problem}')
        self.ensure_controller(settle=1.5)
        self.log(f'safe session open in {time.monotonic() - t0:.2f} s: reduced mode on '
                 f'({rm["max_joint_speed_deg_s"]} deg/s, {rm["max_tcp_speed_mm_s"]} mm/s, '
                 f'boundary {list(rm["tcp_boundary_mm"])} mm), servo mode, ready')
        return time.monotonic() - t0

    def servo_angles(self, timeout=0.3):
        """Joint angles (rad) asked to the controller now, or None. While the driver deactivates the
        trajectory controller (about 1 s after a stop) /joint_states repeats the last angles."""
        from xarm_msgs.srv import GetFloat32List
        cli = self.clients.get('get_servo_angle')
        if cli is None:
            cli = self.clients['get_servo_angle'] = self.node.create_client(GetFloat32List, f'{self.ns}/get_servo_angle')
        if not cli.wait_for_service(timeout_sec=timeout):
            return None
        future = cli.call_async(GetFloat32List.Request())
        rclpy.spin_until_future_complete(self.node, future, timeout_sec=timeout)
        if not future.done() or future.result().ret != 0:
            return None
        return [float(v) for v in future.result().datas[:6]]

    # --- gripper ------------------------------------------------------------------
    def gripper(self, close, hold=False):
        """Open or close the Lite 6 gripper (no position feedback) and wait. Its motor pushes until it
        is told to stop: it is left on only to hold a mark (hold)."""
        from xarm_msgs.srv import Call
        self.call('close_lite6_gripper' if close else 'open_lite6_gripper', Call)
        end = time.monotonic() + float(self.cfg['gripper']['real_time'])
        while time.monotonic() < end:
            rclpy.spin_once(self.node, timeout_sec=0.05)
        if not (close and hold):
            self.call('stop_lite6_gripper', Call)
        return self.fault() is None

    def gripper_stop(self):
        from xarm_msgs.srv import Call
        self.call('stop_lite6_gripper', Call)
