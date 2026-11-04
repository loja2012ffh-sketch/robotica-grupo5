"""Um XArmAPI falso para testar safe_session() sem robo: regista as chamadas, devolve
codigo 0 e guarda o estado do modo reduzido."""


class FakeArm:
    def __init__(self, ip, fail=None, reduced_ok=True, collision_sensitivity=3, **kwargs):
        self.ip, self.kwargs = ip, kwargs
        self.calls = []
        self.fail = fail or {}                  # nome -> codigo a devolver
        self.reduced_ok = reduced_ok
        self.connected = True
        self.error_code = self.warn_code = 0
        self.collision_sensitivity = collision_sensitivity
        self.mode, self.state, self.default_is_radian = 0, 2, False
        self._rm = {'on': False, 'tcp': 1000, 'joint': 180, 'boundary': [0] * 6}
        self.angles = [0.0] * 6

    def _ret(self, name, *args, **kwargs):
        self.calls.append((name, args, kwargs))
        return self.fail.get(name, 0)

    def __getattr__(self, name):                # qualquer outro comando: codigo 0
        if name.startswith(('set_', 'clean_', 'motion_', 'open_', 'close_', 'stop_', 'move_')):
            return lambda *a, **k: self._ret(name, *a, **k)
        raise AttributeError(name)

    def set_reduced_max_tcp_speed(self, v):
        self._rm['tcp'] = v
        return self._ret('set_reduced_max_tcp_speed', v)

    def set_reduced_max_joint_speed(self, v):
        self._rm['joint'] = v
        return self._ret('set_reduced_max_joint_speed', v)

    def set_reduced_tcp_boundary(self, b):
        self._rm['boundary'] = list(b)
        return self._ret('set_reduced_tcp_boundary', b)

    def set_reduced_mode(self, on):
        self._rm['on'] = bool(on) and self.reduced_ok
        return self._ret('set_reduced_mode', on)

    def get_reduced_states(self):
        self.calls.append(('get_reduced_states', (), {}))
        rm = self._rm
        return 0, [rm['on'], rm['boundary'], rm['tcp'], rm['joint'], [0] * 14, True, False]

    def set_servo_angle(self, angle=None, **kwargs):
        code = self._ret('set_servo_angle', angle=angle, **kwargs)
        if code == 0:
            self.angles = list(angle)
        return code

    def get_servo_angle(self):
        self.calls.append(('get_servo_angle', (), {}))
        return 0, self.angles + [0.0]

    def disconnect(self):
        self.calls.append(('disconnect', (), {}))
        self.connected = False

    def names(self):
        return [c[0] for c in self.calls]
