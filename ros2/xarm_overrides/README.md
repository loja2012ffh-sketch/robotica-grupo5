# Alterações aos pacotes xarm (simulação, grupo 5)

Só os ficheiros alterados de `xarm_description` e `xarm_controller` (as cópias completas têm as
malhas, 85 MB). Para os usar no `dev_ws` do laboratório:

```bash
cp -r /opt/xarm_ws/src/xarm_ros2/xarm_description  ~/dev_ws/src/
cp -r /opt/xarm_ws/src/xarm_ros2/xarm_controller   ~/dev_ws/src/
cp -r xarm_overrides/xarm_description/* ~/dev_ws/src/xarm_description/
cp -r xarm_overrides/xarm_controller/*  ~/dev_ws/src/xarm_controller/
```

e depois `lab build` e reiniciar a simulação. O que muda e porquê está em cada `LAB.md`:
controlador da garra Lite, `finger_joint2`, colisões primitivas da garra, atrito e força dos
dedos, e uma `DetachableJoint` por peça (pega simulada, `lite6_challenge/sim_attach.py`).
Nada disto é usado no robô real.
