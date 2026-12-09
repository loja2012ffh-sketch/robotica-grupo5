# xarm_description: the lab's copy (group 5)

Copy of `xarm_description` from the image (`/opt/xarm_ws/src/xarm_ros2/xarm_description`), kept
here so that it shadows the image's package once built (`lab build`). Changes:

| File | Change |
|---|---|
| `urdf/gripper/uflite_gripper.ros2_control.xacro` | `finger_joint2` added (state interfaces only): it mimics `finger_joint1` in the URDF, and gz_ros2_control drives it as a mimic joint. Upstream relies on a Gazebo-classic mimic plugin that does not load in Gazebo Harmonic, so the second finger never moved. |
| `urdf/gripper/uflite_gripper.urdf.xacro` | gripper collisions: shell = disc + box, and two boxes per finger (body + pad), measured from `shell.stl`, `finger1.stl`, `finger2.stl`, instead of the meshes. With the meshes, bullet-featherstone kept the fingers ~7 mm off the board and the pieces, and kicked and spun the pushed pieces. |
| `urdf/gripper/uflite_gripper.urdf.xacro` | finger joints: effort limit 20 N (upstream 5 N), so the simulated grip holds the piece. |
| `urdf/gripper/uflite_gripper.gazebo.xacro` | fingers: friction `mu1` = `mu2` = 2.0. The box fingers close on the top ~5 mm of the piece's peg; with the default friction and 5 N the piece fell when lifted. |
| `urdf/gripper/uflite_gripper.gazebo.xacro` | one `DetachableJoint` per piece (24, model names of `lite6_checkers`): topics `/g5/attach/<model>`, `/g5/detach/<model>` (`gz.msgs.Empty`). In simulation `lite6_challenge` attaches the piece when the gripper closes on it and detaches it when it opens, because the contact grip does not hold the piece. The plugin attaches on load, so the node detaches all pieces when it starts. |

See also `../xarm_controller/config/lite_gripper_controllers.yaml` (new file).
To go back to upstream, delete this folder and run `lab build`.
