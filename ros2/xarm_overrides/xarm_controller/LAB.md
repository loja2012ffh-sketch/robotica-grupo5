# xarm_controller: the lab's copy (group 5)

Copy of `xarm_controller` from the image, kept here so that it shadows the image's package once
built (`lab build`). One addition: `config/lite_gripper_controllers.yaml`, the configuration of
`lite_gripper_traj_controller` that `add_gripper:=true` spawns for the Lite 6 and that upstream
does not ship (the spawner failed: "The 'type' param was not defined").
