#!/bin/bash
# Grasp campaign (PR-07 / PR-01 / PR-02, simulation): move one piece back and forth between two
# squares with `challenge transfer`, N times, and record after each attempt where the piece is
# (from Gazebo), whether it reached the destination, and the placement error.
#   bash ~/shared/challenge/grasp_campaign.sh white_c3 e5 d4 20

MODEL=${1:-white_c3}; A=${2:-e5}; B=${3:-d4}; N=${4:-20}
OUT=~/shared/challenge/registos/grasp_campaign_$(date +%Y%m%d_%H%M%S).csv
source /opt/ros/jazzy/setup.bash; source ~/dev_ws/install/setup.bash

# board frame of the Gazebo board (centre -0.20, -0.74, yaw -90 deg): x_b = -(wy + 0.74), y_b = wx + 0.20
pose_b() {
  gz model -m "$MODEL" -p 2>/dev/null | grep -A1 'XYZ' | tail -1 | tr -d '[]' |
    awk '{printf "%.5f %.5f %.5f", -($2 + 0.74), $1 + 0.20, $3 - 1.025}'
}
centre() {  # square -> board x y
  python3 -c "s='$1'; i='abcdefgh'.index(s[0]); j=int(s[1])-1; print((j-3.5)*0.03, (3.5-i)*0.03)"
}
echo "attempt,src,dst,exit,x_b,y_b,z_b,err_mm,reached" > "$OUT"
src=$A; dst=$B
for k in $(seq 1 "$N"); do
  ros2 run lite6_challenge challenge transfer "$src" "$dst" --ros-args -p use_sim_time:=true > /tmp/campaign_$k.log 2>&1
  rc=$?
  read -r x y z <<< "$(pose_b)"
  read -r cx cy <<< "$(centre "$dst")"
  err=$(python3 -c "import math; print(round(1000*math.hypot($x-($cx), $y-($cy)), 2))")
  reached=$(python3 -c "print(int($err < 10 and abs($z) < 0.003))")
  echo "$k,$src,$dst,$rc,$x,$y,$z,$err,$reached" | tee -a "$OUT"
  if [ "$reached" = "1" ]; then t=$src; src=$dst; dst=$t; fi   # failed: try the same move again
done
echo "written $OUT"
