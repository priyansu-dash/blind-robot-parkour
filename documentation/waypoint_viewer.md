# Interactive waypoint simulator

From the project folder:

```powershell
python scripts/simulate.py --type waypoint --checkpoint "logs/a1_waypoint_v1/20261025_212847/ckpt_001600.pt"
```

The window has a top-down map on the left and the synchronized 3D robot on the right. The blue dot and heading arrow represent the robot. The solid blue trail shows actual movement; dashed lines show the planned route. Orange identifies the active goal; green goals have been reached. Goal circles show the checkpoint's acceptance radius. Positions are world coordinates in metres, with +X right and +Y up.

- Click to replace the remaining route with one goal at that location.
- Shift-click to append a waypoint to the route.
- Press Run / Pause, or Space, to start or pause physics. New goals can be chosen while moving.
- Restore saved course reloads the original trained course and resets the robot.
- Reset robot restarts the current route from the original spawn.
- Fit map fits the route and actual trail into the map.

The simulation starts paused. Reaching the destination pauses at the current pose, preserving the result. Clicking another goal then pressing Run begins a new task at that same pose. A physical fall, heading failure, or time limit pauses and requires Reset; failed episodes do not silently restart. Closing the window releases the renderer and simulator.

This mode requires a waypoint-trained checkpoint. It restores the saved environment and network configuration, including the 47-value observation layout and CPG frequency. --freq explicitly overrides the saved frequency; --cmd_vel overrides the speed command. Observation noise and random pushes are disabled for this viewer. Other saved domain randomization settings remain active.

Clicks update the environment's waypoint list and refresh the policy input immediately. They do not teleport, rotate, or otherwise move the robot. The same trained policy still produces its joint actions. Arbitrary clicked destinations are new navigation tests: the checkpoint was trained on a gentle three-goal route, so goals behind the robot and sharp turns can fail at its learned turning limits. The live turn-angle and status labels make this visible. No obstacle planner or additional training is introduced by the viewer.

## MP4 or GIF demo recording

```powershell
python scripts/simulate.py --type waypoint --checkpoint "logs/a1_waypoint_v1/20261025_212847/ckpt_003200.pt" --record --duration 20 --fps 25 --seed 42 --output "media/my_waypoint_demo.mp4"
```

This records the saved waypoint course as a two-panel video: route and trail on the left, the 3D robot on the right. It does not capture live mouse clicks. Choose a new output filename for each recording; existing videos are protected against overwriting. --duration is the maximum length. Waypoint recordings stop at the first success, heading failure, fall, or timeout, and show that outcome instead of silently resetting to another episode.

Output extension selects H.264 MP4 or animated GIF. MP4 requires `imageio` and `imageio-ffmpeg` (`python -m pip install imageio imageio-ffmpeg` if missing). The installed encoder was verified locally. A JSON file beside the video records its seed, timing, frame count, and outcome. Camera sampling maintains the simulation's policy frequency even when FPS is not a divisor of 50.

Omit --type waypoint for a single-view robot recording. Existing walking mode remains available with --type walking or by omitting --type. The generated `media/waypoint_3200_demo.mp4` uses seed 42 and completes all three goals in 9.2 seconds; it is one example, not an aggregate reliability result.

Validation: six viewer/controller tests, six waypoint tests, and a hidden-window test using checkpoint 1600 exercised map clicks, real policy inference, physics, rendering both views, and shutdown. Training processes and GitHub were not changed.
