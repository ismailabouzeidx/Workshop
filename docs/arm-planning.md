# Plan a reach and verify a pick

Workshop chat and MCP expose `plan_arm_motion` and `pick_place` in the robots tool group. Open a project with a fixed-base arm, parallel fingers, a movable object and a receiving surface. Use `observe` for the object IDs and `select_robot` for the arm. The two physical transfer checks used the Franka Panda.

## Preview a reach

This `plan_arm_motion` request places the center of the fingertips 16 cm above the origin of a packet in its local frame. The default orientation points the gripper down. Supply a world `yaw` in degrees to rotate it around vertical, or a unit world `quaternion` in `[w, x, y, z]` order for a different orientation.

```json
{"object": "packet_3", "offset": [0, 0, 0.16]}
```

The reply identifies the scene, version, episode and simulation step, the world-space fingertip goal in meters, and joint waypoints in radians with their joint names. The preview leaves the clock untouched. A changed object pose can invalidate a preview.

Workshop evaluates the model's grasp site with MuJoCo and solves the bounded pose with SciPy least squares. The goal must be within 6 mm and 0.05 radians. OMPL first checks the direct joint-space segment, then uses RRTConnect if an obstacle blocks it. Collision checks sample the path at intervals of at most 0.018 in joint space. They include the other robots and, during transport, the observed pose of the item relative to the hand. The 1 mm penetration tolerance allows incidental contact. During grasp and transport, the fingers may touch the selected item.

The OMPL 2.0.1 Python wheel runs in the project's Linux Python 3.13 environment under the BSD 3-Clause license. It handles geometric path search. Ruckig time-parameterizes each accepted segment and the simulation session drives the source actuators. [OMPL Python bindings](https://ompl.kavrakilab.org/python.html) · [Pinned release](https://pypi.org/project/ompl/2.0.1/)

## Execute and inspect a transfer

Start paused. This `pick_place` request was used on the biscuit sorting bench. The grasp offset is relative to the packet's origin. The release offset is the desired fingertip center relative to the tray's origin. Both are in meters. Choose a height where the fingers can get purchase and a yaw that aligns them with the object.

```json
{
  "object": "packet_3",
  "destination": "shortbread_tray",
  "grasp_offset": [0, 0, 0.0215],
  "release_offset": [0, 0, 0.09],
  "yaw": 0,
  "clearance": 0.131
}
```

The arm opens, approaches, descends, closes, lifts, carries, lowers, releases and withdraws. A successful lift raises the measured object by at least 55% of the requested rise. At least two finger bodies must be within 3 mm of the object after both lift and carry. After withdrawal the object must be within 3 mm of the receiver geometry, within 45 mm horizontally of the requested release point and moving slower than 0.035 m/s.

Read `passed`, the measured lift, the horizontal placement error, final speed and receiver contact. Each completed phase records its simulation step and time, measured joints, commanded targets and object pose. An interrupted or unsuccessful transfer can leave the item where it slipped. For a fresh trial, reset the project and choose a new grasp or starting arrangement. These phase observations support debugging. A control-rate recorder with synchronized sensor frames is still needed for demonstration datasets.

## Reproduce the calibration-weight transfer

Generate the calibration room and open a copy of its project for staging.

```bash
PYTHONPATH=backend python scripts/generate_indoor_rooms.py artifacts/indoor-collection --room "Instrument Calibration Room" --layout Island
```

1. Use `update_object` to put the reference weight `pick_1` at world position `[-0.04, -0.33, 0.904]` on the working edge of the bench.
2. Use `add_object` for a fixed box pedestal with size `[0.44, 0.42, 0.89]`, center `[0.12, -0.76, 0.455]` and zero mass.
3. Spawn the Franka Panda on the pedestal at `[0.12, -0.76, 0.902]` using the installed asset ID from `list_robots`. Select its returned entity ID. Use the current scene version for each edit.
4. Call `pick_place` with the values below. The fingers close around the top portion of this weight. The live MCP run measured 15.22 cm of lift, contact from both fingers at lift and carry, and 3.1 mm horizontal placement error on the tray.

```json
{
  "object": "pick_1",
  "destination": "receiving_tray",
  "grasp_offset": [0, 0, 0.064],
  "release_offset": [0, 0, 0.10],
  "yaw": 90,
  "clearance": 0.12
}
```
