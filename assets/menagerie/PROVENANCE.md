# MuJoCo Menagerie assets

Source: https://github.com/google-deepmind/mujoco_menagerie
Pinned revision: `4d038b3feae26ec82b46a4d586379114012a8ac7`

`unitree_go2/go2.xml` and its referenced OBJ meshes are unmodified.
The model and meshes use the BSD-3-Clause license included in
`unitree_go2/LICENSE`. Upstream `CHANGELOG.md` is preserved.

Workshop uses the original collision shapes, masses, inertias, joint limits,
friction, and torque-limited motors. Rendering hides collision proxies; physics
retains them. The editor's home-pose hold applies PD torques through those motors.
