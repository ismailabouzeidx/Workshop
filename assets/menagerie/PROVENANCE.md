# MuJoCo Menagerie assets

Source: https://github.com/google-deepmind/mujoco_menagerie
Pinned revision: `4d038b3feae26ec82b46a4d586379114012a8ac7`

`unitree_go2/go2.xml` and its referenced OBJ meshes are unmodified.
The model and meshes use the BSD-3-Clause license included in
`unitree_go2/LICENSE`. Upstream `CHANGELOG.md` is preserved.

`unitree_go1/go1.xml` and its five referenced STL meshes are also unmodified,
from the same pinned revision. Its BSD-3-Clause license and upstream changelog
are preserved under `unitree_go1/`.

Workshop uses the original collision shapes, masses, inertias, joint limits,
friction, and torque-limited motors. Rendering hides collision proxies; physics
retains them. Go2's home-pose hold applies mjlab PD torques through source motors.
Go1 uses mjlab's XML position-actuator adapter, preserving its original kp=100
and source actuator force/control limits. Learning task specs add measurement
sites/sensors without changing source physical or actuator parameters.
