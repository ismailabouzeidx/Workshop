# Third-party notices

## Unitree G1 visual model

Workshop's browser viewport includes a GLB conversion of the `unitree_g1`
visual model from [Google DeepMind's MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_g1),
source commit `8161bba264d7fa7c99ca301e91e7fb44737676ad`.

The conversion preserves the upstream standing pose and visual meshes, changes
the coordinate system from MuJoCo Z-up to glTF Y-up, and excludes collision-only
geometry. The source model is also the basis of mjlab's G1 asset.

Copyright © 2016–2023 HangZhou YuShu TECHNOLOGY CO.,LTD. (Unitree Robotics).
Distributed under the BSD 3-Clause License. The complete license is reproduced
at `public/models/unitree-g1/LICENSE.txt`.
