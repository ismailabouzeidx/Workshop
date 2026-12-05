# License Notice

This repository contains pretrained policy artifacts, parameter snapshots, and
playback videos produced from Isaac Lab training runs using NVIDIA Isaac Sim
5.1.0.

## Repository License

Copyright 2026 Tatsuya Ogawa

The repository-owned files in this repository, including pretrained policy
artifacts, parameter snapshots, playback videos, and documentation, are licensed
under the Apache License 2.0 to the extent those rights are owned by the
repository owner. See `LICENSE`.

This Apache-2.0 license does not grant rights to NVIDIA Isaac Sim, Omniverse Kit
SDK files, robot USD assets, materials, textures, actuator-network files,
third-party robot designs, trademarks, or any other external components used
with these policy artifacts.

## Isaac Sim 5.1.0

The NVIDIA Isaac Sim 5.1.0 documentation states that the Isaac Sim source in the
GitHub repository is covered by Apache-2.0, while building or using Isaac Sim
requires additional components under other terms, including the Omniverse Kit
SDK, 3D models, and textures.

Relevant license references:

- NVIDIA Isaac Sim 5.1.0 licensing:
  https://docs.isaacsim.omniverse.nvidia.com/5.1.0/common/licenses-isaac-sim.html
- NVIDIA Isaac Sim 5.1.0 Additional Software and Materials License:
  https://docs.isaacsim.omniverse.nvidia.com/5.1.0/common/license-isaac-sim-additional.html
- NVIDIA Omniverse licensing:
  https://docs.isaacsim.omniverse.nvidia.com/5.1.0/common/NVIDIA_Omniverse_License_Agreement.html

## Upstream Open Source Components

- Isaac Lab framework: BSD-3-Clause, with dependencies under their own terms:
  https://isaac-sim.github.io/IsaacLab/main/source/refs/license.html
- RSL-RL: BSD-3-Clause:
  https://github.com/leggedrobotics/rsl_rl

## External Assets

This repository does not vendor NVIDIA Isaac Sim binaries, Omniverse Kit SDK
files, robot USD assets, materials, textures, or actuator-network files. Where
the included configuration files reference NVIDIA-owned or third-party assets,
those referenced assets remain governed by their own license terms.

When the policy artifacts in this repository are used together with Isaac Sim,
Isaac Lab, RSL-RL, ONNX Runtime, PyTorch, robot assets, or simulation assets,
users are responsible for complying with the applicable upstream and third-party
license terms for those components.

This notice is not legal advice. Review the final publication terms with counsel
before broad public redistribution or commercial use.
