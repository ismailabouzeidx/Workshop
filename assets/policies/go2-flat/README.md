# Unitree Go2 flat-ground velocity policy

Workshop runs Tatsuya Ogawa's unmodified Isaac Lab TorchScript policy in simulation at 50 Hz. The 48 inputs are base-frame linear and angular velocity, projected gravity, the commanded forward/lateral/yaw velocity, joint position offsets, joint velocity and the previous action. Its twelve outputs are joint position offsets from the training pose, scaled by 0.25 radians. The policy was trained on flat terrain.

[Policy and training parameters at the pinned revision](https://github.com/tatsuya-ogawa/IsaacSim_pretrained_models/tree/0af4c8bfd2d049e67ba99886c5e35d3e926a8248/unitree_go2_flat)

SHA-256 of `policy.pt` is `25a3f4b26b386cb943cd68f21fa78216326b961d93c59d09fce76835f5f26d3b`. The upstream Apache 2.0 license and notice accompany the weights.
