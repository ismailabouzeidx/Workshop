# Timed standalone Codex run

On 4 December 2026, a Workshop team member started the timer and reported **2 minutes**
for `v2-hip-0.12`. Codex received the same task text and the Go2 model from the participant
packet in a fresh chat. Before timing it unpacked the packet and verified that the model
loaded. After the timer started, Codex wrote and ran the script, interpreted the first
result, adjusted the controller, and ran it again. This was a Codex-only scripting
attempt timed by a team member. The elapsed time comes from the team member's timer.

The script used the packet's Go2 model, a flat plane, and MuJoCo 3.8.1 on CPU. It started
from the model's home keyframe and used its own torque controller. The result uses the
handout's four physical checks. Workshop's matched experiment in report section 4 used
its shared runtime and controller.

| Measurement | First run | Second run | Handout limit |
|---|---:|---:|---:|
| Base speed before moving (m/s) | 0.000251 | 0.000269 | ≤ 0.05 |
| Error at the target of 0.12 rad (rad) | 0.046351 | 0.012737 | ≤ 0.03 |
| Return error from the starting angle (rad) | 0.009943 | 0.005590 | ≤ 0.03 |
| Final body tilt from vertical (°) | 0.355584 | 0.516435 | ≤ 10 |
| Checks passed | 3/4 | 4/4 | 4/4 |

The hip undershot the target on the [first run](run-1.json), reaching 0.073649 rad.
Codex increased the hip controller gains and reached 0.107263 rad on the
[second run](run-2.json).

## Replay the second run

Run from the repository root with the same MuJoCo build and NumPy available:

```bash
python eval/evidence/2026-12-04-codex-standalone/go2_hip.py \
  --model assets/menagerie/unitree_go2/go2.xml
```

The [saved script](go2_hip.py) is the second-run version. A development-machine replay
with the same MuJoCo build reproduced the second run's JSON byte for byte.
