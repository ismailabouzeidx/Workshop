# Timed Go2 task

This optional exercise measures how someone prepares and checks a small robot simulation
using their usual workflow. The report records results under a participant code. Share the
measurements, tools used and any difficulties you encountered.

## Before timing

Have Python, MuJoCo and mjlab available. In the supplied `unitree_go2` directory, check that
MuJoCo can load the Go2 model. Keep the accompanying `assets` directory next to `go2.xml`.

```bash
python -c "import mujoco; mujoco.MjModel.from_xml_path('go2.xml'); print('Go2 model loaded')"
```

## Task

> Let the Go2 settle, then move its front-right hip to 0.12 radians and back.

The robot faces +x. Use a Python script with MuJoCo or mjlab. You may use your usual
documentation, search or AI tools. The exercise uses your regular scripting workflow
outside Workshop. Start the timer when the organizer gives you the task text. Take up to
30 minutes. Stop when you can show all four measurements below or when time runs out.

| Measurement to show | Pass condition |
|---|---|
| Go2 base speed before the hip moves | At most 0.05 m/s |
| Hip angle after it stops at the target | Within 0.03 rad of 0.12 rad |
| Hip angle before the move and at the end | Final angle within 0.03 rad of the starting angle |
| Final body tilt from vertical | At most 10° |

Send the organizer your elapsed time, number of script runs, measured values with units,
the tools you used, and the hardest step. At the time limit, report the measurements you
have and where you got stuck. Include the simulator version and raw measurements if available.
