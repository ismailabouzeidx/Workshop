# Human baseline and workflow evidence

This protocol gives one case of the current workflow (rubric C1) and a human baseline on one
held-out v2 task (rubric C4). It needs approximately 40 minutes of the team's time:

- **Part A: one timed task**, 30 minutes or less. One person does the task with the current
  practice: a Python script with MuJoCo or mjlab, without Workshop.
- **Part B: four written questions**, approximately 5 minutes to send. People who use robot
  simulation write their answers.

Write this protocol into git before Part A starts. Do not change it after Part A starts. If a
change is necessary, write the change and its date at the end of this file.

## Part A: one timed task

Give the participant the complete `assets/menagerie/unitree_go2` directory, including the
meshes beside the XML, before the session. They can check model loading before timing.
Share the [participant handout](participant.md) when you start the timer. Keep Workshop's
implementation and benchmark answers out of their materials until the attempt ends.

### The task

Give the person this text exactly. The agent and the scripted baseline get the same task,
`v2-hip-0.12` in [tasks.json](../tasks.json):

> Let the Go2 settle, then move its front-right hip to 0.12 radians and back.

The time limit is 30 minutes. The person must not read the agent runs of this task before the
timed attempt.

### The person

- One person who can write Python. Record if the person is a team member, because a team member
  knows the project.
- Do not record names. Use P1, P2 and so on.

### What the person gets

- A computer with Python, MuJoCo and mjlab installed.
- The Go2 model: `assets/menagerie/unitree_go2/go2.xml`. The robot faces +x.
- The task text and the pass conditions below.
- Their usual tools: documentation, a search engine or an AI assistant. Do not give help. Write
  down each tool that the person uses.

### Pass conditions

The benchmark checks use these conditions for the agent:

- **Settled before the move**: the base speed is 0.05 m/s or less before the hip moves.
- **Reached**: the hip stops within 0.03 rad of 0.12.
- **Returned**: at the end, the hip is within 0.03 rad of where it was before the move.
- **Upright**: at the end, the tilt of the body is 10° or less.

The person must show the measured values, for example printed joint positions. A value that the
person did not measure does not pass.

### Procedure

1. Give the person the task text. Start the timer.
2. Do not answer questions about the solution. You can answer questions about the task text.
3. Stop the timer when the person says "done" and shows the measured values.
4. If the time limit occurs first, stop. Record the task as "not complete".
5. Write one row in [sessions.csv](sessions.csv).

| Field | What to write |
|---|---|
| `person` | P1, P2, … |
| `team_member` | yes or no |
| `python_years`, `mujoco_level` | Years of Python. MuJoCo or mjlab: none, some or regular. |
| `task` | v2-hip-0.12 |
| `minutes` | Time from the start to "done", or 30 |
| `script_runs` | How many times the person ran their script |
| `measured` | The values that the person showed |
| `passed` | yes or no, from the pass conditions |
| `tools` | The tools that the person used |
| `notes` | Errors, and the step that took the most time |

## Part B: four written questions

Send these questions to people who use robot simulation, for example a course group or a lab
group. Tell them the purpose of the questions. Tell them that an answer is optional, and that
the report does not give names.

1. Which robots and which simulators do you use? For what work?
2. Think of the last time that you prepared a simulation for a new task. How much time did it
   take? Which step took the most time?
3. How frequently do you prepare a new simulation task: each week, each month, or less?
4. An agent prepares a simulation for you. What must you see before you use its result without
   changes?

Copy each answer into `answers.md` in this folder, with P1, P2 and so on in place of names.

## How the report uses the results

- Report section 1 gives the time of the current workflow on this task, and the step that took
  the most time. It also gives how frequently people prepare a simulation, and what they must
  see before they use a result.
- Report sections 4 and 5 compare the human baseline with the agent and the scripted baseline
  on `v2-hip-0.12`, with the same pass conditions.
- One person and a few answers show a pattern, not a rate. The report says this.
