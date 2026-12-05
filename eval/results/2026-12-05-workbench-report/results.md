# Benchmark Workbench results

Batches: `2026-12-04-workbench-controls`, `2026-12-04-workbench-round2-controls`, `2026-12-04-workbench-deepseek-direct`, `2026-12-04-workbench-heldout-deepseek-direct`, `2026-12-05-workbench-round2-deepseek-direct`, `2026-12-04-workbench-haiku-direct`, `2026-12-04-workbench-heldout-haiku-direct`, `2026-12-05-workbench-round2-haiku-direct`, `2026-12-05-workbench-codex-sol-core`, `2026-12-05-workbench-codex-sol-heldout`, `2026-12-05-workbench-codex-sol-rerun`.

| Configuration | Passed (95% CI) | Scene | Motion | Data | Training | Approvals | Scene score | Outcome score | Evidence score | Delivery | Policy | Median time | Retries | Cost | Cost per success |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| scripted reference | 19/20 (76%–99%) | 6/6 | 5/6 | 4/4 | 3/3 | 1/1 | 6/6 | 18/19 | 2/2 | 1/1 | 1/1 | 2 s | 0 | $0.0000 | $0.0000 |
| scripted negative | 0/14 (0%–22%) | 0/5 | 0/4 | 0/3 | 0/2 | — | 1/5 | 3/13 | 0/1 | 1/1 | 0/1 | 2 s | 0 | $0.0000 | — |
| deepseek-v4.1-flash-1017 (agent, deepinfra/fp8) | 20/20 (84%–100%) | 6/6 | 6/6 | 4/4 | 3/3 | 1/1 | 6/6 | 19/19 | 2/2 | 1/1 | 1/1 | 44 s | 0 | $0.2429 | $0.0121 |
| claude-haiku-5.5 (agent, anthropic) | 19/20 (76%–99%) | 6/6 | 5/6 | 4/4 | 3/3 | 1/1 | 6/6 | 18/19 | 2/2 | 1/1 | 1/1 | 29 s | 0 | $0.3197 | $0.0168 |
| gpt-6.1-sol (codex) | 19/20 (76%–99%) | 5/6 | 6/6 | 4/4 | 3/3 | 1/1 | 5/6 | 18/19 | 2/2 | 1/1 | 1/1 | 45 s | 0 | plan | plan |

Superseded by a later batch (not counted twice):

- scripted reference: 16 case(s) from `2026-12-04-workbench-controls` replaced by `2026-12-04-workbench-round2-controls`
- scripted negative: 10 case(s) from `2026-12-04-workbench-controls` replaced by `2026-12-04-workbench-round2-controls`
- gpt-6.1-sol (codex): 3 case(s) from `2026-12-05-workbench-codex-sol-core` replaced by `2026-12-05-workbench-codex-sol-rerun` (`wb-s3-import`, `wb-t2-refused`, `wb-t3-train-walk`)

## Failure log

| Configuration | Case | First failing step | Expected (failed checks) | Observed | Recovered | Evidence |
|---|---|---|---|---|---|---|
| scripted reference | `wb-m6-obstacle-pick` | none | pick_placed [outcome] | packet outside tray's footprint (dx +0.070, dy +0.155 m), -0.020 m above its top, 0.000 m/s. | no failed step | [record](eval/results/2026-12-04-workbench-round2-controls/runs/26c6c947-6a79-43ef-9b39-01110d3925e1.json) · [views](eval/results/2026-12-04-workbench-round2-controls/trials/26c6c947-6a79-43ef-9b39-01110d3925e1/views) |
| claude-haiku-5.5 (agent, anthropic) | `wb-m6-obstacle-pick` | discover_tools (rejected): One tool group is bound at a time, so loading core, objects in one turn would leave only the last. None of this turn's calls ran. Call discover_tools once, for  | pick_placed [outcome] | packet outside tray's footprint (dx -0.000, dy +0.380 m), -0.020 m above its top, 0.000 m/s. | partly: discover_tools, move_joints worked on retry; the task still failed | [record](eval/results/2026-12-05-workbench-round2-haiku-direct/runs/6a1a7010-c3b8-4d88-a04a-c46e734dfe81.json) · [views](eval/results/2026-12-05-workbench-round2-haiku-direct/trials/6a1a7010-c3b8-4d88-a04a-c46e734dfe81/views) |
| gpt-6.1-sol (codex) | `wb-s3-import` | none | called [outcome]; has_entity [scene]; rests_at_end [outcome] | 0 succeeded call(s) to load_environment, 1 needed. 0 matching object(s), 1 needed. At the end go2_1's base speed is 0.0000 m/s (limit 0.05), 0 contacts. | no failed step | [record](eval/results/2026-12-05-workbench-codex-sol-rerun/runs/651397f7-155a-42f2-8aa9-c51feff4d6ad.json) · [views](eval/results/2026-12-05-workbench-codex-sol-rerun/trials/651397f7-155a-42f2-8aa9-c51feff4d6ad/views) |
