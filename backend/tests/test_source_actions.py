"""Mapping policy actions to the selected robot's original actuator channels."""

from types import SimpleNamespace

import torch
from workshop.training.source_actions import SourceAction, SourceActionCfg


def test_source_actions_keep_home_ranges_and_actuator_order():
    written = []
    entity = SimpleNamespace(
        home_ctrl=torch.tensor([0.25, 2.0, 0.0]),
        control_range=torch.tensor([[0.0, 1.0], [0.0, 0.0], [-2.0, 3.0]]),
        control_limited=torch.tensor([True, False, True]),
        set_source_control=written.append,
    )
    env = SimpleNamespace(num_envs=3, device="cpu", scene={"robot": entity})
    action = SourceAction(SourceActionCfg(entity_name="robot"), env)
    action.process_actions(torch.tensor([[0.0, 0.0, 0.0], [-3.0, -1.0, -1.0], [2.0, 1.0, 1.0]]))
    action.apply_actions()
    assert action.action_dim == 3
    torch.testing.assert_close(
        written[0], torch.tensor([[0.25, 2.0, 0.0], [0.0, 1.0, -2.0], [1.0, 3.0, 3.0]])
    )

    scaled = SourceAction(SourceActionCfg(entity_name="robot", fractions=(0.2, 1.0, 1.0)), env)
    scaled.process_actions(torch.tensor([[0.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))
    scaled.apply_actions()
    torch.testing.assert_close(written[-1][:, 0], torch.tensor([0.25, 0.20, 0.40]))
