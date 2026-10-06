import os

import pytest
from workshop.engine import MjlabEngine
from workshop.scene import drop_scene


@pytest.mark.skipif(
    os.getenv("WORKSHOP_TEST_PHYSICS") != "1",
    reason="Set WORKSHOP_TEST_PHYSICS=1 for real mjlab",
)
def test_mjlab_gravity_contact_and_reset():
    engine = MjlabEngine(drop_scene(), os.getenv("WORKSHOP_DEVICE", "cuda:0"), 1 / 240)
    try:
        initial = engine.snapshot()
        engine.warmup()
        for before, after in zip(initial, engine.snapshot(), strict=True):
            assert after.position == pytest.approx(before.position)
            assert after.quaternion == pytest.approx(before.quaternion)
            assert after.velocity == pytest.approx(before.velocity)
        for _ in range(24):
            engine.step()
        falling = engine.snapshot()
        assert falling[1].position[2] < initial[1].position[2] - 0.02
        for _ in range(456):
            engine.step()
        settled = engine.snapshot()
        assert 0.28 < settled[1].position[2] < 0.55
        assert 0.26 < settled[2].position[2] < 0.30
        engine.reset()
        reset = engine.snapshot()
        for before, after in zip(initial, reset, strict=True):
            assert after.position == pytest.approx(before.position)
            assert after.quaternion == pytest.approx(before.quaternion)
    finally:
        engine.close()
