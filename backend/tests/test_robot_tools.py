"""Human-selected robot downloads through the real agent and native UI."""

import os
import threading
from pathlib import Path

import numpy as np
import pytest
from langchain_core.messages import AIMessage
from test_agent import wait_for
from test_language_agent import ToolModel, call
from test_session import TestEngine
from workshop.agents.environment import SessionEnvironment
from workshop.agents.models import LanguageRequest
from workshop.agents.runtime import AgentRuntime
from workshop.robot_library import asset_id, download
from workshop.robots import robot_spec
from workshop.session import SimulationSession


@pytest.mark.parametrize("answer", ["choose", "Cancel", "not an offered robot", None, "stop"])
def test_download_waits_for_actual_human_choice(monkeypatch, installed_go1, answer):
    from workshop import robot_library
    from workshop.agents import runtime as runtime_module

    calls = []

    def install(name, cancel):
        calls.append(name)
        return installed_go1.model_copy(update={"description_id": name, "asset_id": asset_id(name)})

    monkeypatch.setattr(robot_library, "download", install)
    session = SimulationSession(engine_factory=TestEngine)
    snapshot = session.submit("prepare").result(5)
    model = ToolModel(
        responses=[
            call("discover_tools", {"group": "robots"}),
            call("search_robots", {"query": "g1"}),
            call("download_robot", {"candidates": ["g1_mj_description", "h1_mj_description"]}),
            AIMessage(content="The robot selection has been handled."),
        ]
    )
    runtime = AgentRuntime(SessionEnvironment(session), model_factory=lambda: model)
    try:
        runtime.start(
            LanguageRequest(
                scene_id=snapshot.scene.id,
                scene_version=0,
                episode=0,
                entity_id="world",
                prompt="Show me humanoids and download the one I choose.",
            )
        )
        wait_for(lambda: runtime.snapshot().question is not None)
        assert not calls and session.snapshot().scene == snapshot.scene
        if answer == "choose":
            # Choose the second option, even though the model offered G1 first.
            runtime.answer(runtime.snapshot().question.options[1])
        elif answer == "stop":
            runtime.cancel()
        elif answer is None:
            monkeypatch.setattr(runtime_module, "ANSWER_SECONDS", 0)
        else:
            runtime.answer(answer)
        wait_for(lambda: not runtime.working)
        assert calls == (["h1_mj_description"] if answer == "choose" else [])
        assert session.snapshot().scene == snapshot.scene and session.snapshot().steps == 0
        if answer == "stop":
            assert runtime.snapshot().status == "cancelled"
        else:
            assert runtime.snapshot().status == "completed", runtime.snapshot().message
            result = runtime.snapshot().stages[-1].result
            assert result["status"] == ("installed" if answer == "choose" else "not_downloaded")
            if answer == "choose":
                assert result["description_id"] == "h1_mj_description"
    finally:
        runtime.close()
        session.close()


@pytest.mark.skipif(os.getenv("WORKSHOP_TEST_DESKTOP") != "1", reason="Native selector check")
def test_installed_robot_refreshes_native_selector(qt_app, request):
    from test_desktop import wait_for as desktop_wait
    from workshop.desktop.window import WorkshopWindow

    session = SimulationSession(engine_factory=TestEngine)
    window = WorkshopWindow(session, remember_layout=False)
    try:
        window.show()
        desktop_wait(lambda: window.view.isValid() and not window.view.loading)
        assert window.robot_choice.count() == 2
        selected = window.robot_choice.currentData()
        record = request.getfixturevalue("installed_go1")
        window._update_controls()  # Same refresh called when the agent's activity changes.
        assert window.robot_choice.count() == 3
        assert window.robot_choice.currentData() == selected
        assert window.robot_choice.findData(record.asset_id) >= 0
    finally:
        window.close()


@pytest.mark.skipif(
    os.getenv("WORKSHOP_TEST_ROBOT_LIBRARY") != "1", reason="Real downloaded G1 check"
)
def test_downloaded_g1_source_physics_and_native_view(qt_app, monkeypatch, tmp_path):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from test_desktop import wait_for as desktop_wait
    from workshop.desktop.window import WorkshopWindow
    from workshop.engine import MjlabEngine

    monkeypatch.setenv("WORKSHOP_ROBOT_CACHE", os.environ["WORKSHOP_ROBOT_TEST_CACHE"])
    record = download("g1_mj_description", threading.Event())
    source = robot_spec(record.asset_id).compile()
    session = SimulationSession(device=os.getenv("WORKSHOP_DEVICE", "cuda:0"))
    window = WorkshopWindow(session, remember_layout=False)
    try:
        window.show()
        desktop_wait(lambda: window.view.isValid() and not window.view.loading)
        session.submit("prepare").result(180)
        window.bridge.refresh()
        model = ToolModel(
            responses=[
                call("discover_tools", {"group": "robots"}),
                call("search_robots", {"query": "g1"}),
                call("download_robot", {"candidates": ["g1_mj_description"]}),
                call("spawn_robot", {"asset_id": record.asset_id, "scene_version": 0}),
                AIMessage(content="G1 is installed and spawned. No balance policy is active."),
            ]
        )
        window.agent.runtime._model_factory = lambda: model
        window.agent.prompt.setPlainText("Find G1, let me choose it, then spawn it.")
        QTest.mouseClick(window.agent.run_button, Qt.MouseButton.LeftButton)
        desktop_wait(lambda: window.agent.question.isVisible())
        assert session.snapshot().scene.version == 0
        QTest.mouseClick(
            window.agent.question_options.itemAt(0).widget(), Qt.MouseButton.LeftButton
        )
        desktop_wait(lambda: not window.agent.runtime.working, timeout=180)
        assert window.agent.runtime.snapshot().status == "completed", (
            window.agent.runtime.snapshot().message
        )
        desktop_wait(
            lambda: (
                len(window.snapshot.scene.entities) == 4
                and not window.bridge.busy
                and not window.view.loading
            ),
            timeout=180,
        )
        entity = window.snapshot.scene.entities[-1]
        assert entity.id == "robot_1" and entity.position[2] > 0.8
        window.actions["play"].trigger()
        desktop_wait(
            lambda: (
                window.snapshot.status == "running"
                and window.snapshot.steps >= 24
                and window.actions["play"].isEnabled()
            ),
            timeout=180,
        )
        window.actions["play"].trigger()
        desktop_wait(lambda: window.snapshot.status == "paused")
        # Engine/source checks use the real adapter on a separate, explicitly owned test world.
        engine = MjlabEngine(window.snapshot.scene, os.getenv("WORKSHOP_DEVICE", "cuda:0"), 1 / 240)
        try:
            model = engine.sim.mj_model
            assert model.opt.integrator == source.opt.integrator
            for i in range(1, source.nbody):
                target = model.body(f"{entity.id}/{source.body(i).name}").id
                np.testing.assert_allclose(model.body_mass[target], source.body_mass[i])
                np.testing.assert_allclose(model.body_inertia[target], source.body_inertia[i])
            controls = engine.scene[entity.id].indexing.ctrl_ids.cpu().numpy()
            for attribute in ("actuator_gainprm", "actuator_biasprm", "actuator_forcerange"):
                np.testing.assert_allclose(
                    getattr(model, attribute)[controls], getattr(source, attribute)
                )
            initial = engine.snapshot()[-1]
            for _ in range(24):
                engine.step()
            falling = engine.snapshot()[-1]
            assert falling.position[2] < initial.position[2] - 0.03
            for _ in range(696):
                engine.step()
            final = engine.snapshot()[-1]
            assert np.isfinite((*final.position, *final.velocity)).all()
            assert engine.contacts() > 0  # No balance policy: falling is an honest physical result.
            assert len(final.joints) == 29 and len(final.bodies) == source.nbody - 1
            engine.reset()
            assert engine.snapshot()[-1].position == pytest.approx(initial.position, abs=1e-5)
        finally:
            engine.close()
        # Native rendering reads the same physical link transforms without stepping.
        for body in window.snapshot.entities[-1].bodies:
            index = window.view.model.body(f"{entity.id}/{body.name}").id
            np.testing.assert_allclose(window.view.data.xpos[index], body.position, atol=2e-5)
        output = Path("artifacts/robot-library-g1.png")
        assert window.grab().save(str(output))
    finally:
        window.close()
