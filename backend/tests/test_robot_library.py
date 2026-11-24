"""Library-backed discovery, actual human selection, immutable installs and physics."""

import sys
import threading

import pytest
from test_session import TestEngine
from workshop.agents.environment import SessionEnvironment
from workshop.contracts import SpawnRobot
from workshop.projects import ProjectDocument, create_project, open_project, save_project
from workshop.robot_library import (
    DownloadRobot,
    SearchRobots,
    download,
    install_failure,
    installed_source,
    library_root,
    search,
)
from workshop.robots import ASSET_ROOT, prepare_download, robot_asset, robot_spec
from workshop.session import SimulationSession


def test_search_uses_metadata_without_importing_or_downloading_robot_modules():
    before = set(sys.modules)
    result = search(SearchRobots(query="unitree g1"))
    assert result["total"] == 1
    assert result["robots"][0]["description_id"] == "g1_mj_description"
    assert result["robots"][0]["status"] == "downloadable"
    assert not library_root().exists()
    assert not any(m.endswith("g1_mj_description") for m in set(sys.modules) - before)
    page = search(SearchRobots(limit=2))
    assert len(page["robots"]) == 2 and page["next_offset"] == 2
    assert "large" in page["download_scope"]
    assert search(SearchRobots(query="Go2"))["robots"][0]["asset_id"] == "unitree_go2"
    for args in (
        {"candidates": ["../../bad"]},
        {"candidates": ["g1_mj_description"] * 2},
        {"candidates": ["g1_mj_description"], "confirmed": True},
    ):
        with pytest.raises(ValueError):
            DownloadRobot.model_validate(args)


@pytest.mark.parametrize(("key", "expected"), [("", 0.3), ('<key name="home" qpos="0.5"/>', 0.5)])
def test_spawn_pose_respects_a_joint_whose_travel_excludes_zero(key, expected):
    import mujoco
    from workshop.robots import home_data

    model = mujoco.MjModel.from_xml_string(f"""
        <mujoco><worldbody><body><joint type="slide" range=".3 .7"/>
        <geom type="sphere" size=".02"/></body></worldbody><keyframe>{key}</keyframe></mujoco>
    """)
    assert home_data(model).qpos[0] == pytest.approx(expected)


def test_catalog_distinguishes_verified_support_from_installation(monkeypatch):
    from workshop import robot_library

    rows = {r["description_id"]: r for r in robot_library.catalog_robots()}
    panda, go2 = rows["panda_mj_description"], rows["go2_mj_description"]
    assert panda["support"] == "training" and panda["asset_id"] is None
    assert go2["support"] == "training" and go2["asset_id"] == "unitree_go2"
    assert rows["sawyer_mj_description"]["support"] == "training"
    assert sum(row["support"] == "training" for row in rows.values()) == 21
    aloha = rows["aloha_mj_description"]
    assert aloha["support"] == "unsupported" and aloha["support_reason"]
    assert not library_root().exists()
    monkeypatch.setattr(robot_library, "revision", lambda: "a" * 40)
    assert robot_library.catalog_robots("Panda")[0]["support"] == "untested"


def test_verified_package_spawns_saves_reopens_and_detects_tampering(installed_go1, tmp_path):
    from workshop.desktop.render_model import compile_render_model

    session = SimulationSession(engine_factory=TestEngine)
    try:
        snapshot = session.submit(
            SpawnRobot(asset_id=installed_go1.asset_id, scene_version=0)
        ).result(5)
        entity = snapshot.scene.entities[-1]
        assert entity.id == "robot_1" and entity.controller == "source_position"
        assert entity.position[2] == 0.55
        ProjectDocument(
            format="workshop-project", schema_version=2, name="Robot", scene=snapshot.scene
        )
        project = create_project(tmp_path, "Robot")
        save_project(project, snapshot.scene)
        assert open_project(project.file).document.scene == snapshot.scene
        assert "move_joints" in SessionEnvironment(session).capabilities(entity.id).tools
        rendered = compile_render_model(snapshot.scene)
        assert entity.id in rendered.roots and len(rendered.joints[entity.id]) == 12
        assert robot_asset(installed_go1.asset_id).mass == pytest.approx(
            robot_asset("unitree_go1").mass
        )
        _, path = installed_source(installed_go1.asset_id)
        path.write_text(path.read_text() + "\n<!-- modified -->")
        with pytest.raises(ValueError, match="changed"):
            robot_spec(installed_go1.asset_id)
        with pytest.raises(ValueError, match="changed"):
            open_project(project.file)
    finally:
        session.close()


def test_torque_actuators_retain_transmissions_and_limits_and_cancel_skips_install():
    import mujoco
    import numpy as np

    path = ASSET_ROOT / "unitree_go2" / "go2.xml"
    spec, native = prepare_download(path)
    assert native
    source, loaded = mujoco.MjModel.from_xml_path(str(path)), spec.compile()
    for attr in ("actuator_gear", "actuator_ctrlrange", "actuator_gainprm", "actuator_trnid"):
        np.testing.assert_array_equal(getattr(source, attr), getattr(loaded, attr))
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(InterruptedError):
        download("g1_mj_description", cancel)
    assert not library_root().exists()


def test_cancel_reaps_download_worker_without_publishing_an_install(monkeypatch):
    import subprocess

    from workshop import robot_library

    original = subprocess.Popen
    workers = []

    def sleeper(command, **kwargs):
        process = original([sys.executable, "-c", "import time; time.sleep(30)"], **kwargs)
        workers.append(process)
        return process

    monkeypatch.setattr(robot_library.subprocess, "Popen", sleeper)
    cancel = threading.Event()
    timer = threading.Timer(0.3, cancel.set)
    timer.start()
    try:
        with pytest.raises(InterruptedError):
            download("g1_mj_description", cancel)
        assert workers and all(p.poll() is not None for p in workers)
        assert not (library_root() / "installed").exists()
        assert not list(library_root().glob("install-*"))
    finally:
        timer.cancel()


def test_an_install_failure_reports_the_refusal_not_the_stack():
    tail = """Cloning into 'mujoco_menagerie'...
Traceback (most recent call last):
  File "<frozen runpy>", line 198, in _run_module_as_main
  File "robots.py", line 66, in downloaded_spec
    raise ValueError("This robot needs one floating root; fixed bases are not supported yet.")
ValueError: This robot needs one floating root; fixed bases are not supported yet.
"""
    assert install_failure(tail) == (
        "This robot needs one floating root; fixed bases are not supported yet."
    )
    assert install_failure("fatal: unable to access the network\n") == (
        "fatal: unable to access the network\n"
    )
