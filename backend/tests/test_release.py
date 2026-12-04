"""The AppImage's data directory, pinned physics runtimes and first-launch installer."""

import hashlib
import io
import json
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import httpx
import pytest
from workshop import runtime_install
from workshop.locations import ROOT, data_root

PYPI = "https://files.pythonhosted.org/packages/demo"


def wheel(name, version, files, executable=()):
    """A minimal wheel: its modules, a .data/purelib file, metadata and a bundled tool."""
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        for path, text in files.items():
            archive.writestr(path, text)
        for path in executable:
            info = zipfile.ZipInfo(path)
            info.external_attr = 0o755 << 16
            archive.writestr(info, "#!/bin/sh\necho tool\n")
        info = f"{name}-{version}.dist-info"
        archive.writestr(
            f"{info}/METADATA", f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
        )
        archive.writestr(
            f"{info}/WHEEL", "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
        )
        archive.writestr(f"{info}/RECORD", "")
    return stream.getvalue()


@pytest.fixture
def runtimes(tmp_path, monkeypatch):
    """Two tiny runtimes served from a fake PyPI, and a data directory to install into."""
    monkeypatch.setenv("WORKSHOP_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("WORKSHOP_RUNTIME_MANIFESTS", str(tmp_path / "manifests"))
    monkeypatch.delenv("WORKSHOP_DEVICE", raising=False)
    (tmp_path / "manifests").mkdir()
    served, requests = {}, []
    packages = {
        "physics_demo": wheel(
            "physics_demo",
            "1.0",
            {
                "physics_demo/__init__.py": "VALUE = 'installed'\n",
                "physics_demo-1.0.data/purelib/physics_extra.py": "EXTRA = True\n",
                "physics_demo-1.0.data/scripts/demo": "#!/bin/sh\n",
            },
            executable=["physics_demo/bin/ptxas"],
        ),
        "warp_demo": wheel("warp_demo", "2.0", {"warp_demo.py": "KERNELS = 3\n"}),
    }
    for flavor in runtime_install.FLAVORS:
        entries = []
        for name, data in packages.items():
            url = f"{PYPI}/{name}-{flavor}-1.0-py3-none-any.whl"
            served[url] = data
            entries.append(
                {
                    "name": name,
                    "version": "1.0",
                    "url": url,
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "size": len(data),
                }
            )
        manifest = {"flavor": flavor, "wheels": entries}
        (tmp_path / "manifests" / f"{flavor}.json").write_text(json.dumps(manifest))

    def serve(request):
        requests.append(request)
        data = served[str(request.url)]
        if "range" in request.headers:
            start = int(re.match(r"bytes=(\d+)-", request.headers["range"]).group(1))
            return httpx.Response(206, content=data[start:])
        return httpx.Response(200, content=data)

    monkeypatch.setattr(
        runtime_install,
        "client",
        lambda: httpx.Client(transport=httpx.MockTransport(serve)),
    )
    yield served, requests
    for path in list(sys.path):
        if path.startswith(str(tmp_path)):
            sys.path.remove(path)
    for module in ("physics_demo", "physics_extra", "warp_demo"):
        sys.modules.pop(module, None)


def test_writable_data_follows_workshop_data(monkeypatch, tmp_path):
    from workshop.external import materials, polyhaven

    monkeypatch.delenv("WORKSHOP_DATA", raising=False)
    monkeypatch.delenv("WORKSHOP_MATERIALS", raising=False)
    monkeypatch.delenv("WORKSHOP_ASSET_CACHE", raising=False)
    assert data_root() == ROOT / "artifacts"  # A checkout keeps its artifacts folder.
    monkeypatch.setenv("WORKSHOP_DATA", str(tmp_path))
    assert data_root() == tmp_path
    assert materials.library_root() == tmp_path / "materials"
    assert polyhaven.cache_root() == tmp_path / "polyhaven"
    assert materials.MANIFEST.is_file()  # Read-only files still come from Workshop itself.


def test_pinned_runtimes_match_requirements():
    requirements = ROOT / "requirements.txt"
    pinned = dict(
        line.split("==", 1)
        for line in (raw.split("#", 1)[0].strip() for raw in requirements.read_text().splitlines())
        if "==" in line
    )
    for flavor in runtime_install.FLAVORS:
        manifest = json.loads((ROOT / "resources" / "runtime" / f"{flavor}.json").read_text())
        # Rerun packaging/lock.py after changing requirements.txt.
        assert (
            manifest["requirements_sha256"] == hashlib.sha256(requirements.read_bytes()).hexdigest()
        )
        versions = {entry["name"]: entry["version"] for entry in manifest["wheels"]}
        for name in ("torch", "warp-lang", "mujoco-warp", "rsl-rl-lib"):
            assert versions[name].split("+")[0] == pinned[name]
        assert "mjlab" not in versions  # Bundled from the Git revision in requirements.txt.
        assert (versions["torch"].endswith("+cpu")) == (flavor == "cpu")
        assert any(n.startswith("nvidia-") for n in versions) == (flavor == "cuda")
    os.environ["WORKSHOP_RUNTIME_MANIFESTS"] = str(ROOT / "resources" / "runtime")
    try:
        for flavor in runtime_install.FLAVORS:
            runtime = runtime_install.load(flavor)  # Every shipped entry passes the checks.
            assert runtime.download_bytes > 1e8
    finally:
        del os.environ["WORKSHOP_RUNTIME_MANIFESTS"]


def test_manifest_entries_must_be_https_from_known_hosts(runtimes, tmp_path):
    path = tmp_path / "manifests" / "cpu.json"
    manifest = json.loads(path.read_text())
    for field, value in (
        ("url", "http://files.pythonhosted.org/packages/demo/x-1.0-py3-none-any.whl"),
        ("url", "https://example.com/x-1.0-py3-none-any.whl"),
        ("sha256", "not-a-hash"),
    ):
        broken = json.loads(json.dumps(manifest))
        broken["wheels"][0][field] = value
        path.write_text(json.dumps(broken))
        with pytest.raises(ValueError, match="unexpected entry"):
            runtime_install.load("cpu")


def test_install_resumes_verifies_and_activates_the_runtime(runtimes, tmp_path):
    served, requests = runtimes
    runtime = runtime_install.load("cpu")
    assert runtime_install.active() is None and not runtime.installed
    # A download interrupted halfway resumes where it stopped.
    downloads = data_root() / "runtime" / "downloads"
    downloads.mkdir(parents=True)
    first = runtime.wheels[0]
    (downloads / f"{first.filename}.part").write_bytes(served[first.url][:100])
    seen = []
    runtime_install.install(runtime, lambda done, total, phase: seen.append((done, total, phase)))
    assert requests[0].headers["range"] == "bytes=100-"
    downloaded = [s for s in seen if s[2] == "Downloading"]
    assert downloaded[-1][0] == downloaded[-1][1] == runtime.download_bytes
    assert seen[-1] == (2, 2, "Installing")
    assert runtime.installed and not downloads.exists()
    site = runtime.site_packages
    assert (site / "physics_extra.py").is_file()  # From the wheel's .data/purelib.
    assert not (site / "physics_demo-1.0.data").exists()
    assert os.access(site / "physics_demo" / "bin" / "ptxas", os.X_OK)
    assert runtime_install.active() == runtime
    assert runtime_install.default_device() == "cpu"
    runtime_install.activate()
    import physics_demo
    import warp_demo

    assert physics_demo.VALUE == "installed" and warp_demo.KERNELS == 3
    # Training and Blender workers inherit the settings and activate it themselves.
    worker = subprocess.run(
        [sys.executable, "-c", "from workshop.runtime_install import activate\n"
         "activate()\nimport physics_demo, physics_extra\nprint(physics_demo.VALUE)"],
        env=dict(os.environ, PYTHONPATH=str(ROOT / "backend")),
        capture_output=True,
        text=True,
    )  # fmt: skip
    assert worker.stdout.strip() == "installed", worker.stderr


def test_tampered_downloads_and_cancelling_install_nothing(runtimes, tmp_path):
    served, _ = runtimes
    runtime = runtime_install.load("cuda")
    first = runtime.wheels[0]
    good = served[first.url]
    served[first.url] = good[:-1] + b"x"
    with pytest.raises(ValueError, match="did not match its pinned checksum"):
        runtime_install.install(runtime)
    assert not runtime.installed and runtime_install.active() is None
    served[first.url] = good
    with pytest.raises(runtime_install.Cancelled):
        runtime_install.install(runtime, cancelled=lambda: True)
    assert not runtime.installed
    assert not list((data_root() / "runtime").glob(".*.partial"))


def test_install_checks_free_space_first(runtimes, monkeypatch):
    runtime = runtime_install.load("cuda")
    monkeypatch.setattr(
        runtime_install.shutil, "disk_usage", lambda path: type("Usage", (), {"free": 10})()
    )
    with pytest.raises(ValueError, match="free in"):
        runtime_install.install(runtime)


def test_physics_without_a_runtime_explains_how_to_get_it(monkeypatch):
    monkeypatch.setenv("WORKSHOP_RUNTIME_MANIFESTS", "/nonexistent")
    assert "Set up physics" in runtime_install.missing_message()
    monkeypatch.delenv("WORKSHOP_RUNTIME_MANIFESTS")
    assert "requirements.txt" in runtime_install.missing_message()
    monkeypatch.setenv("WORKSHOP_DEVICE", "cpu")
    assert runtime_install.default_device() == "cpu"


def test_unsafe_wheel_paths_are_refused(tmp_path):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        archive.writestr("../escape.py", "x = 1\n")
    path = tmp_path / "bad-1.0-py3-none-any.whl"
    path.write_bytes(stream.getvalue())
    with pytest.raises(ValueError, match="unsafe path"):
        runtime_install.unpack(path, tmp_path / "site")
    assert not (tmp_path / "escape.py").exists()


def test_default_device_uses_a_gpu_only_if_it_can_run_mujoco_warp(runtimes, monkeypatch):
    """GPU first; a GPU older than Volta, whose kernels fail to compile, falls back to the
    CPU; WORKSHOP_DEVICE always wins."""
    monkeypatch.setattr(runtime_install, "active", lambda: None)
    monkeypatch.setattr(runtime_install, "nvidia_gpu", lambda: ("NVIDIA RTX", 13020))
    monkeypatch.setattr(runtime_install, "gpu_compute_capability", lambda: (8, 6))
    assert runtime_install.default_device() == "cuda:0"
    monkeypatch.setattr(runtime_install, "gpu_compute_capability", lambda: None)
    assert runtime_install.default_device() == "cuda:0"  # Unknown: try the GPU.
    monkeypatch.setattr(runtime_install, "nvidia_gpu", lambda: ("NVIDIA TITAN Xp", 12020))
    monkeypatch.setattr(runtime_install, "gpu_compute_capability", lambda: (6, 1))
    assert runtime_install.default_device() == "cpu"
    monkeypatch.setenv("WORKSHOP_DEVICE", "cuda:0")
    assert runtime_install.default_device() == "cuda:0"
    monkeypatch.delenv("WORKSHOP_DEVICE")
    monkeypatch.setattr(runtime_install, "nvidia_gpu", lambda: None)
    assert runtime_install.default_device() == "cpu"


GL = os.getenv("WORKSHOP_TEST_DESKTOP") == "1"


@pytest.mark.skipif(not GL, reason="Requires the native Qt desktop")
def test_setup_dialog_offers_what_this_machine_can_run(qt_app, runtimes, monkeypatch):
    from PySide6.QtTest import QTest
    from test_desktop import wait_for
    from workshop.desktop.runtime_dialog import RuntimeDialog

    monkeypatch.setattr(runtime_install, "nvidia_gpu", lambda: None)
    dialog = RuntimeDialog()
    buttons = {b.property("flavor"): b for b in dialog.choices.buttons()}
    assert not buttons["cuda"].isEnabled() and buttons["cpu"].isChecked()
    assert "No NVIDIA GPU" in dialog.found.text()
    monkeypatch.setattr(runtime_install, "nvidia_gpu", lambda: ("NVIDIA RTX", 13020))
    dialog = RuntimeDialog()
    buttons = {b.property("flavor"): b for b in dialog.choices.buttons()}
    assert buttons["cuda"].isChecked() and "CUDA 13.2" in dialog.found.text()
    buttons["cpu"].setChecked(True)
    dialog.show()
    dialog.start.click()
    wait_for(lambda: dialog.result() == dialog.DialogCode.Accepted)
    QTest.qWait(10)
    assert runtime_install.active().flavor == "cpu"
    assert Path(runtime_install.active().site_packages).is_dir()


def test_blender_downloads_on_request_and_becomes_workshops_blender(tmp_path, monkeypatch):
    import shutil
    import tarfile

    from workshop.external import blender_install, providers

    monkeypatch.setenv("WORKSHOP_DATA", str(tmp_path / "data"))
    monkeypatch.delenv("WORKSHOP_BLENDER", raising=False)
    monkeypatch.setattr(
        providers.shutil, "which", lambda name: None if name == "blender" else shutil.which(name)
    )
    assert providers.BlenderProvider.from_environment().executable is None
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w:xz") as archive:
        script = b"#!/bin/sh\necho Blender 5.2.1\n"
        info = tarfile.TarInfo("blender-5.2.1-linux-x64/blender")
        info.size, info.mode = len(script), 0o755
        archive.addfile(info, io.BytesIO(script))
    data = stream.getvalue()
    fake = blender_install.ARCHIVE.__class__(
        name="blender",
        version="5.2.1",
        url=blender_install.ARCHIVE.url,
        sha256=hashlib.sha256(data).hexdigest(),
        size=len(data),
    )
    monkeypatch.setattr(blender_install, "ARCHIVE", fake)
    monkeypatch.setattr(blender_install, "NEEDED", 1)
    monkeypatch.setattr(
        runtime_install,
        "client",
        lambda: httpx.Client(
            transport=httpx.MockTransport(lambda r: httpx.Response(200, content=data))
        ),
    )
    executable = blender_install.install()
    assert executable == data_root() / "blender" / "blender-5.2.1-linux-x64" / "blender"
    assert os.access(executable, os.X_OK)
    assert not (data_root() / "blender" / "blender-5.2.1-linux-x64.tar.xz").exists()
    assert providers.BlenderProvider.from_environment().executable == executable
    monkeypatch.setenv("WORKSHOP_BLENDER", "/opt/my/blender")
    assert str(providers.BlenderProvider.from_environment().executable) == "/opt/my/blender"
