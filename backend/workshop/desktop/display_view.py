"""The editor's three.js view (resources/viewer), with SceneView's interface.

Each scene version compiles the same render model as the MuJoCo view; display_scene
turns it into a payload the page draws, and poses follow every snapshot. Files reach the
page through a private `workshop://` scheme: the viewer itself, this scene's meshes and
textures, and environments' display files from the project's asset store. The model is
never stepped here.
"""

import itertools
import json
import re
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mujoco
import numpy as np
from PySide6.QtCore import (
    QBuffer,
    QByteArray,
    QEvent,
    QFile,
    QIODevice,
    QObject,
    Qt,
    QTimer,
    QUrl,
    Signal,
    Slot,
)
from PySide6.QtWebChannel import QWebChannel
from PySide6.QtWebEngineCore import (
    QWebEnginePage,
    QWebEngineProfile,
    QWebEngineSettings,
    QWebEngineUrlRequestJob,
    QWebEngineUrlScheme,
    QWebEngineUrlSchemeHandler,
)
from PySide6.QtWebEngineWidgets import QWebEngineView

from ..assets import SUFFIXES
from ..scene import Snapshot
from .display_scene import ViewScene, build_view_scene, outline_box, poses
from .framing import keep_in_sight
from .render_model import RenderModel, compile_render_model

SCHEME = b"workshop"
ASSET_NAME = re.compile(r"[a-f0-9]{64}\.[a-z0-9]{2,5}")
VIEWER = Path(__file__).resolve().parents[3] / "resources" / "viewer"
MEDIA = {
    ".html": "text/html",
    ".js": "text/javascript",
    ".json": "application/json",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".hdr": "image/vnd.radiance",
    ".exr": "image/x-exr",
    ".glb": "model/gltf-binary",
    ".bin": "application/octet-stream",
    ".wasm": "application/wasm",
}


_VIEWS: "weakref.WeakValueDictionary[int, DisplayView]" = weakref.WeakValueDictionary()
_IDS = itertools.count(1)
_HANDLER = None


def _route(host, path):
    """workshop://view-<id>/<area>/<path> to that view's files, if it still exists."""
    if not host.startswith("view-") or not host[5:].isdigit():
        return None
    view = _VIEWS.get(int(host[5:]))
    area, _, rest = path.partition("/")
    return view._resolve(area, rest) if view is not None else None


def _profile():
    global _HANDLER
    profile = QWebEngineProfile.defaultProfile()
    if _HANDLER is None:
        _HANDLER = _Files(_route, profile)
        profile.installUrlSchemeHandler(SCHEME, _HANDLER)
    return profile


def register_scheme():
    """Declare workshop:// before the QApplication exists, as Qt WebEngine requires."""
    if QWebEngineUrlScheme.schemeByName(SCHEME).name() == SCHEME:
        return
    scheme = QWebEngineUrlScheme(SCHEME)
    scheme.setSyntax(QWebEngineUrlScheme.Syntax.Host)
    scheme.setFlags(
        QWebEngineUrlScheme.Flag.SecureScheme
        | QWebEngineUrlScheme.Flag.CorsEnabled
        | QWebEngineUrlScheme.Flag.LocalAccessAllowed
        | QWebEngineUrlScheme.Flag.FetchApiAllowed
    )
    QWebEngineUrlScheme.registerScheme(scheme)


class _Files(QWebEngineUrlSchemeHandler):
    def __init__(self, resolve, parent=None):
        super().__init__(parent)
        self._resolve = resolve

    def requestStarted(self, job: QWebEngineUrlRequestJob) -> None:
        url = job.requestUrl()
        try:
            found = self._resolve(url.host(), url.path().lstrip("/"))
        except Exception:
            found = None
        if found is None:
            job.fail(QWebEngineUrlRequestJob.Error.UrlNotFound)
            return
        data, media = found
        buffer = QBuffer(job)
        buffer.setData(QByteArray(data))
        buffer.open(QIODevice.OpenModeFlag.ReadOnly)
        job.reply(media.encode(), buffer)


class _Bridge(QObject):
    """What the page calls back: readiness, loaded versions, errors, clicks, camera."""

    def __init__(self, view):
        super().__init__(view)
        self._view = view

    @Slot()
    def ready(self):
        self._view._page_ready()

    @Slot(int)
    def loaded(self, version):
        self._view._page_loaded(version)

    @Slot(str)
    def failed(self, message):
        self._view._failed = True
        self._view.render_failed.emit(message)

    @Slot(str)
    def selected(self, entity_id):
        self._view.selected.emit(entity_id)

    @Slot(str)
    def cameraMoved(self, state):
        self._view.camera._take(json.loads(state))


class ViewCamera:
    """MuJoCo's free-camera parameters, which the page follows and reports back."""

    def __init__(self, changed):
        object.__setattr__(self, "_changed", changed)
        object.__setattr__(self, "lookat", np.array([0.0, 0.0, 1.0]))
        object.__setattr__(self, "distance", 7.0)
        object.__setattr__(self, "azimuth", 120.0)
        object.__setattr__(self, "elevation", -24.0)
        object.__setattr__(self, "orthographic", False)

    def __setattr__(self, name, value):
        object.__setattr__(self, name, np.array(value, dtype=float) if name == "lookat" else value)
        self._changed()

    def state(self) -> dict:
        return {
            "lookat": [float(v) for v in self.lookat],
            "distance": float(self.distance),
            "azimuth": float(self.azimuth),
            "elevation": float(self.elevation),
            "orthographic": bool(self.orthographic),
        }

    def _take(self, state):
        for key in ("distance", "azimuth", "elevation", "orthographic"):
            object.__setattr__(self, key, state[key])
        object.__setattr__(self, "lookat", np.array(state["lookat"], dtype=float))


class DisplayView(QWebEngineView):
    selected = Signal(str)
    render_failed = Signal(str)
    key_pressed = Signal(int)
    model_changed = Signal()
    _model_ready = Signal(object, str, int)

    def __init__(self, snapshot: Snapshot, assets=None):
        super().__init__()
        self.setMinimumSize(400, 250)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._latest = snapshot
        self.assets = assets
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="workshop-display")
        self._closing = False
        self._loading_version = None
        self._ready = False
        self._shown_version = None
        self._failed = False  # The last build or page load failed; Home retries it.
        self._view_scene: ViewScene | None = None
        self.selected_id = "cube"
        self.show_grid = False
        self.show_shadows = True
        self._pose_queued = False
        self._camera_queued = False
        self.camera = ViewCamera(self._queue_camera)
        # The default profile lives as long as the application (and in Qt 6 keeps nothing
        # on disk), so views and their pages come and go freely; one handler routes each
        # request to its view by the view's id in the URL's host.
        self._id = next(_IDS)
        _VIEWS[self._id] = self
        self.base = f"workshop://view-{self._id}"
        page = QWebEnginePage(_profile(), self)
        page.settings().setAttribute(QWebEngineSettings.WebAttribute.WebGLEnabled, True)
        page.settings().setAttribute(
            QWebEngineSettings.WebAttribute.Accelerated2dCanvasEnabled, True
        )
        self.setPage(page)
        self._channel = QWebChannel(page)
        self._channel.registerObject("bridge", _Bridge(self))
        page.setWebChannel(self._channel)
        self._model_ready.connect(self._accept_model)
        self._built = compile_render_model(snapshot.scene, assets)
        self.model = self._built.model
        self.data = mujoco.MjData(self.model)
        self.entities = snapshot.scene.entities
        self.states = snapshot.entities
        self.reset_camera()
        self.apply_snapshot(snapshot)
        self.load(QUrl(f"{self.base}/viewer/index.html"))

    # --- what the window reads -------------------------------------------------------
    @property
    def missing_appearance(self) -> tuple[str, ...]:
        return self._built.missing

    @property
    def definition(self):
        return self._built.definition

    @property
    def loading(self) -> bool:
        """Until the page draws the newest scene; a failed or not yet started page does
        not hold the editor's controls."""
        if self._built.definition.version != self._latest.scene.version:
            return True
        return (
            self._ready
            and not self._failed
            and self._shown_version != self._built.definition.version
        )

    # --- files the page fetches ------------------------------------------------------
    def _resolve(self, host, path):
        if host == "viewer":
            if path == "qwebchannel.js":
                source = QFile(":/qtwebchannel/qwebchannel.js")
                if source.open(QIODevice.OpenModeFlag.ReadOnly):
                    return bytes(source.readAll()), "text/javascript"
                return None
            file = (VIEWER / path).resolve()
            if VIEWER not in file.parents or not file.is_file():
                return None
            return file.read_bytes(), MEDIA.get(file.suffix, "application/octet-stream")
        if host == "scene":
            version, _, name = path.partition("/")
            scene = self._view_scene
            if scene is None or str(scene.version) != version:
                return None
            return scene.files.get(name)
        if host == "asset" and self.assets is not None:
            # Content-addressed files, named as the store keeps them: <sha256>.<suffix>.
            if not ASSET_NAME.fullmatch(path):
                return None
            file = Path(self.assets.root) / path
            if file.is_symlink() or not file.is_file():
                return None
            return file.read_bytes(), MEDIA.get(file.suffix, "application/octet-stream")
        return None

    # --- scene versions and poses ----------------------------------------------------
    def apply_snapshot(self, snapshot: Snapshot) -> None:
        self._latest = snapshot
        if snapshot.scene.version != self._built.definition.version:
            if self._loading_version != snapshot.scene.version and not self._closing:
                self._loading_version = snapshot.scene.version
                future = self._executor.submit(compile_render_model, snapshot.scene, self.assets)

                def completed(result):
                    try:
                        built, error = result.result(), ""
                    except Exception as exception:
                        built, error = None, str(exception)
                    if not self._closing:
                        self._model_ready.emit(built, error, snapshot.scene.version)

                future.add_done_callback(completed)
            return
        self.entities = snapshot.scene.entities
        self.states = snapshot.entities
        self.data.time = snapshot.time
        for entity in snapshot.entities:
            address = self._built.roots.get(entity.id)
            if address is not None:
                self.data.qpos[address : address + 7] = (*entity.position, *entity.quaternion)
                mujoco.mju_normalize4(self.data.qpos[address + 3 : address + 7])
                addresses = self._built.joints[entity.id]
                for joint in entity.joints:
                    self.data.qpos[addresses[joint.name]] = joint.position
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_camlight(self.model, self.data)
        if self._view_scene is None or self._view_scene.version != self._built.definition.version:
            self._send_scene()
        else:
            self._queue_pose()

    def _accept_model(self, built: RenderModel | None, error: str, version: int) -> None:
        if version != self._latest.scene.version:
            return
        if error:
            self._failed = True
            self.render_failed.emit(error)
            return
        self._built = built
        self.model = built.model
        self.data = mujoco.MjData(self.model)
        self._view_scene = None
        self.apply_snapshot(self._latest)

    def _display(self):
        """The environment's display files as URLs the page can fetch, if it has them."""
        source = self._built.definition.source_environment
        display = getattr(source, "display", None) if source is not None else None
        if display is None:
            return None
        try:
            side = json.loads(self.assets.read(display.side))
            for ref in (display.glb, *display.lightmaps, *((display.sky,) if display.sky else ())):
                self.assets.read(ref)  # Hash-checked before the page asks for them.
        except Exception:
            return None  # Missing or altered: the render files stand in.
        for entry in (side.get("lightmaps") or {}).values():
            entry["url"] = f"{self.base}/asset/{entry['sha256']}.exr"
        sky = display.sky
        return {
            "glb": f"{self.base}/asset/{display.glb.sha256}.glb",
            "sky": f"{self.base}/asset/{sky.sha256}{SUFFIXES[sky.media_type]}" if sky else None,
            "side": side,
        }

    def _send_scene(self):
        self._view_scene = build_view_scene(
            self._built, self.data, self._display(), base=f"{self.base}/scene"
        )
        if self._ready:
            self._run(f"workshop.load({json.dumps(self._view_scene.payload)})")

    def _queue_pose(self):
        if not self._pose_queued:
            self._pose_queued = True
            QTimer.singleShot(0, self._send_pose)

    def _send_pose(self):
        self._pose_queued = False
        scene = self._view_scene
        if not self._ready or scene is None or self._shown_version != scene.version:
            return
        entity = next((e for e in self.entities if e.id == self.selected_id), None)
        state = next((s for s in self.states if s.id == self.selected_id), None)
        message = poses(scene, self.data, outline_box(entity, state))
        self._run(f"workshop.pose({json.dumps(message)})")

    def _queue_camera(self):
        if not self._camera_queued:
            self._camera_queued = True
            QTimer.singleShot(0, self._send_camera)

    def _send_camera(self):
        self._camera_queued = False
        if self._ready:
            self._run(f"workshop.camera({json.dumps(self.camera.state())})")

    def _run(self, script):
        # Until the page reports ready, its API does not exist; _page_ready sends the
        # current camera, grid, shadows, selection and scene.
        if self._ready and not self._closing:
            self.page().runJavaScript(script)

    def _page_ready(self):
        self._ready = True
        self._send_camera()
        self._run(f"workshop.grid({json.dumps(self.show_grid)})")
        self._run(f"workshop.shadows({json.dumps(self.show_shadows)})")
        self._run(f"workshop.select({json.dumps(self.selected_id)})")
        if self._view_scene is not None:
            self._run(f"workshop.load({json.dumps(self._view_scene.payload)})")
        # Keys typed in the page reach the window's shortcuts like the MuJoCo view's.
        proxy = self.focusProxy()
        if proxy is not None:
            proxy.installEventFilter(self)

    def _page_loaded(self, version):
        self._shown_version = version
        self._failed = False
        self._send_pose()
        self.model_changed.emit()

    def eventFilter(self, watched, event):
        if (
            event.type() == QEvent.Type.KeyPress
            and not event.modifiers()
            and not event.isAutoRepeat()
        ):
            self.key_pressed.emit(event.key())
        return False

    # --- what the window calls -------------------------------------------------------
    def set_selection(self, entity_id: str) -> None:
        self.selected_id = entity_id
        self._run(f"workshop.select({json.dumps(entity_id)})")
        self._queue_pose()

    def reset_camera(self) -> None:
        self.camera.lookat = (0, 0, 1)
        self.camera.distance = 7
        self.camera.azimuth = 120
        self.camera.elevation = -24
        if self._failed:
            # As the MuJoCo view does: Home retries a build or page load that failed.
            self._failed = False
            self._loading_version = None
            self._view_scene = None
            self.apply_snapshot(self._latest)

    def frame_selection(self) -> None:
        entity = next((item for item in self.entities if item.id == self.selected_id), None)
        state = next((item for item in self.states if item.id == self.selected_id), None)
        if entity is not None and state is not None:
            self.camera.lookat = state.position
            self.camera.distance = (
                5
                if entity.shape == "plane"
                else max(entity.size) * (3 if entity.shape == "robot" else 5)
            )
            root = self._built.roots.get(entity.id)
            if root is not None:
                keep_in_sight(self.model, self.data, root, entity.size, self.camera)

    def set_orthographic(self, enabled: bool) -> None:
        self.camera.orthographic = enabled

    def set_grid(self, enabled: bool) -> None:
        self.show_grid = enabled
        self._run(f"workshop.grid({json.dumps(enabled)})")

    def set_shadows(self, enabled: bool) -> None:
        self.show_shadows = enabled
        self._run(f"workshop.shadows({json.dumps(enabled)})")

    def isValid(self) -> bool:  # noqa: N802 - SceneView's QOpenGLWidget name, waited on.
        """Whether the view can draw: its page is up and has the scene's API."""
        return self._ready

    def release(self) -> None:
        """The window is closing: stop building and let the page go."""
        self._closing = True
        self._executor.shutdown(wait=False, cancel_futures=True)
        self.stop()
