from __future__ import annotations

import argparse
import copy
import json
import math
import re
import select
import sys
import time
from pathlib import Path
from typing import Any

import mujoco
import mujoco.viewer


COLORS: dict[str, list[float]] = {
  "red": [0.86, 0.16, 0.10, 1.0],
  "orange": [0.93, 0.39, 0.08, 1.0],
  "yellow": [0.94, 0.72, 0.10, 1.0],
  "green": [0.16, 0.62, 0.32, 1.0],
  "blue": [0.12, 0.38, 0.88, 1.0],
  "purple": [0.50, 0.24, 0.78, 1.0],
  "white": [0.88, 0.91, 0.89, 1.0],
  "gray": [0.40, 0.45, 0.42, 1.0],
  "black": [0.08, 0.10, 0.09, 1.0],
}


def _slug(value: str) -> str:
  candidate = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
  return candidate or "object"


def _quat_from_yaw(yaw_deg: float) -> list[float]:
  half = math.radians(yaw_deg) / 2.0
  return [math.cos(half), 0.0, 0.0, math.sin(half)]


class NativeScene:
  def __init__(self, g1_xml: Path) -> None:
    self.g1_xml = g1_xml
    self.objects: list[dict[str, Any]] = []
    self.revision = 0
    self.playing = False
    self.viewer: Any | None = None
    self.model: mujoco.MjModel | None = None
    self.data: mujoco.MjData | None = None
    self.force_expiry: dict[str, float] = {}
    self._rebuild()

  def _base_spec(self) -> mujoco.MjSpec:
    robot = next((item for item in self.objects if item["kind"] == "robot"), None)
    if robot:
      spec = mujoco.MjSpec.from_file(str(self.g1_xml))
      pelvis = spec.body("pelvis")
      pelvis.pos = [
        robot["position"][0],
        robot["position"][1],
        robot["position"][2] + 0.793,
      ]
      pelvis.quat = _quat_from_yaw(robot["yaw_deg"])
    else:
      spec = mujoco.MjSpec()
      spec.modelname = "workshop_scene"

    spec.option.timestep = 0.002
    spec.worldbody.add_geom(
      name="workshop_floor",
      type=mujoco.mjtGeom.mjGEOM_PLANE,
      size=[12.0, 12.0, 0.1],
      rgba=[0.19, 0.22, 0.20, 1.0],
      friction=[1.0, 0.005, 0.0001],
    )
    return spec

  def _rebuild(self) -> None:
    reopen = self.viewer is not None and self.viewer.is_running()
    if self.viewer is not None:
      self.viewer.close()
      self.viewer = None

    spec = self._base_spec()
    for item in self.objects:
      if item["kind"] == "primitive":
        self._add_primitive(spec, item)
      elif item["kind"] == "stairs":
        self._add_stairs(spec, item)

    self.model = spec.compile()
    self.data = mujoco.MjData(self.model)
    mujoco.mj_forward(self.model, self.data)
    self.force_expiry = {}
    self.revision += 1
    if reopen:
      self._open_viewer()

  @staticmethod
  def _add_primitive(spec: mujoco.MjSpec, item: dict[str, Any]) -> None:
    body = spec.worldbody.add_body(
      name=item["id"],
      pos=item["position"],
      quat=_quat_from_yaw(item["yaw_deg"]),
    )
    if item["dynamic"]:
      body.add_freejoint(name=f"{item['id']}_free")

    sx, sy, sz = item["dimensions"]
    shape = item["shape"]
    geom_type = {
      "cube": mujoco.mjtGeom.mjGEOM_BOX,
      "box": mujoco.mjtGeom.mjGEOM_BOX,
      "sphere": mujoco.mjtGeom.mjGEOM_SPHERE,
      "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER,
      "capsule": mujoco.mjtGeom.mjGEOM_CAPSULE,
    }[shape]
    if shape in {"cube", "box"}:
      size = [sx / 2.0, sy / 2.0, sz / 2.0]
    elif shape == "sphere":
      size = [sx / 2.0, 0.0, 0.0]
    else:
      size = [sx / 2.0, sz / 2.0, 0.0]
    body.add_geom(
      name=f"{item['id']}_geom",
      type=geom_type,
      size=size,
      rgba=COLORS[item["color"]],
      mass=1.0 if item["dynamic"] else None,
      density=None if item["dynamic"] else 0.0,
    )

  @staticmethod
  def _add_stairs(spec: mujoco.MjSpec, item: dict[str, Any]) -> None:
    body = spec.worldbody.add_body(
      name=item["id"],
      pos=item["position"],
      quat=_quat_from_yaw(item["yaw_deg"]),
    )
    steps = item["details"]["steps"]
    width = item["details"]["step_width"]
    height = item["details"]["step_height"]
    depth = item["details"]["step_depth"]
    for index in range(steps):
      total_height = height * (index + 1)
      body.add_geom(
        name=f"{item['id']}_step_{index + 1}",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[depth * (index + 0.5), 0.0, total_height / 2.0],
        size=[depth / 2.0, width / 2.0, total_height / 2.0],
        rgba=COLORS[item["color"]],
        density=0.0,
      )

  def _open_viewer(self) -> None:
    assert self.model is not None and self.data is not None
    if self.viewer is not None and self.viewer.is_running():
      return
    self.viewer = mujoco.viewer.launch_passive(
      self.model,
      self.data,
      show_left_ui=False,
      show_right_ui=False,
    )
    self.viewer.cam.lookat[:] = [0.4, 0.0, 0.7]
    self.viewer.cam.distance = 3.4
    self.viewer.cam.azimuth = 135.0
    self.viewer.cam.elevation = -18.0
    self.viewer.sync()

  def _close_viewer(self) -> None:
    if self.viewer is not None:
      self.viewer.close()
      self.viewer = None

  def _unique_id(self, name: str) -> str:
    base = _slug(name)
    existing = {item["id"] for item in self.objects}
    if base not in existing:
      return base
    for index in range(2, 100):
      candidate = f"{base}_{index}"
      if candidate not in existing:
        return candidate
    raise ValueError("The scene has too many objects with the same name.")

  def state(self) -> dict[str, Any]:
    viewer_running = self.viewer is not None and self.viewer.is_running()
    if self.viewer is not None and not viewer_running:
      self.viewer = None
    objects = copy.deepcopy(self.objects)
    if self.model is not None and self.data is not None:
      for item in objects:
        if not item["dynamic"]:
          continue
        body_name = "pelvis" if item["kind"] == "robot" else item["id"]
        body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if body_id < 0:
          continue
        authored = list(item["position"])
        position = self.data.xpos[body_id].tolist()
        if item["kind"] == "robot":
          position[2] -= 0.793
        item["position"] = [round(float(value), 5) for value in position]
        item["details"]["authored_position"] = authored
    return {
      "backend": "mujoco",
      "available": True,
      "viewer_running": viewer_running,
      "playing": self.playing,
      "simulation_time_s": round(float(self.data.time if self.data is not None else 0.0), 4),
      "revision": self.revision,
      "objects": objects,
      "last_error": None,
    }

  def command(self, name: str, args: dict[str, Any]) -> Any:
    if name == "inspect_scene":
      return self.state()
    if name == "clear_scene":
      self.objects = []
      self.playing = False
      self._rebuild()
      return self.state()
    if name == "spawn_robot":
      if any(item["kind"] == "robot" for item in self.objects):
        raise ValueError("The MVP scene supports one G1 robot at a time.")
      item = {
        "id": self._unique_id(args["name"]),
        "name": args["name"],
        "kind": "robot",
        "position": [args["x"], args["y"], args["z"]],
        "yaw_deg": args["yaw_deg"],
        "color": None,
        "shape": None,
        "dimensions": None,
        "dynamic": True,
        "details": {"asset": "unitree_g1_29dof"},
      }
      self.objects.append(item)
      self._rebuild()
      return item
    if name == "spawn_primitive":
      item = {
        "id": self._unique_id(args["name"]),
        "name": args["name"],
        "kind": "primitive",
        "position": [args["x"], args["y"], args["z"]],
        "yaw_deg": args["yaw_deg"],
        "color": args["color"],
        "shape": args["shape"],
        "dimensions": [args["size_x"], args["size_y"], args["size_z"]],
        "dynamic": args["dynamic"],
        "details": {},
      }
      self.objects.append(item)
      self._rebuild()
      return item
    if name == "spawn_stairs":
      item = {
        "id": self._unique_id(args["name"]),
        "name": args["name"],
        "kind": "stairs",
        "position": [args["x"], args["y"], args["z"]],
        "yaw_deg": args["yaw_deg"],
        "color": args["color"],
        "shape": None,
        "dimensions": [
          args["step_depth"] * args["steps"],
          args["step_width"],
          args["step_height"] * args["steps"],
        ],
        "dynamic": False,
        "details": {
          "steps": args["steps"],
          "step_width": args["step_width"],
          "step_height": args["step_height"],
          "step_depth": args["step_depth"],
        },
      }
      self.objects.append(item)
      self._rebuild()
      return item
    if name == "set_scene_object_pose":
      item = self._find(args["object_id"])
      item["position"] = [args["x"], args["y"], args["z"]]
      item["yaw_deg"] = args["yaw_deg"]
      self._rebuild()
      return item
    if name == "remove_scene_object":
      item = self._find(args["object_id"])
      self.objects.remove(item)
      self._rebuild()
      return {"removed": item["id"], "state": self.state()}
    if name == "open_scene_viewer":
      self._open_viewer()
      return self.state()
    if name == "close_scene_viewer":
      self._close_viewer()
      return self.state()
    if name == "play_scene":
      self.playing = True
      return self.state()
    if name == "pause_scene":
      self.playing = False
      return self.state()
    if name == "step_scene":
      assert self.model is not None and self.data is not None
      for _ in range(args["steps"]):
        mujoco.mj_step(self.model, self.data)
      return self.state()
    if name == "reset_scene":
      assert self.model is not None and self.data is not None
      self.playing = False
      mujoco.mj_resetData(self.model, self.data)
      mujoco.mj_forward(self.model, self.data)
      return self.state()
    if name == "apply_scene_force":
      assert self.model is not None and self.data is not None
      item = self._find(args["object_id"])
      if not item["dynamic"]:
        raise ValueError(f"Object {item['id']} is static and cannot respond to an applied force.")
      body_name = "pelvis" if item["kind"] == "robot" else item["id"]
      body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
      if body_id < 0:
        raise ValueError(f"Object {item['id']} does not have a force-addressable body.")
      self.data.xfrc_applied[body_id, :3] = [args["force_x"], args["force_y"], args["force_z"]]
      self.force_expiry[item["id"]] = self.data.time + args["duration_s"]
      return {
        "object_id": item["id"],
        "force_n": [args["force_x"], args["force_y"], args["force_z"]],
        "duration_s": args["duration_s"],
      }
    raise ValueError(f"Unknown scene command: {name}")

  def _find(self, object_id: str) -> dict[str, Any]:
    item = next((candidate for candidate in self.objects if candidate["id"] == object_id), None)
    if item is None:
      raise ValueError(f"Scene object not found: {object_id}")
    return item

  def tick(self) -> None:
    assert self.model is not None and self.data is not None
    if self.playing:
      mujoco.mj_step(self.model, self.data)
    for object_id, expiry in list(self.force_expiry.items()):
      if self.data.time < expiry:
        continue
      item = self._find(object_id)
      body_name = "pelvis" if item["kind"] == "robot" else object_id
      body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
      if body_id >= 0:
        self.data.xfrc_applied[body_id, :] = 0.0
      del self.force_expiry[object_id]
    if self.viewer is not None:
      if self.viewer.is_running():
        self.viewer.sync()
      else:
        self.viewer = None

  def close(self) -> None:
    self._close_viewer()


def main() -> int:
  parser = argparse.ArgumentParser()
  parser.add_argument("--g1-xml", type=Path, required=True)
  args = parser.parse_args()
  scene = NativeScene(args.g1_xml.resolve())
  try:
    while True:
      ready, _, _ = select.select([sys.stdin], [], [], 0.002)
      if ready:
        line = sys.stdin.readline()
        if not line:
          break
        try:
          payload = json.loads(line)
          result = scene.command(payload["command"], payload.get("arguments", {}))
          response = {"ok": True, "result": result, "state": scene.state()}
        except Exception as error:
          response = {"ok": False, "error": str(error), "state": scene.state()}
        print(json.dumps(response, separators=(",", ":")), flush=True)
      scene.tick()
      if not scene.playing:
        time.sleep(0.006)
  finally:
    scene.close()
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
