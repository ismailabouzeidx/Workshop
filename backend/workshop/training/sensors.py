"""Task-scoped robot mounts and MuJoCo sensors for mjlab training and evaluation."""

import math
from dataclasses import dataclass
from xml.etree import ElementTree as ET

from . import catalog
from .spec import NativeSensor, SensorMount
from .task import learning_spec


@dataclass(frozen=True)
class PlanarLidarPattern:
    """mjlab supplies the batched raycaster. Each beam starts at the same site."""

    beams: int

    def generate_rays(self, mj_model, device):
        import torch

        angles = torch.arange(self.beams, dtype=torch.float32, device=device) * (
            math.tau / self.beams
        )
        rays = torch.stack((angles.cos(), angles.sin(), torch.zeros_like(angles)), dim=-1)
        return torch.zeros_like(rays), rays


def mount_site(name):
    return f"workshop_mount_{name}"


def add_site(spec, name, mount, body):
    site = mount_site(name)
    if spec.site(site) is not None:
        raise ValueError(f"The robot already has a site named {site!r}.")
    body.add_site(
        name=site,
        pos=mount.position,
        quat=mount.quaternion,
        size=[mount.radius] * 3,
        group=5,
        rgba=[0, 0, 0, 0],
    )
    return site


def mount_attributes(spec, name, sensor, body):
    kind, mount = sensor.sensor_type, sensor.mount
    if kind.startswith("subtree") or kind in ("distance", "normal", "fromto"):
        if mount != SensorMount(link=mount.link):
            raise ValueError(f"{kind} measures the link itself and accepts only a link in mount.")
        return {"body" if kind.startswith("subtree") else "body1": body.name}
    if kind.startswith("frame"):
        return {"objtype": "site", "objname": add_site(spec, name, mount, body)}
    if kind in (
        "touch",
        "accelerometer",
        "velocimeter",
        "gyro",
        "force",
        "torque",
        "magnetometer",
        "rangefinder",
        "camprojection",
        "contact",
        "insidesite",
    ):
        return {"site": add_site(spec, name, mount, body)}
    raise ValueError(f"{kind} takes its native MJCF attributes instead of a link mount.")


def mjcf_value(value):
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, list | tuple):
        return " ".join(map(str, value))
    return str(value)


def add_native(spec, name, sensor, body, roles):
    import mujoco

    if spec.sensor(name) is not None:
        raise ValueError(f"The robot already has a sensor named {name!r}.")
    attrs = catalog.substitute(sensor.attributes, roles)
    mounted = mount_attributes(spec, name, sensor, body) if body is not None else {}
    repeated = attrs.keys() & {"name", *mounted}
    if repeated:
        raise ValueError(f"Sensor {name!r} already supplies {sorted(repeated)}.")
    # Let MuJoCo interpret each element's own attributes (including contact fields,
    # frame references and rangefinder outputs). Copy the parsed MjsSensor into the
    # robot spec so mjlab's entity attachment namespaces every object reference.
    element = ET.Element("mujoco")
    ET.SubElement(
        ET.SubElement(element, "sensor"),
        sensor.sensor_type,
        {"name": name, **{k: mjcf_value(v) for k, v in attrs.items()}, **mounted},
    )
    try:
        parsed = mujoco.MjSpec.from_string(ET.tostring(element, encoding="unicode"))
        source = parsed.sensors[0]
        fields = (
            "type",
            "objtype",
            "objname",
            "reftype",
            "refname",
            "intprm",
            "datatype",
            "needstage",
            "dim",
            "cutoff",
            "noise",
            "nsample",
            "interp",
            "delay",
            "interval",
            "userdata",
        )
        spec.add_sensor(name=name, **{key: getattr(source, key) for key in fields})
    except ValueError as error:
        raise ValueError(f"Invalid {sensor.sensor_type} sensor {name!r}: {error}") from error


def mounted_robot_spec(asset_id, sensors):
    from .bodies import plan

    spec = learning_spec(asset_id)
    roles = plan(asset_id).roles
    for name, sensor in sensors.items():
        body = None
        if sensor.mount is not None:
            link = catalog.substitute(sensor.mount.link, roles)
            body = spec.body(link) if isinstance(link, str) else None
            if body is None or body == spec.worldbody:
                links = ", ".join(b.name for b in spec.bodies if b.name and b.name != "world")
                raise ValueError(
                    f"Sensor {name!r} needs one link on {asset_id}, got {link!r}. Links: {links}."
                )
        if isinstance(sensor, NativeSensor):
            add_native(spec, name, sensor, body, roles)
        else:
            add_site(spec, name, sensor.mount, body)
    return spec
