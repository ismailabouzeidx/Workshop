"""mjlab's reward, observation, termination, event and metric terms, by name.

Library first: Workshop does not write its own terms. The catalog reads mjlab's MDP
modules and names each term after the family that defines it, for example
"mdp.time_out", "velocity.track_linear_velocity" or "dr.geom_friction". A term's
parameters come from its signature, so a spec is checked against what the function
really accepts, and its docstring explains it to whoever writes the spec.
"""

import importlib
import inspect
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

# Defining module prefix -> family name; the most specific prefix wins.
FAMILIES = (
    ("mjlab.envs.mdp.dr", "dr"),
    ("mjlab.envs.mdp", "mdp"),
    ("mjlab.tasks.velocity.mdp", "velocity"),
    ("mjlab.tasks.manipulation.mdp", "manipulation"),
    ("mjlab.tasks.tracking.mdp", "tracking"),
)
KINDS = {
    "rewards": "reward",
    "observations": "observation",
    "terminations": "termination",
    "events": "event",
    "metrics": "metric",
    "curriculums": "curriculum",
}


@dataclass(frozen=True)
class Entry:
    name: str
    kind: str
    target: Any
    parameters: tuple[inspect.Parameter, ...]

    @property
    def doc(self):
        return inspect.getdoc(self.target) or ""

    def summary(self):
        """Name, kind, parameters and the first paragraph of the docstring."""
        described = self.describe()
        return {
            "name": self.name,
            "kind": self.kind,
            "parameters": described["parameters"],
            "doc": self.doc.split("\n\n", 1)[0][:300],
        }

    def describe(self):
        """What a spec author needs: kind, parameters with defaults, and the docstring."""
        parameters = {}
        for parameter in self.parameters:
            default = parameter.default
            parameters[parameter.name] = {
                "type": str(parameter.annotation).replace("'", "")
                if parameter.annotation is not inspect.Parameter.empty
                else "any",
                **({} if default is inspect.Parameter.empty else {"default": plain(default)}),
            }
        return {"kind": self.kind, "parameters": parameters, "doc": self.doc[:600]}


def plain(value):
    """A default value as JSON: entity selections become their names."""
    from mjlab.managers.scene_entity_config import SceneEntityCfg

    if isinstance(value, SceneEntityCfg):
        return {"entity": value.name}
    if isinstance(value, tuple | list):
        return [plain(item) for item in value]
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, str | int | float | bool) or value is None:
        return value
    return repr(value)


def family(module):
    return next((name for prefix, name in FAMILIES if module.startswith(prefix)), None)


def kind(module):
    if module.startswith("mjlab.envs.mdp.dr"):
        return "event"  # Domain randomization runs at startup, reset or intervals.
    return KINDS.get(module.rsplit(".", 1)[-1])


@lru_cache(maxsize=1)
def catalog():
    entries = {}
    for prefix, _ in FAMILIES:
        module = importlib.import_module(prefix)
        for attribute in dir(module):
            target = getattr(module, attribute)
            if attribute.startswith("_") or not (
                inspect.isfunction(target) or inspect.isclass(target)
            ):
                continue
            defined = getattr(target, "__module__", "")
            if family(defined) is None or kind(defined) is None:
                continue
            call = target.__call__ if inspect.isclass(target) else target
            try:
                parameters = list(inspect.signature(call).parameters.values())
            except (TypeError, ValueError):
                continue
            if inspect.isclass(target):
                parameters = parameters[1:]  # self
            if not parameters or parameters[0].name != "env":
                continue
            parameters = parameters[1:]
            if parameters and parameters[0].name == "env_ids":
                parameters = parameters[1:]  # Events and curricula get them from mjlab.
            name = f"{family(defined)}.{target.__name__}"
            entries[name] = Entry(name, kind(defined), target, tuple(parameters))
    return dict(sorted(entries.items()))


def search(kind=None, query=""):
    """Catalog entries of `kind` whose name or docstring contains every word of `query`."""
    words = query.lower().split()
    return [
        found
        for found in catalog().values()
        if (kind is None or found.kind == kind)
        and all(word in f"{found.name} {found.doc}".lower() for word in words)
    ]


def entry(name, expected):
    """The catalog entry `name`, which must be a term of the `expected` kind."""
    found = catalog().get(name)
    if found is None:
        suffix = name.rsplit(".", 1)[-1]
        similar = [n for n, e in catalog().items() if n.endswith(f".{suffix}") or suffix in n]
        hint = f" Similar: {', '.join(similar[:6])}." if similar else ""
        raise ValueError(f"No term {name!r} in the catalog.{hint}")
    if found.kind != expected:
        raise ValueError(f"{name} is a {found.kind} term, not a {expected} term.")
    return found


ROLE = re.compile(r"\{(\w+)\}")


def substitute(value, roles):
    """Replace "{base}"-style role names with the robot's own part names."""
    if isinstance(value, str):
        whole = ROLE.fullmatch(value)
        if whole:
            if whole.group(1) not in roles:
                raise ValueError(f"Unknown robot part {value!r}; known: {sorted(roles)}.")
            return roles[whole.group(1)]
        return ROLE.sub(lambda m: str(substitute(m.group(0), roles)), value)
    if isinstance(value, list | tuple):
        expanded = []
        for item in value:
            item = substitute(item, roles)
            expanded.extend(item if isinstance(item, list) else [item])
        return expanded
    if isinstance(value, dict):
        # A key that is a role, such as a joint pattern, is substituted too; a setting
        # for parts the robot lacks, such as a quadruped's arms, is left out.
        found = {}
        for key, item in value.items():
            if ROLE.fullmatch(key):
                key = substitute(key, roles)
                if not key:
                    continue
            found[key] = substitute(item, roles)
        return found
    return value


def entity(value):
    """A spec's entity selection, {"entity": "robot", "bodies": [...]}, for mjlab."""
    from mjlab.managers.scene_entity_config import SceneEntityCfg

    if isinstance(value, str):
        return SceneEntityCfg(value)
    if not isinstance(value, dict):
        raise ValueError("Select an entity as {'entity': 'robot', 'joints': [...]}.")
    fields = {
        "joints": "joint_names",
        "bodies": "body_names",
        "geoms": "geom_names",
        "sites": "site_names",
        "actuators": "actuator_names",
    }
    unknown = set(value) - {"entity", "preserve_order", *fields}
    if unknown:
        raise ValueError(f"Entity selections take entity, {', '.join(fields)}; not {unknown}.")
    selection = {
        target: tuple(value[key]) if isinstance(value[key], list) else value[key]
        for key, target in fields.items()
        if key in value
    }
    return SceneEntityCfg(
        value.get("entity", "robot"),
        preserve_order=bool(value.get("preserve_order", False)),
        **selection,
    )


def tuples(value):
    """JSON arrays as the tuples mjlab's configurations expect."""
    if isinstance(value, list):
        return tuple(tuples(item) for item in value)
    if isinstance(value, dict):
        return {key: tuples(item) for key, item in value.items()}
    return value


def parameters(found, params, roles):
    """A term's params, checked against its signature and converted for mjlab."""
    accepted = {p.name: p for p in found.parameters}
    unknown = set(params) - set(accepted)
    if unknown:
        raise ValueError(
            f"{found.name} has no parameter {', '.join(sorted(unknown))}; "
            f"it takes {', '.join(accepted) or 'nothing'}."
        )
    missing = [
        name
        for name, p in accepted.items()
        if p.default is inspect.Parameter.empty
        and p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL)
        and name not in params
    ]
    if missing:
        raise ValueError(f"{found.name} needs {', '.join(missing)}.")
    converted = {}
    for name, value in params.items():
        value = substitute(value, roles)
        annotation = str(accepted[name].annotation)
        default = accepted[name].default
        if "SceneEntityCfg" in annotation or type(default).__name__ == "SceneEntityCfg":
            value = entity(value)
        elif "dict[int" in annotation and isinstance(value, dict):
            value = {int(key): tuples(item) for key, item in value.items()}
        else:
            value = tuples(value)
        converted[name] = value
    return converted
