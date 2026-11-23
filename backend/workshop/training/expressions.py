"""Custom task terms written as math over named quantities, never as code.

    exp(-square(base.height - 0.35) / 0.01)
    sum(contact.feet_ground_contact.air_time > 0.2) * (command.twist.x > 0.1)
    norm(joint.vel["FL_.*"])

An expression is parsed with Python's own parser and only a short list of node
kinds, quantity names and functions is accepted; anything else is refused with the
reason. Accepted expressions compile to closures over PyTorch tensors, one value per
environment, so a task gains a new reward or termination without Workshop running
code it was sent. No library covers this: sympy's parser evaluates its input, and
numexpr computes on NumPy arrays rather than the simulator's GPU tensors.

Quantities: base.{pos, height, quat, lin_vel, ang_vel, world_lin_vel, world_ang_vel,
gravity, heading}; joint.{pos, vel, acc, torque, default, offset} and body.{pos,
height, lin_vel, ang_vel} and site.{pos, height}, each selectable by a name pattern
such as joint.pos["FL_.*"]; contact.<sensor>.{found, force, air_time, contact_time,
last_air_time, last_contact_time} (how long the last completed swing or stance lasted);
height.<sensor> (terrain clearance) and distance.<sensor> (ray lengths, -1 for a miss);
sensor.<name> (the raw channels of a task-declared MuJoCo sensor);
ground.<sensor> (ground height under a ray sensor's frame, from its nearest hit);
world.{goal, step_height, inside, hurdle_height, last_hurdle} (the stairs' top
platform and step height, whether the base is within the terrain or generated world,
and the hurdle bars' height and how far the outermost bar reaches from the start);
object.<name>.{pos, height, quat, lin_vel, ang_vel} (the task's movable objects,
velocities in the world frame); command.<name>;
action; last_action; time. Vectors take .x, .y and
.z or an index. Positions are measured from where the robot starts, so x = 4 is 4 m
ahead of a robot a task starts facing +x; heights are above the ground there, or above
the table or counter an arm is bolted to.
"""

import ast
import math
import operator
import re
from collections.abc import Callable
from dataclasses import dataclass

NAMESPACES = (
    "base",
    "joint",
    "body",
    "site",
    "contact",
    "height",
    "distance",
    "sensor",
    "ground",
    "world",
    "object",
    "command",
)
WORLD = ("goal", "step_height", "inside", "hurdle_height", "last_hurdle")
OBJECT = ("pos", "height", "quat", "lin_vel", "ang_vel")
SCALARS = ("action", "last_action", "time")
BASE = {
    "pos": lambda e: robot(e).data.root_link_pos_w - start(e),
    "height": lambda e: robot(e).data.root_link_pos_w[:, 2] - e.scene.env_origins[:, 2],
    "quat": lambda e: robot(e).data.root_link_quat_w,
    "lin_vel": lambda e: robot(e).data.root_link_lin_vel_b,
    "ang_vel": lambda e: robot(e).data.root_link_ang_vel_b,
    "world_lin_vel": lambda e: robot(e).data.root_link_lin_vel_w,
    "world_ang_vel": lambda e: robot(e).data.root_link_ang_vel_w,
    "gravity": lambda e: robot(e).data.projected_gravity_b,
    "heading": lambda e: robot(e).data.heading_w,
}
# Per-part quantities: field -> mjlab entity data; heights and offsets are derived.
PARTS = {
    "joint": {
        "pos": "joint_pos",
        "vel": "joint_vel",
        "acc": "joint_acc",
        "torque": "joint_torques",
        "default": "default_joint_pos",
        "offset": None,
    },
    "body": {
        "pos": "body_link_pos_w",
        "height": None,
        "lin_vel": "body_link_lin_vel_w",
        "ang_vel": "body_link_ang_vel_w",
    },
    "site": {"pos": "site_pos_w", "height": None},
}
FINDERS = {"joint": "find_joints", "body": "find_bodies", "site": "find_sites"}
DEPTH = 48  # Nesting deeper than any readable expression; keeps evaluation shallow.
CONTACT = {
    "found": "found",
    "force": "force",
    "air_time": "current_air_time",
    "contact_time": "current_contact_time",
    "last_air_time": "last_air_time",
    "last_contact_time": "last_contact_time",
}
CONSTANTS = {"pi": math.pi, "e": math.e}
COMPONENTS = {"x": 0, "y": 1, "z": 2}


def guide():
    """The expression language in a paragraph, for whoever writes a spec."""
    parts = "; ".join(f"{kind}.{{{', '.join(fields)}}}" for kind, fields in PARTS.items())
    return (
        "Math over named quantities, one value per environment: + - * / ** %, comparisons, "
        "and, or, not, 'a if condition else b'. Functions: "
        f"{', '.join(FUNCTIONS)} (min and max reduce one vector or compare two). Quantities: "
        f"base.{{{', '.join(BASE)}}}; {parts}, each selectable by a name pattern such as "
        f'joint.pos["FL_.*"]; contact.<sensor>.{{{", ".join(CONTACT)}}}; height.<sensor>; '
        f"distance.<sensor>; sensor.<name>; ground.<sensor>; world.{{{', '.join(WORLD)}}}; "
        f"object.<name>.{{{', '.join(OBJECT)}}}; command.<name>; "
        f"{', '.join(SCALARS)}; {', '.join(CONSTANTS)}. Vectors take .x .y .z or [index]. "
        "Rewards, terminations and measures reduce to one value per environment with sum, "
        "mean, norm, any, all, count, min or max. Positions are measured from where the robot "
        "starts, so x = 4 is 4 m ahead of a robot a task starts facing +x; heights are above "
        "the ground there, or above the table or counter an arm is bolted to."
    )


def start(env):
    """Where each environment's robot starts, on its floor: positions are measured from
    there, as a task's objects are placed. An arm's floor is the top it is bolted to."""
    origin = env.scene.env_origins.clone()
    root = robot(env).data.default_root_state
    origin[:, :2] += root[:, :2]
    if getattr(robot(env), "is_fixed_base", False):
        origin[:, 2] += root[:, 2]
    return origin


def torch():
    import torch

    return torch


def robot(env):
    return env.scene["robot"]


def as_float(value):
    if hasattr(value, "dtype") and value.dtype == torch().bool:
        return value.float()
    return value


# name -> (accepted argument counts, implementation)
FUNCTIONS = {
    "abs": ((1,), lambda x: torch().abs(as_float(x))),
    "exp": ((1,), lambda x: torch().exp(as_float(x))),
    "log": ((1,), lambda x: torch().log(as_float(x))),
    "sqrt": ((1,), lambda x: torch().sqrt(as_float(x))),
    "square": ((1,), lambda x: torch().square(as_float(x))),
    "sin": ((1,), lambda x: torch().sin(as_float(x))),
    "cos": ((1,), lambda x: torch().cos(as_float(x))),
    "tanh": ((1,), lambda x: torch().tanh(as_float(x))),
    "sign": ((1,), lambda x: torch().sign(as_float(x))),
    "sum": ((1,), lambda x: as_float(x).sum(dim=-1)),
    "mean": ((1,), lambda x: as_float(x).mean(dim=-1)),
    "norm": ((1,), lambda x: torch().linalg.vector_norm(as_float(x), dim=-1)),
    "any": ((1,), lambda x: x.bool().any(dim=-1)),
    "all": ((1,), lambda x: x.bool().all(dim=-1)),
    "count": ((1,), lambda x: x.bool().sum(dim=-1).float()),
    "min": (
        (1, 2),
        lambda x, y=None: (
            as_float(x).amin(dim=-1) if y is None else torch().minimum(tensor(x, y), tensor(y, x))
        ),
    ),
    "max": (
        (1, 2),
        lambda x, y=None: (
            as_float(x).amax(dim=-1) if y is None else torch().maximum(tensor(x, y), tensor(y, x))
        ),
    ),
    "clamp": (
        (3,),
        lambda x, low, high: torch().maximum(
            torch().minimum(tensor(x, high), tensor(high, x)), tensor(low, x)
        ),
    ),
    "where": (
        (3,),
        lambda condition, a, b: torch().where(
            tensor(condition, a).bool(), tensor(a, condition), tensor(b, condition)
        ),
    ),
}
BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}
COMPARE = {
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}


def tensor(value, like):
    """A Python number as a tensor on the same device as `like`, when there is one."""
    if hasattr(value, "device"):
        return as_float(value) if value.dtype == torch().bool else value
    device = like.device if hasattr(like, "device") else None
    return torch().tensor(float(value), device=device)


class ExpressionError(ValueError):
    pass


def refuse(node, message):
    raise ExpressionError(f"{message} (at column {getattr(node, 'col_offset', 0) + 1})")


class Quantities:
    """Reads named quantities from an mjlab environment, each once per evaluation.
    `memo` keeps what stays fixed between steps: constants and part selections."""

    def __init__(self, env, memo, world=None):
        self.env = env
        self.memo = memo
        self.world = world or {}
        self.cache = {}

    def constant(self, value):
        key = ("constant", type(value), value)
        if key not in self.memo:
            dtype = torch().bool if isinstance(value, bool) else torch().float32
            self.memo[key] = torch().tensor(value, dtype=dtype, device=self.env.device)
        return self.memo[key]

    def base(self, field):
        return BASE[field](self.env)

    def part(self, kind, field, pattern):
        entity = robot(self.env)
        if field == "offset":
            values = entity.data.joint_pos - entity.data.default_joint_pos
        elif field == "height":
            values = self.part(kind, "pos", None)[..., 2]
        else:
            values = getattr(entity.data, PARTS[kind][field])
            if field == "pos" and kind != "joint":
                values = values - start(self.env).unsqueeze(1)
        if pattern is None:
            return values
        key = ("select", kind, pattern)
        if key not in self.memo:
            try:
                ids, _ = getattr(entity, FINDERS[kind])(pattern)
            except ValueError:
                names = list(getattr(entity, f"{kind}_names"))
                raise ExpressionError(
                    f"No {kind} matches {pattern!r}; the robot has {names}."
                ) from None
            # One part reads as a value per environment, several as a vector.
            self.memo[key] = ids[0] if len(ids) == 1 else torch().tensor(ids, device=values.device)
        return values[:, self.memo[key]]

    def contact(self, sensor, field):
        data = self.env.scene[sensor].data
        value = getattr(data, CONTACT[field])
        if value is None:
            raise ExpressionError(f"Sensor {sensor!r} does not record {field}.")
        return value

    def height(self, sensor):
        return self.env.scene[sensor].data.heights

    def distance(self, sensor):
        return self.env.scene[sensor].data.distances

    def sensor(self, name):
        return self.env.scene[f"robot/{name}"].data

    def item(self, name, field):
        data = self.env.scene[name].data
        if field in ("pos", "height"):
            position = data.root_link_pos_w - start(self.env)
            return position if field == "pos" else position[:, 2]
        return {
            "quat": data.root_link_quat_w,
            "lin_vel": data.root_link_lin_vel_w,
            "ang_vel": data.root_link_ang_vel_w,
        }[field]

    def ground(self, sensor):
        data = self.env.scene[sensor].data
        apart = (data.hit_pos_w[..., :2] - data.pos_w[:, None, :2]).square().sum(-1)
        nearest = apart.masked_fill(data.distances < 0, math.inf).argmin(-1)
        height = data.hit_pos_w[..., 2].gather(1, nearest[:, None]).squeeze(1)
        return height - self.env.scene.env_origins[:, 2]

    def place(self, field):
        """world.<field>, from the description compile.py gives of the training world."""
        if field == "inside":
            low, high = (self.constant(tuple(map(float, b))) for b in self.world["bounds"])
            xy = self.base("pos")[:, :2]
            return ((xy >= low) & (xy <= high)).all(dim=-1)
        value = self.world[field]
        return self.constant(tuple(value) if isinstance(value, list) else float(value))

    def command(self, name):
        manager = self.env.command_manager
        value = manager.get_command(name)
        term = manager.get_term(name) if hasattr(manager, "get_term") else None
        if type(term).__name__ == "LiftingCommand":
            # A place in the world, measured like every position from the robot's start.
            return value - start(self.env)
        return value

    def scalar(self, name):
        if name == "time":
            return self.env.episode_length_buf * self.env.step_dt
        manager = self.env.action_manager
        return manager.action if name == "action" else manager.prev_action

    def get(self, key, read):
        if key not in self.cache:
            self.cache[key] = read()
        return self.cache[key]


@dataclass(frozen=True)
class Program:
    evaluate: Callable
    # What the expression reads that a task must provide: ("contact", sensor, field),
    # ("height" or "distance", sensor) and ("command", name).
    uses: frozenset


def compile_expression(source):
    """Check `source` and compile it into a Program over Quantities."""
    try:
        tree = ast.parse(source.strip(), mode="eval")
    except SyntaxError as error:
        raise ExpressionError(
            f"Not a valid expression: {error.msg} (column {error.offset})"
        ) from None
    except (RecursionError, MemoryError, ValueError):
        raise ExpressionError("Not a valid expression: too deeply nested") from None
    stack = [(tree.body, 1)]
    while stack:
        node, depth = stack.pop()
        if depth > DEPTH:
            refuse(node, f"The expression nests deeper than {DEPTH} levels; split it up")
        stack.extend((child, depth + 1) for child in ast.iter_child_nodes(node))
    compiler = Compiler()
    evaluate = compiler.node(tree.body)
    return Program(evaluate, frozenset(compiler.uses))


class Compiler:
    def __init__(self):
        self.uses = set()

    def node(self, node):
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool | int | float):
                # Numbers compute as float tensors, like the quantities they combine with.
                value = node.value if isinstance(node.value, bool) else float(node.value)
                return lambda q: q.constant(value)
            refuse(node, "Only numbers are allowed here; quote names only inside [...]")
        if isinstance(node, ast.Name):
            if node.id in CONSTANTS:
                value = CONSTANTS[node.id]
                return lambda q: q.constant(value)
            if node.id in SCALARS:
                name = node.id
                return lambda q: q.get(name, lambda: q.scalar(name))
            if node.id in NAMESPACES:
                refuse(node, f"'{node.id}' needs a field, such as {self.example(node.id)}")
            refuse(node, f"Unknown name '{node.id}'; quantities start with " + self.known())
        if isinstance(node, ast.Attribute | ast.Subscript):
            return self.quantity(node)
        if isinstance(node, ast.BinOp):
            op = BINARY.get(type(node.op))
            if op is None:
                refuse(node, f"Operator {type(node.op).__name__} is not allowed")
            left, right = self.node(node.left), self.node(node.right)
            return lambda q: op(as_float(left(q)), as_float(right(q)))
        if isinstance(node, ast.UnaryOp):
            operand = self.node(node.operand)
            if isinstance(node.op, ast.USub):
                return lambda q: -as_float(operand(q))
            if isinstance(node.op, ast.UAdd):
                return operand
            if isinstance(node.op, ast.Not):
                return lambda q: logical_not(operand(q))
            refuse(node, "Unary operator not allowed")
        if isinstance(node, ast.BoolOp):
            parts = [self.node(value) for value in node.values]
            combine = logical_and if isinstance(node.op, ast.And) else logical_or

            def boolean(q):
                result = parts[0](q)
                for part in parts[1:]:
                    result = combine(result, part(q))
                return result

            return boolean
        if isinstance(node, ast.Compare):
            first = self.node(node.left)
            rest = []
            for op, comparator in zip(node.ops, node.comparators, strict=True):
                if type(op) not in COMPARE:
                    refuse(node, f"Comparison {type(op).__name__} is not allowed")
                rest.append((COMPARE[type(op)], self.node(comparator)))

            def compare(q):
                left, result = as_float(first(q)), None
                for op, read in rest:
                    right = as_float(read(q))
                    step = op(left, right)
                    result = step if result is None else logical_and(result, step)
                    left = right
                return result

            return compare
        if isinstance(node, ast.IfExp):
            test, body, orelse = self.node(node.test), self.node(node.body), self.node(node.orelse)
            where = FUNCTIONS["where"][1]
            return lambda q: where(test(q), body(q), orelse(q))
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in FUNCTIONS:
                name = ast.unparse(node.func)
                refuse(node, f"Unknown function {name}; allowed: {', '.join(FUNCTIONS)}")
            if node.keywords or any(isinstance(arg, ast.Starred) for arg in node.args):
                refuse(node, f"{node.func.id}() takes plain arguments only")
            counts, implementation = FUNCTIONS[node.func.id]
            if len(node.args) not in counts:
                refuse(node, f"{node.func.id}() takes {' or '.join(map(str, counts))} arguments")
            arguments = [self.node(arg) for arg in node.args]
            return lambda q: implementation(*(read(q) for read in arguments))
        refuse(node, f"{type(node).__name__} is not allowed in an expression")

    def quantity(self, node):
        """Attribute and subscript chains: named quantities, components and indexing."""
        if isinstance(node, ast.Attribute) and node.attr in COMPONENTS:
            # .x/.y/.z of any vector, unless the chain is a quantity name itself.
            inner = node.value
            if not (isinstance(inner, ast.Name) and inner.id in NAMESPACES):
                vector, index = self.node(inner), COMPONENTS[node.attr]
                return lambda q: vector(q)[..., index]
        if isinstance(node, ast.Subscript):
            index = node.slice
            if isinstance(index, ast.Constant) and isinstance(index.value, str):
                return self.selection(node.value, index.value, node)
            if isinstance(index, ast.Constant) and isinstance(index.value, int):
                vector, position = self.node(node.value), index.value
                return lambda q: vector(q)[..., position]
            if isinstance(index, ast.UnaryOp) and isinstance(index.op, ast.USub):
                if isinstance(index.operand, ast.Constant) and isinstance(index.operand.value, int):
                    vector, position = self.node(node.value), -index.operand.value
                    return lambda q: vector(q)[..., position]
            refuse(node, "Index with a number, or select parts with a quoted name pattern")
        chain = self.chain(node)
        if chain is None:
            refuse(node, "Attributes are only allowed on quantities")
        root, *fields = chain
        if root == "base" and len(fields) == 1 and fields[0] in BASE:
            field = fields[0]
            return lambda q: q.get(("base", field), lambda: q.base(field))
        if root in PARTS and len(fields) == 1 and fields[0] in PARTS[root]:
            field = fields[0]
            return lambda q: q.get((root, field), lambda: q.part(root, field, None))
        if root == "contact" and len(fields) == 2 and fields[1] in CONTACT:
            sensor, field = fields
            self.uses.add(("contact", sensor, field))
            return lambda q: q.get(("contact", sensor, field), lambda: q.contact(sensor, field))
        if root in ("height", "distance", "sensor", "ground", "command") and len(fields) == 1:
            name, read = fields[0], getattr(Quantities, root)
            self.uses.add((root, name))
            return lambda q: q.get((root, name), lambda: read(q, name))
        if root == "object" and len(fields) == 2 and fields[1] in OBJECT:
            name, field = fields
            self.uses.add(("object", name, field))
            return lambda q: q.get(("object", name, field), lambda: q.item(name, field))
        if root == "world" and len(fields) == 1 and fields[0] in WORLD:
            field = fields[0]
            self.uses.add(("world", field))
            return lambda q: q.get(("world", field), lambda: q.place(field))
        if root in NAMESPACES:
            refuse(node, f"Unknown quantity {'.'.join(chain)}; try {self.example(root)}")
        refuse(node, f"Unknown name '{root}'; quantities start with " + self.known())

    def selection(self, node, pattern, where):
        chain = self.chain(node)
        if not chain or chain[0] not in PARTS or len(chain) != 2 or chain[1] not in PARTS[chain[0]]:
            refuse(where, "Only joint, body and site quantities select parts by name")
        try:
            re.compile(pattern)
        except re.error as error:
            refuse(where, f"Bad name pattern {pattern!r}: {error}")
        kind, field = chain
        return lambda q: q.get((kind, field, pattern), lambda: q.part(kind, field, pattern))

    @staticmethod
    def chain(node):
        names = []
        while isinstance(node, ast.Attribute):
            names.append(node.attr)
            node = node.value
        if not isinstance(node, ast.Name):
            return None
        return [node.id, *reversed(names)]

    @staticmethod
    def known():
        return ", ".join((*NAMESPACES, *SCALARS))

    @staticmethod
    def example(root):
        return {
            "base": "base.height",
            "joint": 'joint.pos["FL_.*"]',
            "body": 'body.pos["base"]',
            "site": 'site.height["FL"]',
            "contact": "contact.<sensor>.found",
            "height": "height.<sensor>",
            "distance": "distance.<sensor>",
            "sensor": "sensor.<name>",
            "ground": "ground.<sensor>",
            "world": "world.goal",
            "object": "object.<name>.pos",
            "command": "command.<name>",
        }[root]


def logical_not(value):
    return torch().logical_not(value) if hasattr(value, "dtype") else not value


def logical_and(a, b):
    if hasattr(a, "dtype") or hasattr(b, "dtype"):
        return torch().logical_and(tensor(a, b), tensor(b, a))
    return a and b


def logical_or(a, b):
    if hasattr(a, "dtype") or hasattr(b, "dtype"):
        return torch().logical_or(tensor(a, b), tensor(b, a))
    return a or b


class ExpressionTerm:
    """A Workshop expression as an mjlab term: compiled once, evaluated every step."""

    def __init__(self, cfg, env):
        self.program = compile_expression(cfg.params["source"]).evaluate
        self.memo = {}

    def __call__(self, env, source, kind, world=None):
        value = self.program(Quantities(env, self.memo, world))
        if value.ndim == 0:
            value = value.expand(env.num_envs)
        if kind == "observation":
            return as_float(value).reshape(env.num_envs, -1)
        if value.shape != (env.num_envs,):
            raise ExpressionError(
                f"'{source}' gives {tuple(value.shape[1:])} values per environment; a "
                f"{kind} needs one. Reduce it with sum(), mean(), norm(), any() or all()."
            )
        return value.bool() if kind == "termination" else as_float(value)
