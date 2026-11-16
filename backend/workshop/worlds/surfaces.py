"""What things are made of: surface physics and PBR surfaces from catalog textures.

A matter gives every shape of a thing its friction and a movable thing its density; the
world tools read it from a model's or texture's name and section, and the agent may name
one. Densities are of a thing's convex outline, so hollow things (a metal bin, a sofa) are
far lighter than their solid material.
"""

import io
import json
import re
from dataclasses import dataclass

import numpy as np

from ..external import polyhaven


@dataclass(frozen=True)
class Matter:
    name: str
    # MuJoCo's sliding, torsional and rolling friction.
    friction: tuple[float, float, float]
    # Kilograms per cubic meter of convex outline.
    density: float
    # Words saying a thing is made of it ("leather"), checked first, then words naming
    # things usually made of it ("sofa").
    materials: tuple[str, ...]
    things: tuple[str, ...]


def _words(text):
    return tuple(text.split())


MATTERS = (
    Matter(
        "fabric",
        (1.0, 0.01, 0.0005),
        120,
        _words("fabric leather velvet linen wool woolen cotton upholstered textile felt boucle"),
        _words(
            "sofa couch loveseat sectional cushion pillow bed mattress rug carpet curtain towel "
            "blanket armchair ottoman pouf beanbag cloth bag teddy throw"
        ),
    ),
    Matter(
        "rubber",
        (1.2, 0.01, 0.001),
        600,
        _words("rubber silicone foam"),
        _words("tire tyre ball shoe sneaker boot slipper mat"),
    ),
    Matter(
        "wood",
        (0.7, 0.005, 0.0001),
        350,
        _words("wood wooden oak pine walnut birch maple teak bamboo plywood wicker rattan"),
        _words(
            "table chair desk shelf shelves cabinet drawer crate pallet bench stool log plank "
            "dresser nightstand bookcase bookshelf door frame parquet console sideboard"
        ),
    ),
    Matter(
        "metal",
        (0.5, 0.005, 0.0001),
        700,
        _words("metal metallic steel iron brass copper aluminum aluminium chrome rusty corrugated"),
        _words(
            "barrel can tool wrench hammer pipe rack fridge refrigerator radiator jerrycan "
            "propane tank lamp"
        ),
    ),
    Matter(
        "plastic",
        (0.6, 0.005, 0.0001),
        200,
        _words("plastic acrylic vinyl"),
        _words("bucket toy bin container cone keyboard monitor television tv"),
    ),
    Matter(
        "ceramic",
        (0.6, 0.005, 0.0001),
        800,
        _words("ceramic porcelain stoneware earthenware terracotta"),
        _words("mug cup plate bowl vase pot teapot jar tile tiles sink toilet"),
    ),
    Matter(
        "glass",
        (0.4, 0.005, 0.0001),
        500,
        _words("glass crystal"),
        _words("window lens mirror bottle"),
    ),
    Matter(
        "stone",
        (0.9, 0.005, 0.0001),
        2200,
        _words("stone marble granite concrete brick slate cobblestone gravel plaster"),
        _words("rock boulder statue asphalt"),
    ),
    Matter(
        "produce",
        (0.9, 0.01, 0.002),
        850,
        (),
        _words(
            "apple banana orange lemon lime pear peach fruit fruits tomato potato carrot onion "
            "vegetable bread croissant food melon grape grapes strawberry avocado mango kiwi "
            "plum cherry pepper cucumber egg"
        ),
    ),
    Matter(
        "plant",
        (0.9, 0.01, 0.001),
        250,
        (),
        _words("plant tree shrub bush flower fern grass leaf leaves moss succulent cactus"),
    ),
    Matter(
        "paper",
        (0.6, 0.005, 0.0001),
        250,
        _words("paper cardboard"),
        _words("book books magazine binder newspaper notebook carton"),
    ),
    Matter(
        "ground",
        (1.0, 0.005, 0.0001),
        1600,
        (),
        _words("ground dirt soil mud sand forest field terrain lawn earth"),
    ),
)
BY_NAME = {matter.name: matter for matter in MATTERS}
DEFAULT = Matter("solid", (0.8, 0.005, 0.0001), 400, (), ())
# Colours named after a thing ("bottle green", "olive green") are no clue to what it is made of.
COLOURS = {("bottle", "green"), ("emerald", "green"), ("stone", "grey"), ("stone", "gray")}


def matter_of(*texts: str, name: str | None = None) -> Matter:
    """The matter `name` names, else the one a word of `texts` (a name, a section, tags)
    says: a material ("leather sofa" is fabric) before a thing ("sofa"), the more specific
    word first, with brands and colours ("Stone & Beam", "bottle green") left out."""
    from ..external.sections import NOT_THINGS

    if name is not None:
        if name not in BY_NAME:
            raise ValueError(f"Unknown matter {name!r}; choose one of {', '.join(BY_NAME)}.")
        return BY_NAME[name]
    words = re.findall(r"[a-z]+", " ".join(t for t in texts if t).lower())
    for start in range(len(words) - 1):
        if (words[start], words[start + 1]) in NOT_THINGS | COLOURS:
            words[start] = words[start + 1] = ""
    present = set(words)
    for tier in ("materials", "things"):
        best, length = None, 0
        for matter in MATTERS:
            for word in getattr(matter, tier):
                if word in present and len(word) > length:
                    best, length = matter, len(word)
        if best is not None:
            return best
    return DEFAULT


@dataclass(frozen=True)
class Surface:
    """A tiling catalog texture as Filament draws it: base color (sRGB) and an
    occlusion-roughness-metal image built from its roughness map, both JPEG bytes."""

    id: str
    name: str
    color: bytes
    orm: bytes | None
    size: tuple[int, int]
    # Meters one repeat of the image covers.
    tile: float
    matter: Matter
    credit: str
    license: str
    source: str


SURFACE_SIDE = 1024


def texture_folder(texture_id):
    return polyhaven.cache_root() / "textures" / texture_id


def surface(texture_id: str, tile: float | None = None, matter: str | None = None) -> Surface:
    """A fetched catalog texture (Poly Haven or ambientCG) as a surface."""
    from PIL import Image

    folder = texture_folder(texture_id)
    path = folder / "manifest.json"
    if not path.is_file():
        raise ValueError(
            f"Texture {texture_id!r} is not downloaded: search_assets for textures, then "
            "fetch_asset it."
        )
    manifest = json.loads(path.read_text())
    if manifest.get("kind") != "textures":
        raise ValueError(f"{texture_id!r} is not a texture.")

    def best(kind):
        for size in ("2k", "1k"):
            candidate = folder / f"{texture_id}_{kind}_{size}.jpg"
            if candidate.is_file():
                return candidate
        return None

    diffuse, rough = best("diff"), best("rough")
    if diffuse is None:
        raise ValueError(f"Texture {texture_id!r} has no color map.")
    with Image.open(diffuse) as image:
        color = fit(image.convert("RGB"), SURFACE_SIDE)
    orm = None
    if rough is not None:
        with Image.open(rough) as image:
            r = np.asarray(fit(image.convert("L"), SURFACE_SIDE).resize(color.size))
        orm = Image.fromarray(np.dstack([np.full_like(r, 255), r, np.zeros_like(r)]))
    listed = manifest.get("dimensions_m") or []
    size = float(tile or (max(listed) if listed else 2.0))
    if not 0.05 <= size <= 50:
        raise ValueError("A texture repeats every 0.05 to 50 meters.")
    name = manifest.get("name", texture_id)
    return Surface(
        id=texture_id,
        name=name,
        color=jpeg(color),
        orm=jpeg(orm) if orm is not None else None,
        size=color.size,
        tile=size,
        matter=matter_of(name, texture_id, name=matter),
        credit=manifest.get("credit") or f"{name} (Poly Haven, {manifest.get('license')})",
        license=manifest.get("license", "CC0-1.0"),
        source=manifest.get("source", texture_id),
    )


def fit(image, side):
    """`image` no larger than `side` on either side, each side a power of two."""
    from PIL import Image

    width, height = (min(side, 1 << max(0, (v - 1).bit_length())) for v in image.size)
    # Round down to a power of two when the image is not one already.
    width = width if width <= image.size[0] else width // 2
    height = height if height <= image.size[1] else height // 2
    width, height = max(1, width), max(1, height)
    if (width, height) == image.size:
        return image
    return image.resize((width, height), Image.LANCZOS)


def jpeg(image, quality=90) -> bytes:
    out = io.BytesIO()
    image.convert("RGB").save(out, "JPEG", quality=quality)
    return out.getvalue()


def png(image) -> bytes:
    out = io.BytesIO()
    image.save(out, "PNG", optimize=False, compress_level=6)
    return out.getvalue()
