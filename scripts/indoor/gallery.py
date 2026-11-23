"""Build an offline gallery from verified, portable Workshop projects."""

import html
import json
import statistics
from collections import defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote


def publish(root):
    groups = defaultdict(list)
    elapsed = []
    durations = defaultdict(list)
    entities = []
    movable = []
    paths = sorted(Path(root).glob("*/report.json"))
    for path in paths:
        row = json.loads(path.read_text())
        if not row["physics"]["ok"]:
            continue
        folder = path.parent
        if not all((folder / f).is_file() for f in ("project.workshop", "Room.jpg", "Work.jpg")):
            raise ValueError(f"Incomplete project: {folder.name}")
        data = row["physics"]["budgets"]
        entities.append(data["entities"])
        movable.append(len(row["pick_ids"]))
        elapsed.append(row["seconds"]["total"])
        for key, val in row["seconds"].items():
            durations[key].append(val)
        url = quote(folder.name)
        groups[row["room"]].append(
            (
                row["plan"],
                f"""<article>
<a href="{url}/Room.jpg"><img loading="lazy"
 src="{url}/Room.jpg" alt="{html.escape(folder.name)}"></a>
<h3>{html.escape(row["plan"])}</h3>
<p>{data["entities"]} entities · {len(row["pick_ids"])} movable</p>
<nav><a href="{url}/project.workshop">Project</a> · <a href="{url}/Work.jpg">Working view</a> ·
<a href="{url}/report.json">Checks</a></nav></article>""",
                row["task"],
            )
        )
    if not groups:
        return
    summary = dict(
        projects=len(entities),
        briefs=len(groups),
        entities=sum(entities),
        movable=sum(movable),
        entities_range=[min(entities), max(entities)],
        median_seconds={k: round(statistics.median(v), 2) for k, v in durations.items()},
        total_seconds_range=[round(min(elapsed), 2), round(max(elapsed), 2)],
    )
    sections = []
    for room, rooms in sorted(groups.items()):
        sections.append(
            f"<section><h2>{html.escape(room)}</h2><p>{html.escape(rooms[0][2])}</p>"
            + "<div>"
            + "".join(row[1] for row in sorted(rooms))
            + "</div></section>"
        )
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Workshop indoor collection</title>
<style>
*{{box-sizing:border-box}}
body{{background:#faf9f6;color:#252924;font:16px/1.45 system-ui;margin:3% 5%}}
h1,h2,h3,p{{margin:0 0 .4em}}section{{margin:2.2em 0}}section>div{{display:grid;gap:1em;
grid-template-columns:repeat(auto-fill,minmax(min(240px,100%),1fr))}}img{{width:100%;display:block;
border-radius:4px;margin-bottom:.5em}}a{{color:#285b52}}nav,p{{font-size:.9rem}}</style>
<h1>Workshop indoor collection</h1><p>{len(entities)} verified projects across {len(groups)} briefs.
Each project opens in Workshop with its own assets.</p>{"".join(sections)}</html>"""
    for name, contents in [
        ("index.html", page),
        ("summary.json", json.dumps(summary, indent=2) + "\n"),
    ]:
        with NamedTemporaryFile("w", dir=root, delete=False) as temp:
            temp.write(contents)
        Path(temp.name).replace(Path(root) / name)
    return summary
