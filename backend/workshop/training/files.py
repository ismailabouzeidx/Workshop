"""Atomic publication of local job records and latest viewing samples."""

import json


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)
