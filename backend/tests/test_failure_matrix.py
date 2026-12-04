"""Every fixed Failure Matrix row keeps a regression test, and every marked test names a row.

A row is fixed when its status says **Fixed**; its test is marked
`@pytest.mark.failure("F<n>")`. `pytest -m failure` runs them all.
"""

import re
from pathlib import Path

MATRIX = Path(__file__).parents[2] / "docs" / "failure-matrix.md"
TESTS = Path(__file__).parent
MARK = re.compile(r"^@pytest\.mark\.failure\(([^)]*)\)", re.M)


def rows() -> dict[str, str]:
    """Each summary row's ID and its status cell."""
    found = {}
    for line in MATRIX.read_text(encoding="utf-8").splitlines():
        if match := re.match(r"\| (F\d+) \|", line):
            found[match.group(1)] = line.rstrip().removesuffix("|").rsplit("|", 1)[-1]
    return found


def marked() -> dict[str, list[str]]:
    """Each row ID a test is marked with, and the files that mark it."""
    found: dict[str, list[str]] = {}
    for path in sorted(TESTS.glob("test_*.py")):
        for match in MARK.finditer(path.read_text(encoding="utf-8")):
            for row in re.findall(r'"(F\d+)"', match.group(1)):
                found.setdefault(row, []).append(path.name)
    return found


def test_every_fixed_failure_has_a_regression_test():
    fixed = {row for row, status in rows().items() if "**Fixed" in status}
    assert len(fixed) >= 10
    missing = sorted(fixed - marked().keys(), key=lambda row: int(row[1:]))
    assert not missing, f"Fixed rows without a @pytest.mark.failure test: {missing}"


def test_every_marked_test_names_a_row_of_the_matrix():
    assert not marked().keys() - rows().keys()
