"""Rubrics for the things people grade most often.

They are starting points. Copy one with ``tessera presets show NAME > mine.yaml`` and
change it to fit, a rubric written for your own task will beat any of these.
"""

from __future__ import annotations

import sys
from importlib import resources

from tessera import loading
from tessera.rubric import Rubric

if sys.version_info >= (3, 11):
    from importlib.resources.abc import Traversable
else:
    from importlib.abc import Traversable

PREFIX = "preset:"


def _folder() -> Traversable:
    return resources.files("tessera").joinpath("data/presets")


def names() -> list[str]:
    return sorted(
        item.name.removesuffix(".yaml")
        for item in _folder().iterdir()
        if item.name.endswith(".yaml")
    )


def text(name: str) -> str:
    """The preset as YAML, for copying and editing."""
    name = name.removeprefix(PREFIX)
    known = names()
    # only names from the folder listing, so a name can't walk out of the folder
    if name not in known:
        raise KeyError(f"no preset called {name!r}, there is {', '.join(known)}")
    return str(_folder().joinpath(f"{name}.yaml").read_text("utf-8"))


def load(name: str) -> Rubric:
    """A preset rubric by name, like ``rag-answer``."""
    return Rubric.from_yaml(text(name))


def describe() -> dict[str, str]:
    """Each preset's one line description."""
    out = {}
    for name in names():
        data = loading.parse_text(text(name), "yaml")
        out[name] = str(data.get("description", "")) if isinstance(data, dict) else ""
    return out
