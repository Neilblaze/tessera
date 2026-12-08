"""A shortened long option that named one option in 0.5 still names it."""

from __future__ import annotations

import argparse

import pytest

from tessera.cli import NEWER, build_parser


def _commands() -> dict[str, argparse.ArgumentParser]:
    parser = build_parser()
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            return dict(action.choices)
    raise AssertionError("no subcommands")


def _long(parser: argparse.ArgumentParser) -> set[str]:
    return {o for a in parser._actions for o in a.option_strings if o.startswith("--")}


@pytest.mark.parametrize("command", sorted(NEWER))
def test_every_start_of_an_older_option_names_what_it_named(command):
    parser = _commands()[command]
    every = _long(parser)
    assert NEWER[command] <= every
    older = every - NEWER[command]
    for option in sorted(older):
        for end in range(3, len(option)):
            start = option[:end]
            if start in every:
                continue
            among = [o for o in older if o.startswith(start)]
            found = [match[1] for match in parser._get_option_tuples(start)]
            if among == [option]:
                assert found == [option], start
            else:
                # what was ambiguous among the older options still is
                assert len(found) > 1, start


def test_the_starts_people_use():
    parser = build_parser()
    graded = ["grade", "r.yaml", "-i", "in.jsonl", "-j", "x"]
    assert parser.parse_args([*graded, "--s"]).stream is True
    assert parser.parse_args([*graded, "--e"]).early_exit is True
    assert parser.parse_args([*graded, "--tu"]).tune is True
    assert str(parser.parse_args([*graded, "--ca", "c.db"]).cache) == "c.db"
    assert parser.parse_args(["report", "a.jsonl", "--c", "group"]).cluster == "group"
    assert parser.parse_args(["lint", "r.yaml", "--t"]).traceback is True


def test_new_options_take_starts_of_their_own():
    parser = build_parser()
    graded = ["grade", "r.yaml", "-i", "in.jsonl", "-j", "x"]
    assert parser.parse_args([*graded, "--sh", "1/2"]).shard == "1/2"
    assert parser.parse_args([*graded, "--sp"]).spread is True
    assert parser.parse_args(["lint", "r.yaml", "--pro"]).probe is True


def test_a_start_shared_only_by_new_options_is_still_ambiguous(capsys):
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["grade", "r.yaml", "-i", "in.jsonl", "--exp", "otel"])
    assert "ambiguous option" in capsys.readouterr().err
