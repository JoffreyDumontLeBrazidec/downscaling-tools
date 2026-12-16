"""Unified command line of the evaluation framework: ``python -m eval.cli <command>``.

Each command lives in its own module of this package and publishes a ``Command``
record in its ``COMMANDS`` tuple; ``build_parser`` collects them, and ``main``
dispatches. Commands that need a lane and a host go through ``_session`` first.

Groups (see ``python -m eval.cli --help``):

    discovery    list, describe
    pipeline     run, predict, prepare, evaluate, judge, scoreboard
    comparison   evolution, contrast
    tc_tracks    tctracker, tccompare
    observations obs (fetch, compare, ...)
    figures      zoom_maps, map_video, spectra, suite
    final        final_battery (completely trained models only; refuses without --final-model), verdict
    maintenance  prepml-cleanup, config
    retired      membermaps (renamed zoom_maps), report, videogen: tombstones
                 that print where the tool went and exit with status 1

The shared argument groups are in ``_common``; evaluator selection (``--only``)
is in ``_selection``.
"""
from __future__ import annotations

import argparse
import importlib
import logging

from eval.cli._common import ALL_EVALUATORS, DEFAULT_HOST, GROUP_TITLES, Command

# Modules that publish commands, in the order they appear in the help.
_COMMAND_MODULES = (
    "discover", "run", "predict", "prepare", "evaluate", "judge", "scoreboard",
    "evolution", "contrast", "tctracker", "tccompare", "obs", "zoom_maps", "map_video", "spectra", "suite",
    "final_battery", "verdict", "prepml_cleanup", "lane_config", "retired",
)

__all__ = ["ALL_EVALUATORS", "DEFAULT_HOST", "build_parser", "commands", "main"]


def commands() -> dict[str, Command]:
    """Every command by name (imports each command module)."""
    found: dict[str, Command] = {}
    for module_name in _COMMAND_MODULES:
        module = importlib.import_module(f"eval.cli.{module_name}")
        for command in module.COMMANDS:
            found[command.name] = command
    return found


def _grouped_help(found: dict[str, Command]) -> str:
    lines = ["commands:"]
    for group, title in GROUP_TITLES.items():
        members = [c for c in found.values() if c.group == group]
        if not members:
            continue
        lines.append(f"\n  {title}")
        for c in members:
            lines.append(f"    {c.name:<15} {c.summary}")
    lines.append("\nRun `python -m eval.cli <command> --help` for the flags of one command.")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argument parser with one subparser per command."""
    found = commands()
    parser = argparse.ArgumentParser(
        prog="python -m eval.cli",
        description="Unified command line of the evaluation framework.",
        epilog=_grouped_help(found),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    # help=SUPPRESS keeps argparse from listing the commands a second time,
    # ungrouped, above the grouped list in the epilog.
    subparsers = parser.add_subparsers(
        dest="subcommand", required=True, metavar="<command>", help=argparse.SUPPRESS,
    )
    # Set after add_subparsers: argparse builds each subcommand's prog from the
    # parent's usage at that moment, and it must stay "python -m eval.cli <name>".
    parser.usage = "python -m eval.cli <command> [options]"
    for command in found.values():
        parser_for_command = command.register(subparsers)
        parser_for_command.set_defaults(_command=command)
    return parser


def join_negative_box(words: list[str]) -> list[str]:
    """``--box -90,90,-180,180`` -> ``--box=-90,90,-180,180``: argparse takes a value that starts with '-' and
    is not a plain number for an option and stops with "expected one argument" (global station fetch jobs
    38692873/38692874, 11 Nov 2026)."""
    out = []
    for w in words:
        if out and out[-1] == "--box" and w[:1] == "-" and w[1:2].isdigit():
            out[-1] = f"--box={w}"
        else:
            out.append(w)
    return out


def main(argv: list[str] | None = None) -> None:
    """Parse args, resolve config when the command needs a lane, and dispatch."""
    import sys

    from eval.cli.retired import TOMBSTONES, exit_with_tombstone

    # A retired command exits before parsing, so that its old flags cannot turn
    # the tombstone message into an argparse usage error.
    words = list(sys.argv[1:] if argv is None else argv)
    if words and words[0] in TOMBSTONES and not {"-h", "--help"} & set(words[1:]):
        exit_with_tombstone(words[0])
    parser = build_parser()
    args = parser.parse_args(join_negative_box(words))

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
    )

    command: Command = args._command
    from eval.shared import timing

    timing.reset()   # a second main() in one interpreter reports its own stages only
    try:
        with timing.stage(f"total: {words[0] if words else ''}"):
            if command.needs_lane:
                from eval.cli._session import run_lane_command
                run_lane_command(args, command)
            else:
                command.run(args)
    finally:
        timing.finish(words[0] if words else "", words)
