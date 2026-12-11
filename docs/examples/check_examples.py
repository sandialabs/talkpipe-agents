"""Run the examples on docs/examples.md against a live model and check them.

Not part of the test suite: it needs a model that can call tools, named by
talkpipe's configured default (``TALKPIPE_DEFAULT_MODEL_SOURCE`` /
``TALKPIPE_DEFAULT_MODEL_NAME``). Every example is taken from the page as
written. A ChatterLang or Python example is run, and its output checked. A
pane example is typed into a real, offscreen Composer, and the workflow the
agent builds must have no problems, build, and print what the page says when
it is run. ::

    python docs/examples/check_examples.py --repeat 20
    python docs/examples/check_examples.py --only pane --repeat 5

It prints a pass count per example and every failure in full, and exits
non-zero when an example passed less often than ``--target`` (0.95).
"""

from __future__ import annotations

import argparse
import contextlib
import faulthandler
import io
import os
import re
import sys
import tempfile
import time
import traceback
import unicodedata
from collections.abc import Callable
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
DOC = HERE.parent / "examples.md"
ROOT = HERE.parent.parent  # the examples read docs/examples/notes from here


def examples(kind: str) -> dict[str, tuple[str, str]]:
    """The fenced blocks of the page marked ``<!-- kind: name -->``, by name:
    (the fence's language, the block's text)."""
    pattern = re.compile(rf"<!-- {kind}: (\w+) -->\n```(\w*)\n(.*?)\n```", re.S)
    return {m[1]: (m[2], m[3]) for m in pattern.finditer(DOC.read_text())}


def plain(text: str) -> str:
    """``text`` lower-cased, without the typography models like (narrow
    spaces, non-breaking hyphens, bold, thousands separators)."""
    text = unicodedata.normalize("NFKC", text)
    for dash in map(chr, (0x2010, 0x2011, 0x2012, 0x2013, 0x2014)):
        text = text.replace(dash, "-")
    text = text.replace(chr(0x202F), " ").replace("*", "").replace("`", "")
    text = re.sub(r"(?<=\d)[, ](?=\d{3}\b)", "", text)
    return text.lower()


def has(text: str, *wanted: str) -> list[str]:
    """What ``text`` lacks of ``wanted`` (each may be "a|b": either)."""
    seen = plain(text)
    return [w for w in wanted if not any(alt in seen for alt in w.split("|"))]


# -- the scripts and the Python example ---------------------------------------

#: What each example's output must mention.
SCRIPT_CHECKS: dict[str, tuple[str, ...]] = {
    "arithmetic": ("105", "446.4", "24 week|24 whole week"),
    "notes": ("okafor", "2026-04-14|april 14", "health.md"),
    "side_by_side": ("2026-06-02|june 2", "lx-4471", "59"),
    "script_tool": ("1944",),
    "python_tool": ("27.00|$27 ", "118.80|118.8"),
}


def run_script(language: str, text: str) -> str:
    """Run one example, returning what it printed."""
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        if language == "python":
            exec(compile(text, "<example>", "exec"), {"__name__": "__example__"})
        else:
            from talkpipe.chatterlang import compiler

            for _ in compiler.compile(text)():
                pass
    return printed.getvalue()


def check_script(name: str, language: str, text: str) -> tuple[bool, str]:
    output = run_script(language, text)
    missing = has(output, *SCRIPT_CHECKS[name])
    if name == "arithmetic" and len([s for s in output.splitlines() if s.strip()]) < 3:
        missing.append("three answers")
    return not missing, f"missing {missing}\n--- output:\n{output}"


# -- the pane -----------------------------------------------------------------

#: The pane examples, each a conversation: (the example typed, what the
#: workflow it leaves must print when run). They run in this order, a
#: scenario starting from an empty canvas and a new chat.
SCENARIOS: dict[str, list[tuple[str, Callable[[str, str], list[str]]]]] = {
    "words": [
        (
            "words",
            lambda out, script: counted(out, health=27, house=28, travel=24),
        ),
        (
            "words_filter",
            lambda out, script: (
                counted(out, travel=24)
                + [n for n in ("health.md", "house.md") if n in plain(out)]
            ),
        ),
    ],
    "questions": [
        (
            "questions",
            lambda out, script: (
                has(out, "105", "446.4", "2026-06-02", "18%")
                + has(script, "llmagent", "calculator", "days_between")
            ),
        )
    ],
    "summaries": [
        (
            "summaries",
            lambda out, script: (
                has(script, "llmprompt")
                + about_own_note(
                    out,
                    health=("okafor|dent|flu", "lisbon"),
                    house=("registration|furnace|plumb", "lisbon"),
                    travel=("lisbon", "okafor"),
                )
            ),
        )
    ],
}


def counted(output: str, **counts: int) -> list[str]:
    """The ``name.md: count`` pairs that ``output`` does not show: each
    note's name followed closely by its word count, however the lines were
    wrapped or labelled."""
    flat = plain(output).replace("-\n", "-").replace("\n", " ")
    return [
        f"{name}.md: {count}"
        for name, count in counts.items()
        if not re.search(rf"\b{name}(\.md)?\W[^.]{{0,40}}?\b{count}\b", flat)
    ]


def _find_name(text: str, name: str) -> int:
    """Where the note ``name`` is named in ``text`` (with or without .md)."""
    found = re.search(rf"\b{name}(\.md)?\b", text)
    return found.start() if found else -1


def about_own_note(output: str, **notes: tuple[str, str]) -> list[str]:
    """What is wrong with the summaries in ``output``: each note's name must
    be followed by a summary that mentions what the note is about and not
    what another note is about (a model that saw the earlier notes)."""
    flat = plain(output).replace("-\n", "-").replace("\n", " ")
    places = sorted((_find_name(flat, n), n) for n in notes)
    wrong = [f"{n}.md" for at, n in places if at < 0]
    ends = [at for at, _ in places[1:]] + [len(flat)]
    for (at, name), end in zip(places, ends, strict=True):
        if at < 0:
            continue
        summary = flat[at:end]
        about, not_about = notes[name]
        if not any(word in summary for word in about.split("|")):
            wrong.append(f"{name}.md not summarized")
        if not_about in summary:
            wrong.append(f"{name}.md summary mentions {not_about}")
    return wrong


class Pane:
    """One offscreen Composer window with the Agent pane."""

    def __init__(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        os.environ["TALKPIPE_COMPOSER_NO_PLUGINS"] = "1"
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QApplication

        # the pane's own settings stay out of the user's
        QSettings.setPath(
            QSettings.Format.IniFormat,
            QSettings.Scope.UserScope,
            tempfile.mkdtemp(prefix="check-examples-"),
        )
        self.app = QApplication.instance() or QApplication([])
        from talkpipe.app.composer.ui.main_window import MainWindow

        from talkpipe_agents import composer

        self.window = MainWindow()
        self.window.confirm_discard = False
        self.pane = composer.plugin(self.window.composer)
        # as a user who answered "Always allow" when the agent asked to run
        settings = self.pane.agent_settings
        settings.test_runs.setCurrentIndex(settings.test_runs.findData("always"))
        self.build_report = composer.build_report
        # a run that asks the user something would wait for an answer no one
        # gives: refuse it, and fail the example (none of them asks anything)
        from talkpipe.app.composer.ui import interaction

        self.asked: list[str] = []

        def refuse(*args: Any, **kwargs: Any) -> tuple[bool, None]:
            self.asked.append(repr(args[1:])[:200])
            return False, None

        interaction.answer = refuse

    def start_over(self) -> None:
        self.pane.new_chat()
        self.window.composer.clear()

    def ask(self, message: str, timeout: float = 400) -> None:
        self.pane.send(message)
        deadline = time.monotonic() + timeout
        while self.pane.busy:
            if time.monotonic() > deadline:
                raise TimeoutError("the agent did not answer")
            self.app.processEvents()
            time.sleep(0.01)
        self.app.processEvents()

    def transcript(self, last: int = 12) -> str:
        return "\n".join(f"[{r}] {t[:300]}" for r, t in self.pane.transcript[-last:])


def check_scenario(pane: Pane, name: str, typed: dict[str, str]) -> tuple[bool, str]:
    pane.start_over()
    pane.asked.clear()
    composer = pane.window.composer
    for example, wanted in SCENARIOS[name]:
        pane.ask(typed[example])
        script = composer.script()
        failures = [f"problems: {p}" for p in composer.problems()]
        failures += [f"the workflow asked the user {a}" for a in pane.asked]
        built = pane.build_report(script)
        if not built.startswith("It builds"):
            failures.append(built)
        output = ""
        if not failures:
            try:
                output = run_script("chatterlang", script)
            except Exception as e:
                failures.append(f"run failed: {type(e).__name__}: {e}")
            else:
                failures += [f"missing {m}" for m in wanted(output, plain(script))]
        if failures:
            return False, (
                f"after {example!r}: {failures}\n--- script:\n{script}\n"
                f"--- output:\n{output}\n--- pane:\n{pane.transcript()}"
            )
    return True, ""


# -- running ------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--only", choices=["scripts", "pane"], default=None)
    parser.add_argument("--example", action="append", help="run only these")
    parser.add_argument("--target", type=float, default=0.95)
    args = parser.parse_args()
    os.chdir(ROOT)
    faulthandler.enable()  # a crash in Qt prints where, instead of nothing
    import warnings

    warnings.simplefilter("ignore")  # the type checker's notes are not answers

    jobs: list[tuple[str, Callable[[], tuple[bool, str]]]] = []
    if args.only != "pane":
        for name, (language, text) in examples("check").items():
            jobs.append(
                (name, lambda n=name, lang=language, t=text: check_script(n, lang, t))
            )
    if args.only != "scripts":
        typed = {name: text.strip() for name, (_, text) in examples("pane").items()}
        pane: Any = None
        for name in SCENARIOS:

            def scenario(n: str = name) -> tuple[bool, str]:
                nonlocal pane
                pane = pane or Pane()
                return check_scenario(pane, n, typed)

            jobs.append((f"pane:{name}", scenario))
    if args.example:
        jobs = [j for j in jobs if j[0].removeprefix("pane:") in args.example]

    passed: dict[str, int] = {name: 0 for name, _ in jobs}
    for run in range(1, args.repeat + 1):
        for name, job in jobs:
            started = time.monotonic()
            # a hang prints every thread's stack instead of nothing
            faulthandler.dump_traceback_later(900, exit=True)
            try:
                ok, detail = job()
            except Exception:
                ok, detail = False, traceback.format_exc()
            faulthandler.cancel_dump_traceback_later()
            passed[name] += ok
            took = time.monotonic() - started
            print(
                f"run {run} {name}: {'pass' if ok else 'FAIL'} ({took:.0f}s)",
                flush=True,
            )
            if not ok:
                print(detail, flush=True)
    print(f"\n{'example':<22} passed")
    short = False
    for name, count in passed.items():
        rate = count / args.repeat
        short |= rate < args.target
        print(f"{name:<22} {count}/{args.repeat} ({rate:.0%})")
    return 1 if short else 0


if __name__ == "__main__":
    sys.exit(main())
