"""Run the examples on docs/examples.md against a live model and check them.

Not part of the test suite: it needs a model that can call tools, named by
talkpipe's configured default (``TALKPIPE_DEFAULT_MODEL_SOURCE`` /
``TALKPIPE_DEFAULT_MODEL_NAME``). Every example is taken from the page as
written. A ChatterLang or Python example is run, and its output checked. A
pane example is typed into a real, offscreen Composer. The workflow the
agent builds is run as the user would run it, a run that fails is sent to
the agent with the pane's Send run to agent button (twice at most), and the
workflow must then have no problems, build, and print what the page says
when it is run. ::

    python docs/examples/check_examples.py --repeat 20
    python docs/examples/check_examples.py --only pane --repeat 5
    python docs/examples/check_examples.py --only pane --no-defaults

Every workflow the pane builds must also choose its models the right way: a
step leaves model and source out where a default is configured, and names
a model that the source lists where none is. ``--no-defaults`` runs the pane
examples as a user with no default models: the agent keeps the configured
chat model, and the defaults are taken away before it starts.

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
import shutil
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
    # a printed dictionary shows a narrow space as its escape
    text = unicodedata.normalize("NFKC", text.replace("\\u202f", " "))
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
    "rag": [
        (
            "rag_index",
            lambda out, script: (
                has(script, "llmembed|makevectordatabase")
                + ([] if Path(RAG_INDEX).is_dir() else [f"no index at {RAG_INDEX}"])
            ),
        ),
        (
            "rag_ask",
            lambda out, script: (
                has(out, "okafor", "2026-04-14|april 14|14 april|14th")
                + has(script, "ragtotext|searchvectordatabase|searchlancedb")
            ),
        ),
    ],
}

#: Where the rag examples keep their index; removed before each run of them.
RAG_INDEX = "/tmp/notes_index"

#: The settings that name a default model: (kind, what the setting names).
MODEL_SETTINGS = {
    "default_model_name": ("completion", "model"),
    "default_model_source": ("completion", "source"),
    "default_embedding_model_name": ("embedding", "model"),
    "default_embedding_model_source": ("embedding", "source"),
}
#: Model parameters that do not say which setting they fall back to.
UNMARKED = {
    ("makeVectorDatabase", "embedding_model"): "default_embedding_model_name",
    ("makeVectorDatabase", "embedding_source"): "default_embedding_model_source",
}
_LISTED: dict[str, set[tuple[str, str]]] = {}


def listed(kind: str) -> set[tuple[str, str]]:
    """The (source, model) pairs talkpipe lists for ``kind``."""
    if kind not in _LISTED:
        from talkpipe.llm.model_listing import list_models

        found = {(m["source"], m["model"]) for m in list_models(kind=kind)}
        # Ollama serves name:latest under the bare name too
        found |= {(s, m.removesuffix(":latest")) for s, m in found}
        _LISTED[kind] = found
    return _LISTED[kind]


def model_choices(composer: Any) -> tuple[list[str], set[tuple[str, str]]]:
    """What is wrong with how the workflow's steps choose their models, and
    the embedding (source, model) pairs they use. A step leaves model and
    source out where a default is configured (a parameter it must give may
    repeat the default) and names a model its source lists where none is."""
    from talkpipe.util.config import get_config

    config = get_config()
    wrong: list[str] = []
    embedders: set[tuple[str, str]] = set()
    for step in composer.steps():
        component = composer.component(step["name"], step["kind"])
        if component is None:
            continue
        chosen: dict[str, dict[str, str]] = {}
        for param in component.params:
            setting = param.configured_by or UNMARKED.get((step["name"], param.name))
            if setting not in MODEL_SETTINGS:
                continue
            kind, what = MODEL_SETTINGS[setting]
            default = str(config.get(setting) or "")
            value = str(step["params"].get(param.name) or "")
            where = f"{step['name']} {param.name}"
            same = value.removesuffix(":latest") == default.removesuffix(":latest")
            if default and value and not (same and param.required):
                wrong.append(f"{where}={value!r} set though the default is {default}")
            if not default and not value:
                wrong.append(f"{where} left out though no default is set")
            chosen.setdefault(kind, {})[what] = value or default
        for kind, pair in chosen.items():
            found = (pair.get("source", ""), pair.get("model", ""))
            if all(found) and found not in listed(kind):
                wrong.append(f"{step['name']}: {found} is not a listed {kind} model")
            if kind == "embedding":
                embedders.add(found)
    return wrong, embedders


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
        self.build_report = composer.build_report
        # a run that asks the user something would wait for an answer no one
        # gives: refuse it, and fail the example (none of them asks anything)
        from talkpipe.app.composer.ui import interaction

        self.asked: list[str] = []

        def refuse(*args: Any, **kwargs: Any) -> tuple[bool, None]:
            self.asked.append(repr(args[1:])[:200])
            return False, None

        interaction.answer = refuse

    def without_defaults(self) -> None:
        """Become a user with no default models: the agent keeps the
        configured chat model as its own, chosen in Agent settings."""
        from talkpipe.util.config import get_config, reset_config

        config = get_config()
        settings = self.pane.agent_settings
        settings.source.setCurrentText(str(config.get("default_model_source") or ""))
        settings.model.setText(str(config.get("default_model_name") or ""))
        for setting in MODEL_SETTINGS:
            for key in list(os.environ):
                if key.lower() == f"talkpipe_{setting}":
                    del os.environ[key]
        reset_config()
        left = [s for s in MODEL_SETTINGS if get_config().get(s)]
        if left:
            raise SystemExit(f"--no-defaults: still set in ~/.talkpipe.toml: {left}")

    def start_over(self) -> None:
        self.pane.new_chat()
        self.window.composer.clear()

    def ask(self, message: str, timeout: float = 400) -> None:
        self.pane.send(message)
        self.wait(lambda: self.pane.busy, "the agent did not answer", timeout)

    def wait(self, going: Callable[[], bool], what: str, timeout: float) -> None:
        deadline = time.monotonic() + timeout
        while going():
            if time.monotonic() > deadline:
                raise TimeoutError(what)
            self.app.processEvents()
            time.sleep(0.01)
        self.app.processEvents()

    def run_and_send_failures(self, rounds: int = 2, timeout: float = 400) -> None:
        """Press Run, as the user does once the agent has answered; while the
        run fails, send it to the agent with the pane's button and run what
        it makes of it."""
        composer = self.window.composer
        for _ in range(rounds + 1):
            if composer.problems() or not composer.steps():
                return
            composer.run()
            try:
                self.wait(composer.is_running, "the run did not end", timeout)
            except TimeoutError:
                # a workflow that waits for typed input never ends: stop it,
                # or every example after this one waits on the same run
                composer.stop()
                self.wait(composer.is_running, "the run could not be stopped", 30)
                raise TimeoutError(
                    f"the run did not end\n--- script:\n{composer.script()}"
                ) from None
            if self.pane.run_button.isHidden():
                return
            self.pane.send_run()
            self.wait(lambda: self.pane.busy, "the agent did not answer", timeout)

    def transcript(self, last: int = 30) -> str:
        return "\n".join(f"[{r}] {t[:300]}" for r, t in self.pane.transcript[-last:])


def check_scenario(pane: Pane, name: str, typed: dict[str, str]) -> tuple[bool, str]:
    pane.start_over()
    pane.asked.clear()
    composer = pane.window.composer
    shutil.rmtree(RAG_INDEX, ignore_errors=True)
    embedders: set[tuple[str, str]] = set()
    scripts = []
    for example, wanted in SCENARIOS[name]:
        pane.ask(typed[example])
        pane.run_and_send_failures()
        script = composer.script()
        scripts.append(script)
        failures = [f"problems: {p}" for p in composer.problems()]
        failures += [f"the workflow asked the user {a}" for a in pane.asked]
        wrong, used = model_choices(composer)
        failures += wrong
        embedders |= used
        if len(embedders) > 1:
            failures.append(f"more than one embedding model: {sorted(embedders)}")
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
            earlier = "".join(f"--- built before it:\n{s}\n" for s in scripts[:-1])
            return False, (
                f"after {example!r}: {failures}\n{earlier}--- script:\n{script}\n"
                f"--- output:\n{output}\n--- pane:\n{pane.transcript()}"
            )
    return True, "\n--- then:\n".join(scripts)


# -- running ------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--only", choices=["scripts", "pane"], default=None)
    parser.add_argument("--example", action="append", help="run only these")
    parser.add_argument("--target", type=float, default=0.95)
    parser.add_argument(
        "--no-defaults",
        action="store_true",
        help="run the pane examples with no default models configured",
    )
    parser.add_argument(
        "--show", action="store_true", help="print what a passing example gave"
    )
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
                if pane is None:
                    pane = Pane()
                    if args.no_defaults:
                        pane.without_defaults()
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
            if not ok or (args.show and detail):
                print(detail, flush=True)
    if args.only != "scripts" and pane is not None:
        # a window left open is torn down as the interpreter exits, and Qt
        # then prints a traceback from a scene that is already gone
        pane.window.close()
        pane.app.processEvents()
    print(f"\n{'example':<22} passed")
    short = False
    for name, count in passed.items():
        rate = count / args.repeat
        short |= rate < args.target
        print(f"{name:<22} {count}/{args.repeat} ({rate:.0%})")
    return 1 if short else 0


if __name__ == "__main__":
    sys.exit(main())
