"""The Agent pane: a chat in talkpipe's ChatterLang Composer that builds
and changes the workflow on the canvas.

talkpipe's Composer (``chatterlang_composer``, talkpipe 1.5 and later)
loads this module through the ``talkpipe.composer.plugins`` entry point;
install ``talkpipe-agents[composer]`` and it appears as a tab
beside the Selected step panel, with the Composer's own Recipes and
Export tabs. Each message goes to an
:class:`~talkpipe_agents.AgentChat` whose tools read the workflow, look
up components and edit the canvas through the Composer's plugin API
(:class:`talkpipe.app.composer.api.Composer`), so every change is
checked, drawn and undoable like one made by hand. With the user's
permission (Agent settings, Test runs) the agent also runs the workflow,
as the Run button does, to check what it prints.

The model is chosen in the pane (empty fields mean talkpipe's configured
``default_model_source`` / ``default_model_name``) and remembered.

Nothing here runs outside the Composer: the module imports Qt.
"""

from __future__ import annotations

import contextlib
import json
import re
import threading
import warnings
from collections.abc import Callable
from importlib import resources
from typing import Any, TypeVar, cast

from PySide6.QtCore import QObject, QSettings, Qt, QThread, Signal
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTextBrowser,
    QToolButton,
    QVBoxLayout,
    QWidget,
)
from strands import tool
from talkpipe.app.composer.api import Composer, WorkflowError
from talkpipe.llm.model_listing import KINDS
from talkpipe.llm.model_listing import list_models as listing
from talkpipe.util.config import get_config
from talkpipe.util.constants import (
    TALKPIPE_EMBEDDING_MODEL_NAME,
    TALKPIPE_EMBEDDING_MODEL_SOURCE,
    TALKPIPE_MODEL_NAME,
    TALKPIPE_SOURCE,
)

from .chat import AgentChat
from .models import agent_model_sources
from .models import model_params as parse_model_params

_T = TypeVar("_T")

#: The pane's title, also its entry in the View and Plugins menus.
TITLE = "Agent"
#: Model calls per message: building a workflow takes many tool calls.
MAX_TURNS = 30
#: The most components ``find_components`` lists at once.
MAX_LISTED = 60
#: How much of the Output tab ``get_output`` returns, from the end.
MAX_OUTPUT = 4000

#: What ``build_report`` says of a workflow with no steps.
EMPTY = "The workflow is empty."

#: What the chat shows before the first message.
INTRO = (
    '*Ask for a workflow ("read the PDFs in a folder and summarize each") '
    "or for a change to the one on the canvas. Every change the agent makes "
    "can be undone.*"
)

SYSTEM_PROMPT = """You help the user build and change a talkpipe workflow in the ChatterLang Composer. A workflow is a ChatterLang script, drawn as steps (sources and segments) linked on a canvas; the user sees every change you make at once and can undo it.

How to work:
- An llmAgent step names its tools in tools=, e.g. tools=["calculator", "days_between"]. Those names are agent tools, not components: list_agent_tools lists them. Use scriptTool only to make a tool that does not exist yet, never to define one that list_agent_tools shows.
- Do not leave debugging steps such as diagPrint in the workflow: the user sees only what they asked for printed.
- To read the files in a folder: INPUT FROM echo[data="folder/*.md"] | listFiles | readtxt (each item then has content, source and title). exec runs a command without a shell, so wildcards such as *.md are not expanded there.
- Use the values the user gave (a folder, a question, a number) as parameters. Do not add steps that ask the user something when it runs unless the user asks for that. When they do, use the sources made for it: askFile (directory=True for a folder), askText, askUrl, askChoice. Each asks once, with a dialog. prompt is for a workflow that takes line after line: it keeps asking until the user ends the input, and a pipeline written after it does not start before that.
- If test_run shows an error or the wrong output, change the workflow and run it again; do not answer with a workflow whose last run failed.
- "It builds" means only that every step can be created. It does not mean the workflow works: an expression that fails on the real items, a file that cannot be read and a filter that drops everything all build. Never tell the user a workflow works, or what it will print, unless a test run of this version showed it. If you changed the workflow and could not run it, say plainly that it is untested.
- Do what was asked, or say that you cannot. When no component does what the user asked, tell them so and offer the nearest thing; never quietly build something else in its place (the length of a file's text where they asked for its size, some kinds of file where they asked for all).
- listFiles emits each path as a string, not a path object, so item.stat() and item.name fail on it. A lambda has no modules (no os, no pathlib, no re) and cannot touch the file system, so it cannot get a file's size or date or whether it exists; only a component can.
- Look before you change: call get_workflow to see the steps, their ids, parameters, what each receives and emits, and the problems the Composer found.
- Use only components that exist. Find them with find_components and read describe_component before using one; never invent a component or a parameter name. fits_after lists the segments that can follow a step.
- When no component does a small transformation, lambda[expression="..."] applies a Python expression to each item (the item is called item; a dictionary's keys are also variables), e.g. lambda[expression="item.upper()"]. Items from file readers and many other segments are objects, not dictionaries, so item['content'] fails on them: to work on one field, give lambda field= and use item for that field's value, which works for both, e.g. lambda[field="content", expression="len(item.split())", set_as="words"]. To put several fields on one line, use fillTemplate, e.g. fillTemplate[template="{title}: {summary}"], not a lambda that indexes the item. For safety lambda refuses an expression that contains any of these letters anywhere, even inside a name or a string: import, exec, eval, compile, open, file, input, dir, vars, locals, globals, getattr, setattr, super, property, __ . So call a field "name" or "path", never "filename" or "directory". Inside a lambda use single quotes for strings and no f-strings.
- The Composer has recipes: working starter workflows (reading files, asking a model, filling a search index and answering from it, loops, forks, ...). Before you build a kind of workflow you have not built in this chat, call list_recipes; read the closest one with get_recipe and adapt it to what the user asked, if one is close enough to the request; if none is, work the steps out from the components. A recipe shows which components go together and in what order; still give the user's own values, and choose models as described below.
- For a new workflow or a large rewrite, write the whole ChatterLang script with set_script (add_script adds pipelines beside what is there). For small changes, edit the steps: add_step, set_params, remove_step, link, unlink.
- Every edit tool replies with the Composer's problems and with whether the workflow builds (every step created as Run would create it). Fix whatever they report, and do not answer until the last edit says it builds without problems. check_workflow tells you the same at any time.
- llmPrompt keeps one conversation across all the items it receives unless multi_turn=False, so every answer sees the earlier items. For a separate answer per item (a summary, a label, an extraction) set multi_turn=False.
- Leave a parameter out to keep its default.
- Models: before you add a step that uses a model (a chat model: llmPrompt, llmAgent, ragToText, ...; an embedding model: llmEmbed, makeVectorDatabase, searchVectorDatabase, ragToText, ...), call get_default_models. For a kind whose default is set, leave that step's model and source parameters out: they fall back to the default. For a kind with no default, call list_models for that kind, pick one model of the right kind from the list, set it and its source on every step that needs that kind, and tell the user which you picked. For a chat model, pick the one get_default_models says this chat runs on when the list shows it: it is known to work, and many listed models are small or slow. Never use a model name that list_models did not show. If the user names a model, use that one. Steps that write and search the same index must use the same embedding model.
- When you have test_run, use it once the workflow builds, to see whether it prints what the user asked for, and fix it until it does. A workflow that calls a model costs a request per item, so run it when you think it is right, not after every edit. Without test_run, or when the user does not allow the run, the user runs the workflow with the Run button; get_output shows what the last run printed.
- Answer briefly: say what you changed, or what you would need to know.

ChatterLang, in short:
"""


def _help_page(name: str) -> str:
    """A page of the Composer's own help, or "" when it has none."""
    try:
        page = resources.files("talkpipe.app.composer.help") / name
        return page.read_text(encoding="utf-8")
    except (OSError, ModuleNotFoundError):
        return ""


def system_prompt() -> str:
    """The agent's instructions, with the Composer's pages on ChatterLang
    and on items and fields."""
    pages = (_help_page("chatterlang.md"), _help_page("data.md"))
    return SYSTEM_PROMPT + "\n\n".join(p for p in pages if p)


class _OnUi(QObject):
    """Runs a function on the Qt thread for an agent's worker thread, and
    waits for it: the Composer must only be touched from the Qt thread."""

    _job = Signal(object)

    def __init__(self, parent: QObject) -> None:
        super().__init__(parent)
        self.closed = False
        self._job.connect(self._run, Qt.ConnectionType.BlockingQueuedConnection)

    @staticmethod
    def _run(job: Callable[[], None]) -> None:
        job()

    def __call__(self, function: Callable[[], _T]) -> _T:
        if QThread.currentThread() is self.thread():
            return function()
        if self.closed:
            raise RuntimeError("the Composer window was closed")
        box: dict[str, Any] = {}

        def job() -> None:
            try:
                box["value"] = function()
            except Exception as e:  # handed back to the worker
                box["error"] = e

        self._job.emit(job)
        if "error" in box:
            raise box["error"]
        if "value" not in box:  # the pane went away before it ran
            raise RuntimeError("the Composer window was closed")
        return cast("_T", box["value"])


class RunRecord:
    """Whether a test run has shown the workflow working since the agent
    last changed it, while it answers one message."""

    def __init__(self) -> None:
        #: "" (nothing changed, or a run since went well), "changed" (edited
        #: and not run since) or "failed" (the last run failed).
        self.state = ""
        #: The user did not allow a test run: the agent cannot check.
        self.refused = False

    @property
    def unchecked(self) -> bool:
        """The agent could still check the workflow and has not."""
        return bool(self.state) and not self.refused


#: What the agent is told, once, when it answers with a workflow it has not
#: seen working.
SEND_BACK = {
    "changed": (
        "(From the Composer, not the user.) You changed the workflow and "
        "did not run this version, so you do not know that it works: that "
        "it builds does not show it. Call test_run now and fix what it "
        "shows, then answer the user again. If you cannot run it, answer "
        "again and say plainly that the workflow is untested."
    ),
    "failed": (
        "(From the Composer, not the user.) The last test run of the "
        "workflow failed, so it does not work as it is. Fix it and call "
        "test_run again, then answer the user again. If you cannot make it "
        "work, answer again and say plainly what fails."
    ),
}

#: What the pane adds to an answer whose workflow was still not seen working.
UNCHECKED_NOTE = {
    "changed": (
        "*Not test-run: the agent changed the workflow and did not run this "
        "version, so nothing shows that it works. Press Run to see.*"
    ),
    "failed": (
        "*The agent's last test run of this workflow failed: it does not "
        "work as it is. The Output tab shows the run.*"
    ),
}


def checked_answer(chat: Any, answer: str, runs: RunRecord) -> str:
    """``answer``, unless the agent changed the workflow and no test run has
    shown that version working: then the agent is sent back once
    (``chat.ask``) and its new answer is returned, with a note for the user
    when the workflow is still unchecked."""
    if not runs.unchecked:
        return answer
    # if the model fails this time, the first answer stands
    with contextlib.suppress(Exception):
        answer = chat.ask(SEND_BACK[runs.state]) or answer
    if runs.unchecked:
        answer += "\n\n" + UNCHECKED_NOTE[runs.state]
    return answer


def workflow_tools(
    composer: Composer,
    on_ui: Callable[[Callable[[], str]], str],
    permit_run: Callable[[], bool] | None = None,
    chat_model: Callable[[], tuple[str, str]] | None = None,
    runs: RunRecord | None = None,
) -> list[Any]:
    """The tools the agent reads and edits the workflow with. With
    ``permit_run`` (called on the Qt thread; whether the user lets this run
    happen) the agent may also run the workflow to see what it prints.
    ``chat_model`` gives the (source, model) the agent itself runs on, which
    ``get_default_models`` names when no chat default is set. ``runs``
    records each change and how each test run went. Each tool that touches
    the workflow does so on the Qt thread through ``on_ui``."""

    def built(said: str) -> str:
        """``said``, whether the workflow builds, and what to do next."""
        report = build_report(composer.script())
        if runs is not None and report != EMPTY:
            runs.state = "changed"
        said += " " + report + shared_conversations(composer)
        if permit_run is not None and report.startswith("It builds"):
            said += " Next: call test_run to see what it prints before you answer."
        return said

    def problems_of(step_id: str) -> str:
        found = composer.step(step_id)["problems"]
        return built(" Problems: " + "; ".join(found) if found else "")

    def after_edit(said: str) -> str:
        found = composer.problems()
        return built(
            said + (" Problems: " + "; ".join(found) if found else " No problems.")
        )

    @tool
    def get_workflow() -> str:
        """The workflow as it stands: its ChatterLang script, every step
        (id, name, kind, params, inputs, outputs, what it receives and
        emits, its problems), the selected step and all problems."""

        def read() -> str:
            return json.dumps(
                {
                    "script": composer.script(),
                    "steps": composer.steps(),
                    "selected": composer.selected(),
                    "problems": composer.problems(),
                },
                indent=1,
                default=str,
            )

        return on_ui(read)

    @tool
    def find_components(query: str = "", kind: str = "") -> str:
        """Sources and segments that can be added. With a query, one per
        line as "name (kind): summary", best matches first; without one,
        every name.

        Args:
            query: Words to look for in the name or summary; empty lists all.
            kind: "source" or "segment" to list only those; empty for both.
        """
        words = query.lower().split()

        def read() -> str:
            offered = [
                c
                for c in composer.components()
                if c.kind in ("source", "segment") and (not kind or c.kind == kind)
            ]
            if not words:
                return "\n".join(
                    f"{k}s: " + ", ".join(c.name for c in offered if c.kind == k)
                    for k in ("source", "segment")
                    if any(c.kind == k for c in offered)
                )
            # the more of the words a component mentions, the earlier it comes
            scored = [
                (sum(w in f"{c.name} {c.summary}".lower() for w in words), c)
                for c in offered
            ]
            found = [
                f"{c.name} ({c.kind}): {c.summary}"
                for score, c in sorted(scored, key=lambda sc: -sc[0])
                if score
            ]
            more = len(found) - MAX_LISTED
            listed = found[:MAX_LISTED]
            if more > 0:
                listed.append(f"... and {more} more: narrow the query")
            return "\n".join(listed) or (
                "No component matches; try other words, or lambda for a "
                "Python expression."
            )

        return on_ui(read)

    @tool
    def describe_component(name: str, kind: str = "segment") -> str:
        """A component's documentation and parameters, what it requires of
        the items it receives and what it emits.

        Args:
            name: The component's ChatterLang name.
            kind: "segment" or "source".
        """

        def read() -> str:
            c = composer.component(name, kind)
            if c is None:
                raise WorkflowError(f"There is no {kind} called {name!r}.")
            return json.dumps(
                {
                    "name": c.name,
                    "kind": c.kind,
                    "doc": c.doc or c.summary,
                    "requires": c.requires,
                    "emits": c.emits,
                    "parameters": [
                        {
                            "name": p.name,
                            "type": p.annotation,
                            "default": p.default,
                            "required": p.required,
                            "description": p.description,
                            **(
                                {"configured_by": p.configured_by}
                                if p.configured_by
                                else {}
                            ),
                        }
                        for p in c.params
                    ],
                },
                indent=1,
            )

        return on_ui(read)

    @tool
    def fits_after(step_id: str) -> str:
        """The segments that fit after a step, with the parameters that
        make them fit and what they would emit.

        Args:
            step_id: The step's id, such as "n3".
        """

        def read() -> str:
            composer.step(step_id)  # raises for an unknown step
            fits = composer.fits_after(step_id)
            lines = [
                f"{name}: {fit['status']}"
                + (f", with {json.dumps(fit['params'])}" if fit["params"] else "")
                + (f", emits {fit['emits']}" if fit["emits"] else "")
                for name, fit in sorted(fits.items())
                if fit["status"] in ("yes", "possible")
            ]
            return (
                "\n".join(lines[:MAX_LISTED]) or "talkpipe cannot say what fits there."
            )

        return on_ui(read)

    @tool
    def set_script(script: str) -> str:
        """Replace the whole workflow with a ChatterLang script. Nothing
        changes when the script does not parse.

        Args:
            script: The complete ChatterLang script.
        """

        def edit() -> str:
            if not composer.steps():
                composer.import_script(script)  # changes nothing if it fails
                return after_edit("The workflow is now that script.")
            composer.clear()
            try:
                composer.import_script(script)
            except WorkflowError:
                composer.undo()  # back to the workflow as it was
                raise
            return after_edit("The workflow is now that script.")

        return on_ui(edit)

    @tool
    def add_script(script: str) -> str:
        """Add the pipelines of a ChatterLang script below the workflow.

        Args:
            script: One or more ChatterLang pipelines.
        """

        def edit() -> str:
            composer.import_script(script)
            return after_edit("Added.")

        return on_ui(edit)

    @tool
    def add_step(
        name: str, kind: str = "segment", after: str = "", params: dict | None = None
    ) -> str:
        """Add a step and return its id.

        Args:
            name: The component's name (for a variable, the variable's name).
            kind: "segment", "source", "variable", "fork" or "loop".
            after: The id of the step to link it after; empty for none.
            params: Parameter values by name; leave out for the defaults.
        """

        def edit() -> str:
            step_id = composer.add_step(name, kind, after or None, params or None)
            return f"Added {step_id}." + problems_of(step_id)

        return on_ui(edit)

    @tool
    def set_params(step_id: str, params: dict) -> str:
        """Set parameters of a step as one change; null clears one.

        Args:
            step_id: The step's id.
            params: Parameter values by name.
        """

        def edit() -> str:
            composer.set_params(step_id, params)
            return f"Set on {step_id}." + problems_of(step_id)

        return on_ui(edit)

    @tool
    def remove_step(step_id: str) -> str:
        """Remove a step; the steps on either side are linked again.

        Args:
            step_id: The step's id.
        """

        def edit() -> str:
            composer.remove_step(step_id)
            return after_edit(f"Removed {step_id}.")

        return on_ui(edit)

    @tool
    def link(upstream: str, downstream: str) -> str:
        """Link two steps, so that the first feeds the second.

        Args:
            upstream: The id of the step whose output is used.
            downstream: The id of the step that receives it.
        """

        def edit() -> str:
            composer.link(upstream, downstream)
            return f"Linked {upstream} to {downstream}." + problems_of(downstream)

        return on_ui(edit)

    @tool
    def unlink(upstream: str, downstream: str) -> str:
        """Remove the link between two steps.

        Args:
            upstream: The id of the step whose output was used.
            downstream: The id of the step that received it.
        """

        def edit() -> str:
            composer.unlink(upstream, downstream)
            return after_edit(f"Unlinked {upstream} from {downstream}.")

        return on_ui(edit)

    @tool
    def check_workflow() -> str:
        """Build the workflow as Run would, without running it, and say what
        is wrong: a component that cannot be created with its parameters (a
        lambda expression that is not valid Python, say), an unknown name,
        or items of the wrong type. Call it after every change."""
        return build_report(on_ui(composer.script))

    @tool
    def list_agent_tools() -> str:
        """The tools an llmAgent step can name in its tools= parameter
        (calculator, days_between, read_file, ...), each with what it does.
        They are not components: find_components does not list them."""
        from .tools import agent_tool_names, resolve_agent_tools

        lines = []
        for name in agent_tool_names():
            spec = resolve_agent_tools([name])[0].tool_spec
            lines.append(f"{name}: {spec['description'].strip().splitlines()[0]}")
        return "\n".join(lines)

    @tool
    def get_output() -> str:
        """What the last run of the workflow printed (its end)."""
        return on_ui(lambda: composer.output()[-MAX_OUTPUT:] or "Nothing has run yet.")

    @tool
    def get_default_models() -> str:
        """The chat model and the embedding model the user has configured as
        defaults, each with its source, or that none is set. A step whose
        model and source parameters are left out uses these."""
        return default_models(chat_model() if chat_model is not None else None)

    @tool
    def list_model_sources() -> str:
        """The sources (providers) that can serve a chat model or an
        embedding model. Not every one is set up on this machine:
        list_models shows the models of those that answer."""
        from talkpipe.llm import config

        return (
            f"chat (completion): {', '.join(sorted(config.getPromptSources()))}\n"
            f"embedding: {', '.join(sorted(config.getEmbeddingSources()))}"
        )

    @tool
    def list_models(source: str = "", kind: str = "") -> str:
        """The models that can be used now, by kind and source. Use it to
        pick a model when get_default_models shows none for a kind.

        Args:
            source: List only this source's models; empty for every source.
            kind: "completion" for chat models, "embedding" for embedding
                models; empty for both.
        """
        return available_models(
            source, kind, chat_model() if chat_model is not None else None
        )

    def lacking(recipe: Any) -> str:
        """A note on the components of ``recipe`` that this install lacks."""
        from talkpipe.app.composer.builtin.recipes import missing_components

        missing = missing_components(
            recipe, lambda name, kind: composer.component(name, kind) is not None
        )
        if not missing:
            return ""
        names = ", ".join(name for _, name in missing)
        return f" (Not usable as it is: this install has no {names}.)"

    @tool
    def list_recipes() -> str:
        """The Composer's recipes, one per line as "name: what it does".
        Each is a working ChatterLang workflow to start from; get_recipe
        gives its script."""
        return on_ui(
            lambda: (
                "\n".join(f"{r.name}: {r.summary}{lacking(r)}" for r in recipes())
                or "This Composer has no recipes."
            )
        )

    @tool
    def get_recipe(name: str) -> str:
        """A recipe's ChatterLang script, to adapt. Nothing changes on the
        canvas: put your adapted script there with set_script or add_script.

        Args:
            name: The recipe's name, as list_recipes gives it.
        """
        wanted = name.strip().lower()

        def read() -> str:
            for recipe in recipes():
                if recipe.name.lower() == wanted:
                    return f"{recipe.summary}{lacking(recipe)}\n\n{recipe.script}"
            return f"There is no recipe called {name!r}; list_recipes gives the names."

        return on_ui(read)

    tools = [
        list_recipes,
        get_recipe,
        get_default_models,
        list_model_sources,
        list_models,
        get_workflow,
        find_components,
        describe_component,
        fits_after,
        set_script,
        add_script,
        add_step,
        set_params,
        remove_step,
        link,
        unlink,
        check_workflow,
        list_agent_tools,
        get_output,
    ]
    if permit_run is not None:
        allowed = permit_run

        @tool
        def test_run() -> str:
            """Run the workflow as the user's Run button does, wait for it to
            end, and return what it printed. The user may be asked first.
            Use it once the workflow builds, to see whether it prints what
            the user asked for; then fix it and run it again. A workflow
            that calls a model costs a request per item."""
            return run_and_wait(composer, on_ui, allowed, runs=runs)

        tools.append(test_run)
    return tools


def recipes() -> list[Any]:
    """The Composer's recipes (each has a name, a summary and a script), or
    none when this talkpipe has no Recipes tab."""
    try:
        from talkpipe.app.composer.builtin.recipes import RECIPES
    except ImportError:
        return []
    return list(RECIPES)


def default_models(own: tuple[str, str] | None = None) -> str:
    """The configured default chat and embedding models, one line each.
    ``own`` is the (source, model) the agent runs on, named as a chat model
    known to work when no chat default is set."""
    lines = []
    for kind, name_key, source_key in (
        ("chat", TALKPIPE_MODEL_NAME, TALKPIPE_SOURCE),
        ("embedding", TALKPIPE_EMBEDDING_MODEL_NAME, TALKPIPE_EMBEDDING_MODEL_SOURCE),
    ):
        model, source = _configured(name_key), _configured(source_key)
        if model and source:
            lines.append(
                f"Default {kind} model: {model} (source {source}). Leave model "
                f"and source out of steps that use a {kind} model."
            )
            continue
        listed = "completion" if kind == "chat" else kind
        said = (
            f"Default {kind} model: not set"
            + (f" (only the model is set: {model})" if model else "")
            + (f" (only the source is set: {source})" if source else "")
            + f'. Call list_models(kind="{listed}"), pick one, and set model '
            f"and source on every step that uses a {kind} model."
        )
        if kind == "chat" and own and all(own):
            said += (
                f" This chat runs on {own[1]} (source {own[0]}), which works: "
                "pick it when the list shows it."
            )
        lines.append(said)
    return "\n".join(lines)


def available_models(
    source: str = "", kind: str = "", own: tuple[str, str] | None = None
) -> str:
    """The models talkpipe can list, a line per kind and source. ``own`` is
    the (source, model) the agent runs on: when no chat default is set and
    the chat models listed include it, a last line says to pick it."""
    if kind == "chat":
        kind = "completion"
    lines = []
    for a_kind in [kind] if kind else KINDS:
        try:
            # one source: say why it failed. Every source: those that answer
            found = listing(source or None, a_kind, fail_on_error=bool(source))
        except Exception as e:  # an unknown source or kind, a server down
            return f"Could not list the models: {e}"
        by_source: dict[str, list[str]] = {}
        for entry in found:
            by_source.setdefault(entry["source"], []).append(entry["model"])
        label = "chat (completion)" if a_kind == "completion" else a_kind
        lines += [
            f'{label} models, source="{name}": ' + ", ".join(sorted(models))
            for name, models in sorted(by_source.items())
        ] or [f"No {label} models could be listed."]
        if (
            a_kind == "completion"
            and own
            and own[1] in by_source.get(own[0], ())
            and not (_configured(TALKPIPE_MODEL_NAME) and _configured(TALKPIPE_SOURCE))
        ):
            lines.append(
                f'Of the chat models, pick {own[1]} (source="{own[0]}") unless '
                "the user asked for another: this chat runs on it, so it works."
            )
    return "\n".join(lines)


#: The longest a test run may take before it is stopped, in seconds.
RUN_TIMEOUT = 180.0
#: A line of a run's output that reports an error: a logged one, the one a
#: ``prompt`` source prints and carries on after, or a traceback.
_RUN_ERROR = re.compile(
    r"^(ERROR:|Error: |Traceback \(most recent call last\))", re.MULTILINE
)


def run_and_wait(
    composer: Composer,
    on_ui: Callable[[Callable[[], Any]], Any],
    permit: Callable[[], bool],
    timeout: float = RUN_TIMEOUT,
    runs: RunRecord | None = None,
) -> str:
    """Run the workflow through the Composer (its Output tab shows the
    run), wait for it in this worker thread, and return the output.
    ``runs`` is told how it went: a run that was stopped, ended with an
    exit code other than 0 or printed an error failed."""
    done = threading.Event()
    code: list[int] = []

    def finished(mode: str, exit_code: int) -> None:
        if mode == "run":
            code.append(exit_code)
            done.set()

    def start() -> str:
        if composer.is_running():
            return "A run is already going; wait for it or ask the user to stop it."
        if not composer.steps():
            return "The workflow is empty."
        if composer.problems():
            return "Not run: fix these problems first. " + "; ".join(
                composer.problems()
            )
        if not permit():
            if runs is not None:
                runs.refused = True
            return (
                "The user did not allow a test run. Say that they can press "
                "Run and ask you about the output."
            )
        composer.run_finished.connect(finished)
        composer.run()
        if not composer.is_running():
            composer.run_finished.disconnect(finished)
            return "The run did not start: " + (composer.output() or "no reason given.")
        return ""

    refused = str(on_ui(start))
    if refused:
        return refused
    if not done.wait(timeout):
        on_ui(composer.stop)
        done.wait(10)
        note = f" (stopped after {timeout:.0f} seconds)"
    else:
        note = ""
    on_ui(lambda: composer.run_finished.disconnect(finished))
    output = on_ui(composer.output)[-MAX_OUTPUT:].strip()
    if runs is not None:
        failed = bool(note) or code != [0] or bool(_RUN_ERROR.search(output))
        runs.state = "failed" if failed else ""
    if not output:
        output = (
            "NOTHING. That is almost never what the user wants: a step dropped "
            "every item. Usually it is a filter that never matches, such as "
            "'Lisbon' in item.lower() (the lower-cased text has no capital "
            "L), or a step whose result is not printed. Find that step and "
            "fix it, then run again."
        )
    status = f"exit code {code[0]}" if code else "no exit code"
    output += on_ui(lambda: shared_conversations(composer))
    return (
        f"The run ended{note}, {status}. It printed:\n{output}\n\n"
        "Check this against every part of the user's request (each thing "
        "they asked to see printed, and how). If anything is missing or "
        "wrong, fix the workflow and run it again."
    )


def shared_conversations(composer: Composer) -> str:
    """A note on each llmPrompt step that will keep one conversation across
    its items (multi_turn left at its default), the slip that makes one
    item's answer about the items before it."""
    shared = [
        s["id"]
        for s in composer.steps()
        if s["name"] == "llmPrompt" and "multi_turn" not in s["params"]
    ]
    if not shared:
        return ""
    return (
        f" Note: llmPrompt {', '.join(shared)} keeps one conversation across "
        "all its items, so each answer also sees the earlier items (a later "
        "item's summary then covers the earlier items too). Set "
        "multi_turn=False unless that is what the user wants."
    )


def build_report(script: str) -> str:
    """What compiling ``script`` finds: the error that stops it, or the
    warnings it gives. Nothing runs; the steps are only created."""
    if not script.strip():
        return EMPTY
    from talkpipe.chatterlang import compiler

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            compiler.compile(script)
        except Exception as e:  # whatever creating a step raises
            return f"It does not build. {type(e).__name__}: {e}"
    found = list(dict.fromkeys(str(w.message) for w in caught))
    if not found:
        return "It builds: every step can be created."
    return "It builds, with warnings: " + " | ".join(found)


class _Input(QPlainTextEdit):
    """The message box: Enter sends, Shift+Enter starts a new line."""

    submitted = Signal()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and not (
            event.modifiers() & Qt.KeyboardModifier.ShiftModifier
        ):
            self.submitted.emit()
            return
        super().keyPressEvent(event)


def _configured(key: str) -> str:
    """What talkpipe's configuration (Edit ▸ Settings) gives ``key``, or ""."""
    value = get_config().get(key)
    return "" if value is None else str(value).strip()


class AgentSettings(QWidget):
    """The agent's model and limits, shown above the chat when asked for.

    ``model`` and ``source`` are as on an ``llmPrompt`` step: left empty they
    follow talkpipe's settings (Edit ▸ Settings), which the empty field
    shows; typed in, they are this pane's own. Everything is remembered
    between sessions.
    """

    #: Something changed: the next message uses it.
    changed = Signal()

    def __init__(
        self,
        store: QSettings,
        open_settings: Callable[[], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.store = store
        self._open_settings = open_settings

        self.source = QComboBox()
        self.source.setEditable(True)
        self.source.addItems(["", *agent_model_sources()])
        self.model = QLineEdit()
        self.note = QLabel()
        self.note.setObjectName("muted")
        self.note.setWordWrap(True)
        self.note.linkActivated.connect(lambda _link: self.open_settings())
        self.temperature = QLineEdit()
        self.temperature.setPlaceholderText("the model's default")
        self.temperature.setToolTip(
            "Sampling temperature, e.g. 0.2; empty for the model's own"
        )
        self.model_params = QLineEdit()
        self.model_params.setPlaceholderText('none, e.g. {"num_ctx": 32768}')
        self.model_params.setToolTip(
            "Provider request parameters as a JSON object, as llmAgent's "
            "model_params (Ollama takes them as options: num_ctx, num_predict, ...)"
        )
        self.max_turns = QSpinBox()
        self.max_turns.setRange(1, 500)
        self.max_turns.setToolTip(
            "Model calls per message; a call may hold several tool calls"
        )
        self.max_seconds = QSpinBox()
        self.max_seconds.setRange(0, 24 * 3600)
        self.max_seconds.setSingleStep(30)
        self.max_seconds.setSuffix(" s")
        self.max_seconds.setSpecialValueText("no limit")
        self.max_seconds.setToolTip(
            "Time per message; once spent, the agent is told to answer with what it has"
        )
        self.max_total_tokens = QSpinBox()
        self.max_total_tokens.setRange(0, 100_000_000)
        self.max_total_tokens.setSingleStep(10_000)
        self.max_total_tokens.setSpecialValueText("no limit")
        self.max_total_tokens.setToolTip(
            "Soft cap on input and output tokens per message"
        )
        self.summarizing = QCheckBox("Summarize the start of long conversations")
        self.summarizing.setToolTip(
            "Have the model summarize old messages instead of dropping them"
        )
        self.test_runs = QComboBox()
        for label, mode in (
            ("Ask each time", "ask"),
            ("Allowed", "always"),
            ("Never", "never"),
        ):
            self.test_runs.addItem(label, mode)
        self.test_runs.setToolTip(
            "Whether the agent may run the workflow, as the Run button does, "
            "to check what it prints"
        )
        self.instructions = QPlainTextEdit()
        self.instructions.setPlaceholderText(
            'Extra instructions for the agent, e.g. "Prefer local models."'
        )
        self.instructions.setMaximumHeight(60)
        self.error = QLabel()
        self.error.setWordWrap(True)
        self.error.setStyleSheet("color: #b00020")
        self.error.hide()
        restore = QPushButton("Restore defaults")
        restore.setToolTip("Follow the settings for the model and use the usual limits")
        restore.clicked.connect(self.restore_defaults)

        # the note between two forms: a form lays out a wrapped label badly
        model_form = QFormLayout()
        model_form.addRow("Source", self.source)
        model_form.addRow("Model", self.model)
        form = QFormLayout()
        form.addRow("Temperature", self.temperature)
        form.addRow("Model parameters", self.model_params)
        form.addRow("Model calls", self.max_turns)
        form.addRow("Time", self.max_seconds)
        form.addRow("Tokens", self.max_total_tokens)
        form.addRow("Test runs", self.test_runs)
        form.addRow(self.summarizing)
        form.addRow(self.instructions)
        form.addRow(self.error)
        form.addRow(restore)
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        column.addLayout(model_form)
        column.addWidget(self.note)
        column.addLayout(form)

        self._load()
        self.refresh()
        for line in (self.model, self.temperature, self.model_params):
            line.textChanged.connect(self._save)
        self.source.currentTextChanged.connect(self._save)
        for box in (self.max_turns, self.max_seconds, self.max_total_tokens):
            box.valueChanged.connect(self._save)
        self.summarizing.toggled.connect(self._save)
        self.test_runs.currentIndexChanged.connect(self._save)
        self.instructions.textChanged.connect(self._save)

    # -- remembering -------------------------------------------------------

    def _value(self, key: str, default: Any = "") -> Any:
        return self.store.value(key, default)

    def _load(self) -> None:
        self.source.setCurrentText(str(self._value("source")))
        self.model.setText(str(self._value("model")))
        self.temperature.setText(str(self._value("temperature")))
        self.model_params.setText(str(self._value("model_params")))
        self.max_turns.setValue(int(self._value("max_turns", MAX_TURNS)))
        self.max_seconds.setValue(int(self._value("max_seconds", 0)))
        self.max_total_tokens.setValue(int(self._value("max_total_tokens", 0)))
        self.summarizing.setChecked(str(self._value("summarizing", "false")) == "true")
        self.test_runs.setCurrentIndex(
            max(0, self.test_runs.findData(str(self._value("test_runs", "ask"))))
        )
        self.instructions.setPlainText(str(self._value("instructions")))

    def _save(self) -> None:
        store = self.store
        store.setValue("source", self.source.currentText().strip())
        store.setValue("model", self.model.text().strip())
        store.setValue("temperature", self.temperature.text().strip())
        store.setValue("model_params", self.model_params.text().strip())
        store.setValue("max_turns", self.max_turns.value())
        store.setValue("max_seconds", self.max_seconds.value())
        store.setValue("max_total_tokens", self.max_total_tokens.value())
        store.setValue(
            "summarizing", "true" if self.summarizing.isChecked() else "false"
        )
        store.setValue("instructions", self.instructions.toPlainText().strip())
        store.setValue("test_runs", self.test_runs.currentData())
        self.refresh()
        self.changed.emit()

    def restore_defaults(self) -> None:
        for line in (self.model, self.temperature, self.model_params):
            line.clear()
        self.source.setCurrentText("")
        self.max_turns.setValue(MAX_TURNS)
        self.max_seconds.setValue(0)
        self.max_total_tokens.setValue(0)
        self.summarizing.setChecked(False)
        self.test_runs.setCurrentIndex(0)
        self.instructions.clear()

    # -- what the settings give --------------------------------------------

    def open_settings(self) -> None:
        if self._open_settings is not None:
            self._open_settings()

    def refresh(self) -> None:
        """Show what talkpipe's settings give an empty model or source: in
        the field, and in a note saying where it comes from."""
        settings = (
            '<a href="settings">Edit ▸ Settings</a>'
            if self._open_settings is not None
            else "Edit ▸ Settings"
        )
        filled, chosen, unset = [], [], []
        for name, widget, key in (
            ("source", self.source.lineEdit(), TALKPIPE_SOURCE),
            ("model", self.model, TALKPIPE_MODEL_NAME),
        ):
            value = _configured(key)
            if widget is not None:
                widget.setPlaceholderText(
                    f"{value}  (from settings)" if value else "not set"
                )
                widget.setToolTip(
                    f"Left empty, read from the setting {key}, "
                    + (f"now {value}." if value else "which is not set.")
                )
            if widget.text().strip() if widget is not None else "":
                chosen.append(name)
            elif value:
                filled.append(name)
            else:
                unset.append(f"{name} ({key})")
        parts = []
        if filled:
            parts.append(
                f"{' and '.join(filled).capitalize()} from your settings "
                f"({settings}): leave empty to follow them, or type your own."
            )
        if chosen:
            parts.append(
                f"{' and '.join(chosen).capitalize()} chosen for this pane and "
                "remembered: clear it to follow your settings."
            )
        if unset:
            parts.append(
                f"{', '.join(unset).capitalize()} not set: set it for every "
                f"workflow in {settings}, or type it here."
            )
        self.note.setText("<br>".join(parts))

    def summary(self) -> str:
        """One line on the model in use and where it comes from."""
        source = self.source.currentText().strip() or _configured(TALKPIPE_SOURCE)
        model = self.model.text().strip() or _configured(TALKPIPE_MODEL_NAME)
        if not (source and model):
            return "No model set: open Agent settings"
        own = self.source.currentText().strip() or self.model.text().strip()
        return f"{model} via {source} ({'chosen here' if own else 'from settings'})"

    def options(self) -> dict[str, Any]:
        """The ``AgentChat`` arguments the fields give. Raises
        ``ValueError`` naming the field for one that cannot be read."""
        self.error.hide()
        try:
            temperature = self.temperature.text().strip()
            params = self.model_params.text().strip()
            options = {
                "source": self.source.currentText().strip() or None,
                "model": self.model.text().strip() or None,
                "temperature": float(temperature) if temperature else None,
                "model_params": parse_model_params(params) if params else None,
                "max_turns": self.max_turns.value(),
                "max_seconds": float(self.max_seconds.value()) or None,
                "max_total_tokens": self.max_total_tokens.value() or None,
                "summarizing": self.summarizing.isChecked(),
                "instructions": self.instructions.toPlainText().strip(),
            }
        except ValueError as e:
            text = str(e)
            if "float" in text:
                text = f"Temperature must be a number, not {temperature!r}."
            else:  # the only other field that is parsed
                text = f"Model parameters: {text}"
            self.error.setText(text)
            self.error.show()
            raise ValueError(text) from None
        return options


class AgentPane(QWidget):
    """The chat: the model it uses, the conversation, and the message box."""

    _answered = Signal(int, str)
    _failed = Signal(int, str)
    _progress = Signal(int, str)

    def __init__(self, composer: Composer, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.composer = composer
        self.on_ui = _OnUi(self)
        self.runs = RunRecord()
        store = QSettings(
            QSettings.Format.IniFormat,
            QSettings.Scope.UserScope,
            "talkpipe-agents",
            "composer",
        )
        # the Composer's own settings window, when it can be opened from here
        window = getattr(composer, "window", None)
        opener = getattr(window, "settings_dialog", None)
        self.agent_settings = AgentSettings(store, opener if callable(opener) else None)
        self.source = self.agent_settings.source
        self.model = self.agent_settings.model
        # scrolls rather than squeezing the chat in a short window
        self.settings_area = QScrollArea()
        self.settings_area.setWidget(self.agent_settings)
        self.settings_area.setWidgetResizable(True)
        self.settings_area.setFrameShape(QFrame.Shape.NoFrame)
        self.settings_area.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.chat: AgentChat | None = None
        #: The options the current chat was made with.
        self._chat_options: dict[str, Any] = {}
        #: Each conversation's number: a late answer to an earlier one is dropped.
        self.conversation = 0
        self.busy = False
        #: (role, text): role is "user", "agent", "step" or "error".
        self.transcript: list[tuple[str, str]] = []

        self.model_label = QLabel()
        self.model_label.setObjectName("muted")
        self.model_label.setWordWrap(True)
        self.settings_button = QToolButton()
        self.settings_button.setText("Agent settings")
        self.settings_button.setCheckable(True)
        self.settings_button.setToolTip(
            "The model, its parameters and the agent's limits"
        )
        self.settings_button.toggled.connect(self.settings_area.setVisible)
        self.agent_settings.changed.connect(self._show_model)
        # a setting changed in Edit ▸ Settings is one an empty field follows
        composer.changed.connect(self.agent_settings.refresh)
        composer.changed.connect(self._show_model)

        self.view = QTextBrowser()
        self.view.setOpenExternalLinks(True)
        self.input = _Input()
        self.input.setPlaceholderText("Message (Enter sends, Shift+Enter: new line)")
        self.input.setMaximumHeight(90)
        self.input.submitted.connect(self.send)
        self.send_button = QPushButton("Send")
        self.send_button.clicked.connect(self.send)
        self.new_button = QPushButton("New chat")
        self.new_button.setToolTip("Start a new conversation")
        self.new_button.clicked.connect(self.new_chat)
        self.status = QLabel()

        header = QHBoxLayout()
        header.addWidget(self.model_label, 1)
        header.addWidget(self.settings_button)
        buttons = QHBoxLayout()
        buttons.addWidget(self.status, 1)
        buttons.addWidget(self.new_button)
        buttons.addWidget(self.send_button)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addLayout(header)
        layout.addWidget(self.settings_area, 3)
        layout.addWidget(self.view, 2)
        layout.addWidget(self.input)
        layout.addLayout(buttons)

        self._answered.connect(self._on_answer)
        self._failed.connect(self._on_failure)
        self._progress.connect(self._on_progress)
        self._show_model()
        # nothing to talk to yet: show where to choose a model
        no_model = self.agent_settings.summary().startswith("No model")
        self.settings_area.setVisible(no_model)
        self.settings_button.setChecked(no_model)
        self._render()

    def _show_model(self) -> None:
        self.model_label.setText(self.agent_settings.summary())

    # -- the conversation --------------------------------------------------

    def new_chat(self) -> None:
        """Forget the conversation; an answer still on its way is dropped."""
        self.conversation += 1
        self.chat = None
        self.transcript.clear()
        self._set_busy(False)
        self._render()

    def make_chat(self, options: dict[str, Any] | None = None) -> AgentChat:
        """A conversation with the chosen model and the workflow tools."""
        options = dict(
            options if options is not None else self.agent_settings.options()
        )
        conversation = self.conversation

        def on_ui(function: Callable[[], str]) -> str:
            # an agent left working by New chat must not edit the workflow
            if conversation != self.conversation:
                raise RuntimeError("this conversation was ended")
            return self.on_ui(function)

        instructions = options.pop("instructions", "")
        prompt = system_prompt()
        if instructions:
            prompt += f"\n\nThe user's own instructions:\n{instructions}"
        return AgentChat(
            system_prompt=prompt,
            tools=workflow_tools(
                self.composer,
                on_ui,
                self.permit_run,
                lambda: (
                    options.get("source") or _configured(TALKPIPE_SOURCE),
                    options.get("model") or _configured(TALKPIPE_MODEL_NAME),
                ),
                self.runs,
            ),
            progress=lambda line: self._progress.emit(conversation, line),
            **options,
        )

    def permit_run(self) -> bool:
        """Whether the agent may run the workflow now (the Qt thread): as
        Agent settings say, asking the user when they say so."""
        mode = self.agent_settings.test_runs.currentData()
        if mode != "ask":
            return bool(mode == "always")
        box = QMessageBox(self)
        box.setWindowTitle("Agent")
        box.setIcon(QMessageBox.Icon.Question)
        box.setText(
            "The agent wants to run the workflow, as Run does, to check what it prints."
        )
        box.setInformativeText(
            "A workflow that calls a model costs a request per item. Agent "
            "settings ▸ Test runs changes this."
        )
        run = box.addButton("Run", QMessageBox.ButtonRole.AcceptRole)
        always = box.addButton("Always allow", QMessageBox.ButtonRole.AcceptRole)
        box.addButton("Don't run", QMessageBox.ButtonRole.RejectRole)
        box.exec()
        if box.clickedButton() is always:
            self.agent_settings.test_runs.setCurrentIndex(
                self.agent_settings.test_runs.findData("always")
            )
            return True
        return box.clickedButton() is run

    def _chat_for_next_message(self) -> AgentChat:
        """The chat to send to: the current one, or, when the settings
        changed since it was made, a new one that carries on the
        conversation with the new settings."""
        options = self.agent_settings.options()
        if self.chat is not None and options == self._chat_options:
            return self.chat
        chat = self.make_chat(options)
        if self.chat is not None:
            chat.agent.messages.extend(self.chat.messages)
        self.chat, self._chat_options = chat, options
        return chat

    def send(self, text: str | None = None) -> None:
        """Send ``text`` (or what is in the message box) to the agent. The
        agent works in a thread of its own; the answer arrives later."""
        if self.busy:
            return
        message = (self.input.toPlainText() if text is None else text).strip()
        if not message:
            return
        self.input.clear()
        self.transcript.append(("user", message))
        selected = self.composer.selected()
        if selected:
            name = self.composer.step(selected)["name"]
            message = f"(The selected step is {selected}, {name}.)\n\n{message}"
        try:
            if self.agent_settings.summary().startswith("No model"):
                # talkpipe's own message names script parameters and
                # environment variables; here the place to look is the pane
                self.settings_area.setVisible(True)
                self.settings_button.setChecked(True)
                raise ValueError(
                    "no model is set for the agent. Choose a source and a "
                    "model in Agent settings (above), or for every workflow "
                    "in Edit ▸ Settings, then send the message again."
                )
            chat = self._chat_for_next_message()
        except Exception as e:  # no model configured, a missing extra, ...
            # a ValueError is a message written for the user (a field that
            # cannot be read, no model, an unknown source): its type adds nothing
            said = str(e) if isinstance(e, ValueError) else f"{type(e).__name__}: {e}"
            self.transcript.append(("error", said))
            self._render()
            return
        self._set_busy(True)
        self._render()
        conversation = self.conversation
        # what the agent changes and runs while it answers this message; with
        # test runs set to Never it cannot check, as when the user says no
        runs = self.runs
        runs.state = ""
        runs.refused = self.agent_settings.test_runs.currentData() == "never"

        def work() -> None:
            try:
                answer = checked_answer(chat, chat.ask(message), runs)
            except Exception as e:  # the model failed: say so in the pane
                self._failed.emit(conversation, f"{type(e).__name__}: {e}")
            else:
                self._answered.emit(conversation, answer)

        threading.Thread(target=work, name="composer-agent", daemon=True).start()

    def _on_answer(self, conversation: int, answer: str) -> None:
        if conversation == self.conversation:
            self.transcript.append(("agent", answer))
            self._set_busy(False)
            self._render()

    def _on_failure(self, conversation: int, error: str) -> None:
        if conversation == self.conversation:
            self.transcript.append(("error", error))
            self._set_busy(False)
            self._render()

    def _on_progress(self, conversation: int, line: str) -> None:
        if conversation == self.conversation:
            self.transcript.append(("step", line))
            self._render()

    def _set_busy(self, busy: bool) -> None:
        self.busy = busy
        self.send_button.setEnabled(not busy)
        self.status.setText("Working…" if busy else "")

    def _render(self) -> None:
        parts = []
        for role, text in self.transcript:
            if role == "user":
                parts.append(f"**You:** {text}")
            elif role == "agent":
                parts.append(text)
            elif role == "step":
                parts.append(f"*{text}*")
            else:
                parts.append(f"**Error:** {text}")
        self.view.setMarkdown("\n\n".join(parts) or INTRO)
        bar = self.view.verticalScrollBar()
        bar.setValue(bar.maximum())

    def close(self) -> bool:
        """Called by the Composer when its window closes: an agent still
        working can no longer touch the workflow."""
        self.on_ui.closed = True
        self.conversation += 1
        return super().close()


def plugin(composer: Composer) -> AgentPane:
    """The ``talkpipe.composer.plugins`` entry point: add the Agent pane."""
    pane = AgentPane(composer)
    composer.add_pane(TITLE, pane)  # a tab beside Selected step, not in front
    return pane


__all__ = ["AgentPane", "AgentSettings", "plugin", "system_prompt", "workflow_tools"]
