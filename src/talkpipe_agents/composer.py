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
checked, drawn and undoable like one made by hand. The agent never runs
the workflow: the user does, with the Run button, and the pane passes what
the run printed to the agent (a failed run with one click, any run with the
user's next message).

The model is chosen in the pane (empty fields mean talkpipe's configured
``default_model_source`` / ``default_model_name``) and remembered.

Nothing here runs outside the Composer: the module imports Qt.
"""

from __future__ import annotations

import json
import os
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
from talkpipe.app.composer.api import Composer, Recipe, WorkflowError
from talkpipe.llm.model_listing import KINDS
from talkpipe.llm.model_listing import list_models as listing
from talkpipe.pipe.category import CATEGORIES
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
from .recipes import AGENT_RECIPES

_T = TypeVar("_T")

#: The pane's title, also its entry in the View and Plugins menus.
TITLE = "Agent"
#: Model calls per message: building a workflow takes many tool calls.
MAX_TURNS = 30
#: The most components ``find_components`` lists at once.
MAX_LISTED = 60
#: How much of a run's output the agent is shown, from the end.
MAX_OUTPUT = 4000
#: How much of a step's parameters ``fits_after`` shows, in characters.
MAX_PARAMS_SHOWN = 200
#: The most items ``get_items`` shows of a step.
MAX_ITEMS = 10
#: What keeping a step that reads and sets fields is answered with.
ON_FIELDS = (
    " It reads one field of each item and stores its result in another, so "
    "the items it receives must have fields: after a step that emits plain "
    'text, put toDict[field_list="_:text"] before it and give it field="text".'
)


def named_as(form: str, name: str) -> str:
    """The Composer's form for a step with the name the user asked for in
    place of the one the Composer made from the description. An empty name,
    or one that is no Python name, leaves the form as it is."""
    name = name.strip()
    made = re.search(r'@register_segment\("(\w+)"\)', form)
    if not made or not name.isidentifier() or name == made.group(1):
        return form
    return re.sub(rf"\b{re.escape(made.group(1))}\b", name, form)


#: Who the user is told wrote a step the agent keeps.
STEP_AUTHOR = "The Agent pane"
#: What starts a request sent with *Send to Agent* in the Composer's
#: *Ask your AI assistant for a step*.
WRITE_STEP = (
    "Write the step this request asks for and call keep_my_step with the "
    "Python file: that shows it to me and adds it to My steps. Do not answer "
    "with the code instead, and do not put the step in the workflow unless I "
    "ask. Then tell me its name in one sentence. The request:\n\n"
)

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
- Several fixed texts as separate items: INPUT FROM echo[data="first text|second text|third text", delimiter="|"]. echo splits its data at the delimiter (a comma by default, so give another one when the texts have commas); a line break written in data does not split it, and one pipeline per text is never the way.
- Change only what was asked. To add to a parameter such as a system prompt, keep what it says and add to it; do not replace it. When you change the field a step stores its result in (set_as), change every later step that reads the old field too.
- To read the files in a folder: INPUT FROM echo[data="folder/*.md"] | listFiles | readtxt (each item then has content, source and title). exec runs a command without a shell, so wildcards such as *.md are not expanded there.
- Use the values the user gave (a folder, a question, a number) as parameters. Do not add steps that ask the user something when it runs unless the user asks for that. When they do, use the sources made for it: askFile (directory=True for a folder), askText, askUrl, askChoice. Each asks once, with a dialog. prompt is for a workflow that takes line after line: it keeps asking until the user ends the input, and a pipeline written after it does not start before that.
- You cannot run the workflow; only the user can, with the Run button. When they have, the Composer tells you how the run ended and what it printed, in a note before their message; get_output shows the same. Fix the cause the run shows (the step named in the error, the item it failed on) instead of working around it, and do not answer a failed run without changing the workflow unless you say plainly why you cannot fix it.
- "It builds" means only that every step can be created. It does not mean the workflow works: an expression that fails on the real items, a file that cannot be read and a filter that drops everything all build. Never tell the user a workflow works, or what it will print, unless a run of this version showed it. After a change, say that it builds and has not been run, and ask the user to press Run.
- Do what was asked, or say that you cannot. When no component does what the user asked, tell them so, and offer the nearest thing or to write a step of their own; never quietly build something else in its place (the length of a file's text where they asked for its size, some kinds of file where they asked for all).
- "It builds" means only that every step can be created. Never tell the user a workflow works, or "builds successfully" as if that were a test: say it has not been run, and that the run will show. When you are told a run failed, start from that failure, also when the new message asks for something else.
- When a tool call is refused (a limit is spent, the user declined, you may not read something), nothing was done: say so, and never describe as done what a refused call would have done.
- A step of the user's own: when they ask for one, or agree to your offer, call how_to_write_a_step (with after= the step it will follow, so you see the fields it receives, and name= the name they asked for, if any), write the Python file exactly to that form, and give it to keep_my_step. Call the step by the name keep_my_step returns, never by another. Such a step reads one field of each item and stores its result in another, so its items must have fields: after a step that emits plain text, put toDict[field_list="_:text"] before it and give it field="text". The user is shown the code and decides; if keep_my_step says it was not kept, fix what it says or tell the user they declined. A kept step is one of My steps (get_workflow lists them) and goes in with add_step like any component. Prefer an existing component, or a lambda for a one-line change.
- listFiles emits each path as a string, not a path object, so item.stat() and item.name fail on it. A lambda has no modules (no os, no pathlib, no re) and cannot touch the file system, so it cannot get a file's size or date or whether it exists; only a component can (find one: fileInfo, where it is installed, gives a file's size and date).
- Look before you change: call get_workflow to see the steps, their ids, parameters, what each receives and emits, and the problems the Composer found.
- After a run, get_items shows the first items a step really passed on, if the user allows it in Agent settings; use it to see which fields exist before you use them further on. If it is not allowed, work from what get_workflow says each step emits and do not ask the user to allow it unless you cannot go on without it.
- Use only components that exist. Find them with find_components and read describe_component before using one; never invent a component or a parameter name. To choose what follows a step, and whenever the user asks what they could do next, call fits_after for that step and answer from it, not from memory: it lists the segments that fit after a change (with the change to make), then those made for the items the step emits, then those that take any item. Mind what the items are, not only their type: text that is a file name or a web address wants a segment from the first group, after the cast its note names.
- When no component does a small transformation, lambda[expression="..."] applies a Python expression to each item (the item is called item; a dictionary's keys are also variables), e.g. lambda[expression="item.upper()"]. Items from file readers and many other segments are objects, not dictionaries, so item['content'] fails on them: to work on one field, give lambda field= and use item for that field's value, which works for both, e.g. lambda[field="content", expression="len(item.split())", set_as="words"]. To put several fields on one line, use fillTemplate, e.g. fillTemplate[template="{title}: {summary}"], not a lambda that indexes the item. For safety lambda refuses an expression that contains any of these letters anywhere, even inside a name or a string: import, exec, eval, compile, open, file, input, dir, vars, locals, globals, getattr, setattr, super, property, __ . Its only functions are abs, all, any, bool, dict, enumerate, filter, float, int, isinstance, len, list, map, max, min, range, repr, reversed, round, set, sorted, str, sum, tuple and zip (no next, print or type). So call a field "name" or "path", never "filename" or "directory". Inside a lambda use single quotes for strings and no f-strings.
- The Composer has recipes: working starter workflows (reading files, asking a model, filling a search index and answering from it, loops, forks, ...). Before you build a kind of workflow you have not built in this chat, call list_recipes; read the closest one with get_recipe and adapt it to what the user asked, if one is close enough to the request; if none is, work the steps out from the components. A recipe shows which components go together and in what order; still give the user's own values, and choose models as described below.
- For a new workflow or a large rewrite, write the whole ChatterLang script with set_script (add_script adds pipelines beside what is there). For small changes, edit the steps: add_step, set_params, remove_step, link, unlink.
- Every edit tool replies with the Composer's problems and with whether the workflow builds (every step created as Run would create it). Fix whatever they report, and do not answer until the last edit says it builds without problems. check_workflow tells you the same at any time.
- llmPrompt keeps one conversation across all the items it receives unless multi_turn=False, so every answer sees the earlier items. For a separate answer per item (a summary, a label, an extraction) set multi_turn=False. A model step that has a job needs a system_prompt that says it ("Summarize the note in one sentence."): without one the model simply replies to the text it is given, at any length.
- Leave a parameter out to keep its default.
- Models: before you add a step that uses a model (a chat model: llmPrompt, llmAgent, ragToText, ...; an embedding model: llmEmbed, makeVectorDatabase, searchVectorDatabase, ragToText, ...), call get_default_models. For a kind whose default is set, leave that step's model and source parameters out: they fall back to the default. For a kind with no default, call list_models for that kind, pick one model of the right kind from the list, set it and its source on every step that needs that kind, and tell the user which you picked. For a chat model, pick the one get_default_models says this chat runs on when the list shows it: it is known to work, and many listed models are small or slow. Never use a model name that list_models did not show. If the user names a model, use that one. Steps that write and search the same index must use the same embedding model. An index must store the text it embeds, or a search finds documents with nothing to answer from: keep the embedded field (content) in addToLanceDB's metadata_field_list, and search the table_name the index was written to. The content_field of ragToText (and query_field of searchVectorDatabase) names the field of the incoming item that holds the question, not a field of the stored documents: after toDict[field_list=\"_:text\"] it is \"text\".
- Answer briefly: say what you changed, or what you would need to know.

ChatterLang, in short:
"""


#: What a model that ends its turn without a word is shown as having said.
NO_ANSWER = (
    "*The agent finished without saying anything. What it did is in the "
    "steps above; ask it what it changed, or look at the canvas.*"
)


def as_text(text: str) -> str:
    """``text`` for the chat's Markdown so that it shows as it is: a tool
    line with ``*.md`` in it is not half in italics with its star gone, and
    the lines of what the user typed stay lines."""
    escaped = re.sub(r"([\\`*_\[\]<>#~|])", r"\\\1", text)
    return escaped.replace("\n", "  \n")


def said_here(answer: str) -> str:
    """The agent's answer as the pane shows it: an empty one is said to be
    empty, and the limit that stopped it is called what the pane calls it
    (the chat's ``max_turns`` is *Model calls* in Agent settings)."""
    if not answer.strip():
        return NO_ANSWER
    return in_pane_words(answer).replace(
        "raise the limit or ask a smaller question",
        "raise it in Agent settings, or ask for less at once",
    )


def in_pane_words(text: str) -> str:
    """A limit called what its field in Agent settings is called: the chat's
    ``max_turns`` is *Model calls* there, its token limit *Tokens*."""
    return re.sub(
        r"\b(?:turns|total_tokens) limit\b",
        lambda m: (
            ("Model calls" if m.group(0).startswith("turns") else "Tokens") + " limit"
        ),
        text,
    )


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
    """What the pane knows of the workflow's runs: whether the agent has
    changed it since a run went well, and the user's last run."""

    def __init__(self) -> None:
        #: "" (nothing changed, or a run since went well), "changed" (the
        #: agent changed it and it has not been run since) or "failed" (the
        #: last run failed).
        self.state = ""
        #: The agent changed the workflow while answering the current message.
        self.edited = False
        #: What the pane adds to the answer to that message: things that
        #: happened which the agent may not say, or may say otherwise.
        self.notes: list[str] = []
        #: A limit stopped the agent while it answered that message.
        self.stopped = False
        #: The script of the run going on or just ended.
        self.script = ""
        #: The note on the last run that the agent has not been given yet.
        self.report = ""
        #: That run failed.
        self.failed = False

    def note(self, text: str) -> None:
        if text not in self.notes:
            self.notes.append(text)

    def begin(self) -> None:
        """A message is being sent: nothing has happened in answer to it."""
        self.edited = False
        self.stopped = False
        self.notes = []

    def ran(self, output: str, exit_code: int, changed_since: bool) -> None:
        """The user's run of the workflow ended."""
        self.failed = exit_code != 0 or bool(_RUN_ERROR.search(output))
        self.state = "failed" if self.failed else ""
        self.report = run_report(output, exit_code, self.failed, changed_since)

    def take_report(self) -> tuple[str, bool]:
        """The note on the last run and whether it failed, once: the agent
        is told of each run one time."""
        report, self.report = self.report, ""
        return report, bool(report) and self.failed


#: A line of a run's output that reports an error: a logged one, the one a
#: ``prompt`` source prints and carries on after, or a traceback.
_RUN_ERROR = re.compile(
    r"^(ERROR:|Error: |Traceback \(most recent call last\)).*$", re.MULTILINE
)
#: The most error lines of a long output that go before its end.
MAX_ERRORS = 5
#: How much of one such line is kept.
MAX_ERROR_LINE = 600


def first_error(output: str) -> str:
    """The first line of ``output`` that reports an error, shortened."""
    found = _RUN_ERROR.search(output)
    line = found.group(0) if found else ""
    return line if len(line) <= 200 else line[:200] + "…"


def run_excerpt(output: str) -> str:
    """What the agent is shown of a run's output: all of it when short,
    otherwise its end, after the error lines that the end leaves out (an
    error printed before a long listing is the line that matters)."""
    output = output.strip()
    if len(output) <= MAX_OUTPUT:
        return output
    start, end = output[:-MAX_OUTPUT], output[-MAX_OUTPUT:]
    errors = list(
        dict.fromkeys(
            found.group(0)[:MAX_ERROR_LINE] for found in _RUN_ERROR.finditer(start)
        )
    )[:MAX_ERRORS]
    return "\n".join([*errors, "[...]", end])


def run_report(output: str, exit_code: int, failed: bool, changed_since: bool) -> str:
    """The note that tells the agent of a run the user made."""
    shown = run_excerpt(output) or (
        "NOTHING. That is almost never what the user wants: a step dropped "
        "every item (a filter that never matches, such as 'Lisbon' in "
        "item.lower(), where the lower-cased text has no capital L), or the "
        "result is not printed."
    )
    return (
        "(From the Composer, not typed by the user: the user ran the workflow"
        + (", which has been changed since" if changed_since else "")
        + f". The run ended with exit code {exit_code}"
        + (" and FAILED" if failed else "")
        + f". It printed:\n{shown}\n)"
    )


#: What the pane adds to an answer that changed the workflow.
NOT_RUN_NOTE = (
    "*Not run yet: the agent changed the workflow and cannot run it. Press "
    "Run to see what it does; if the run fails, Send run to agent passes "
    "the result back.*"
)
#: What it adds to an answer to a failed run that left the workflow as it was.
STILL_FAILED_NOTE = (
    "*The agent did not change the workflow, so the run that failed will fail again.*"
)
#: What Send run to agent sends as the user's message.
FIX_RUN = "I ran the workflow and it failed. Fix what the run shows."


#: What it adds when a limit stopped the agent before it changed anything:
#: a model stopped mid-way tends to describe what it was about to do as done.
UNCHANGED_NOTE = (
    "*A limit in Agent settings stopped the agent before it changed "
    "anything: the workflow is as it was, whatever the answer says. Raise "
    "the limit, or ask for less at once.*"
)
#: What it adds when the agent asked for the items of a run it may not read.
ITEMS_NOT_READ_NOTE = (
    "*The agent asked to read the items of your last run and was not "
    "allowed to: anything it says about them is a guess. To let it look, "
    "tick Let the agent read the items of the last run in Agent settings.*"
)


#: What the pane asks the agent when it answered past a warning.
LEFT_WRONG = (
    "(From the Composer, not from the user.) The workflow as you left it "
    "still has this:{left} Fix each of these now with the edit tools. Leave "
    "one only if the user asked for exactly that, and then say so. Then "
    "answer the user's last message again, in full: they see only this "
    "answer, not your earlier one."
)


def left_wrong(composer: Composer) -> str:
    """What is still wrong with the workflow once the agent has answered:
    the Composer's problems and the pane's own warnings. An edit's reply
    tells the agent each of them, and now and then it answers all the same.
    A workflow that takes typed lines (``prompt``) is a conversation, so
    its one shared conversation is not counted."""
    problems = composer.problems()
    chats = any(s["name"] == "prompt" for s in composer.steps())
    return (
        (" Problems: " + "; ".join(problems) + "." if problems else "")
        + field_warnings(composer)
        + index_warnings(composer)
        + table_warnings(composer)
        + model_warnings(composer)
        + ("" if chats else shared_conversations(composer))
    )


def noted_answer(answer: str, runs: RunRecord, told_of_failure: bool) -> str:
    """``answer`` with the pane's own notes on what the agent may not say:
    that the workflow it just changed has not been run, that it answered a
    failed run and left the workflow as it was, that a limit stopped it
    before it changed anything, and what was refused along the way."""
    notes = list(runs.notes)
    if runs.edited:
        notes.append(NOT_RUN_NOTE)
    else:
        if runs.stopped:
            notes.append(UNCHANGED_NOTE)
        if told_of_failure:
            notes.append(STILL_FAILED_NOTE)
    return "\n\n".join([answer, *notes])


#: Words that mean the same when looking for a component: a query word also
#: finds the components that use another word of its group.
SYNONYMS = (
    ("ask", "prompt", "choose", "question", "dialog"),
    ("size", "stat", "info", "metadata", "bytes"),
    ("date", "time", "modified"),
    ("folder", "directory"),
    ("file", "path"),
    ("write", "save", "export", "dump"),
    ("read", "load", "extract", "parse"),
    ("list", "walk", "glob"),
    ("csv", "tsv", "spreadsheet", "table"),
    ("filter", "keep", "drop", "where", "select"),
    ("web", "url", "http", "download", "fetch"),
    ("search", "query", "retrieve", "lookup"),
    ("model", "llm"),
    ("summarize", "summary"),
    ("count", "number", "length"),
    ("sort", "order", "rank"),
    ("delete", "remove"),
    ("email", "mail"),
    ("print", "show", "display"),
    ("convert", "cast", "transform"),
)
#: What a query word is worth where a component has it: in its name, in its
#: summary, or only in its documentation and parameters (there as a whole
#: word: "stat" is not "status"). A word of the same group is worth less.
_WORTH = {True: (12, 8, 2), False: (5, 3, 1)}
#: The most components listed that mention the query only in their
#: documentation or parameters.
MAX_DOC_ONLY = 10


def _word_score(word: str, name: str, summary: str, doc: str) -> tuple[int, bool]:
    """What ``word`` finding the component is worth, and whether its name
    or summary had the word or one of its group. Each further word of the
    group that the component uses adds one, so of two components found by
    a synonym the one that is more about the subject comes first."""
    group = {w for g in SYNONYMS if word in g for w in g} | {word}
    best, direct, used = 0, False, 0
    for w in sorted(group):
        in_name, in_summary = w in name, w in summary
        in_doc = bool(re.search(rf"\b{re.escape(w)}(s|es)?\b", doc))
        if not (in_name or in_summary or in_doc):
            continue
        used += 1
        name_worth, summary_worth, doc_worth = _WORTH[w == word]
        worth = name_worth if in_name else summary_worth if in_summary else doc_worth
        if worth > best:
            best = worth
        direct = direct or in_name or in_summary
    return (best + used - 1 if best else 0), direct


#: The smallest context window (Ollama's ``num_ctx``) the pane summarizes
#: in. Its tools and instructions take about 5,000 tokens; in 8,192 the
#: results of a few tool calls were summarized away at once, and the agent
#: made the same calls until its limit.
MIN_SUMMARIZING_WINDOW = 16384


#: Items of these types have no fields to set one on.
PLAIN_ITEMS = frozenset({"str", "int", "float", "bool", "bytes", "path", "url"})


def field_warnings(composer: Composer) -> str:
    """What compiling does not see: a step that stores its result in a field
    (``set_as``) of items that are plain text or numbers, which fails on
    the first item. A step of the user's own does it by default."""
    found = []
    for step in composer.steps():
        if step["kind"] != "segment" or step.get("receives") not in PLAIN_ITEMS:
            continue
        set_as = step["params"].get("set_as")
        if set_as is None and "set_as" not in step["params"]:
            component = composer.component(step["name"])
            param = component.param("set_as") if component else None
            set_as = param.default if param else None
        if not set_as or str(set_as) in ("None", "''", '""'):
            continue
        found.append(
            f"{step['id']} ({step['name']}) stores its result in the field "
            f"{str(set_as).strip(chr(39) + chr(34))!r}, but the items it receives "
            f"are plain {step['receives']} with no fields, so the run will fail. "
            'Put toDict[field_list="_:text"] before it and give it field="text", '
            "or clear set_as (if the step allows that) to emit the result itself."
        )
    return " Will fail when run: " + " | ".join(found) if found else ""


def _unquoted(value: Any) -> str:
    return str(value or "").strip("'\" ")


def index_warnings(composer: Composer) -> str:
    """What compiling and a run do not show: an index that keeps the vectors
    of a text and not the text. ``addToLanceDB`` stores the fields its
    ``metadata_field_list`` names, or the whole item without one; when the
    field that was embedded is not among them, every later search finds
    documents with nothing in them to answer from."""
    steps = composer.steps()
    embedded: list[str] = []
    for step in steps:
        field = _unquoted(step["params"].get("field"))
        if step["name"] == "llmEmbed" and field not in ("", "_", *embedded):
            embedded.append(field)
    found = []
    for step in steps:
        if step["name"] != "addToLanceDB" or not embedded:
            continue
        text = embedded[0]
        start = f"{step['id']} (addToLanceDB) does not store the text it indexes: "
        why = (
            f"{text!r}, the field that was embedded, so a search of this index "
            "finds documents with no text to answer from. "
        )
        listed = _unquoted(step["params"].get("metadata_field_list"))
        if listed:
            stored = {part.split(":")[0].strip() for part in listed.split(",")}
            if stored.isdisjoint(embedded):
                found.append(
                    f'{start}metadata_field_list="{listed}" leaves out {why}'
                    f"Add {text!r} to metadata_field_list"
                )
            continue
        # no list: the whole item is stored, so the text must still be in it
        received = str(step.get("receives") or "")
        fields = set(re.findall(r"(\w+):", received))
        if "{" in received and "..." not in received and fields.isdisjoint(embedded):
            found.append(
                f"{start}the items it receives ({received}) no longer have {why}"
                f"Keep {text!r} in the items up to this step"
            )
    return " Will not work: " + " | ".join(found) + "." if found else ""


#: Steps that search a LanceDB index, which name its path and table.
INDEX_SEARCHERS = (
    "ragToText",
    "ragToBinaryAnswer",
    "ragToScore",
    "searchVectorDatabase",
    "searchLanceDB",
)
#: Steps that write one.
INDEX_WRITERS = ("addToLanceDB", "makeVectorDatabase")


def table_warnings(composer: Composer) -> str:
    """A search of an index that is on disk, in a table the index does not
    have: it runs and finds nothing. Usually the index was written with one
    table name in an earlier workflow and is searched with the default."""
    steps = composer.steps()
    written = {
        _unquoted(s["params"].get("path")) for s in steps if s["name"] in INDEX_WRITERS
    }
    found = []
    for step in steps:
        if step["name"] not in INDEX_SEARCHERS:
            continue
        path = _unquoted(step["params"].get("path"))
        if not path or "://" in path or path in written or not os.path.isdir(path):
            continue
        table = _unquoted(step["params"].get("table_name"))
        if not table:
            component = composer.component(step["name"], step["kind"])
            param = component.param("table_name") if component else None
            table = _unquoted(param.default if param else "")
        tables = sorted(
            name.removesuffix(".lance")
            for name in os.listdir(path)
            if name.endswith(".lance")
        )
        if not table or not tables or table in tables:
            continue
        fix = (
            f'Set table_name="{tables[0]}" on the step'
            if len(tables) == 1
            else "Set table_name to the one that was written"
        )
        found.append(
            f"{step['id']} ({step['name']}) searches the table {table!r}, but "
            f"the index at {path} has no table {table!r}: it has "
            + ", ".join(repr(name) for name in tables)
            + f". {fix}"
        )
    return " Will find nothing: " + " | ".join(found) + "." if found else ""


#: The parameter of a search step that names the question's field.
QUESTION_FIELDS = {
    "ragToText": "content_field",
    "ragToBinaryAnswer": "content_field",
    "ragToScore": "content_field",
    "searchVectorDatabase": "query_field",
}


def question_notes(composer: Composer) -> str:
    """Where each search step takes its question from. The parameter's name
    (``content_field``) reads like a field of the stored documents, and a
    model that takes it for one searches with an empty or made-up field."""
    found = []
    for step in composer.steps():
        param = QUESTION_FIELDS.get(step["name"])
        field = _unquoted(step["params"].get(param)) if param else ""
        if field and field != "_":
            found.append(
                f"{step['id']} ({step['name']}) takes the question from the "
                f"field {field!r} of each item it receives ({param}=): that "
                "field must hold the user's question. It is not a field of "
                "the stored documents"
            )
    return " Note: " + " | ".join(found) + "." if found else ""


def typed_input_notes(composer: Composer) -> str:
    """A workflow that starts with ``prompt`` waits for the user to type,
    and keeps asking: right when they asked for that, a mistake when they
    gave the text to use."""
    waiting = [s["id"] for s in composer.steps() if s["name"] == "prompt"]
    if not waiting:
        return ""
    return (
        f" Will wait when run: {', '.join(waiting)} (prompt) waits for typed "
        "input and keeps asking for more, so the run does not end by itself. "
        "Keep it only if the user asked to type the text in; when they gave "
        'the text (a question, a topic), replace it with echo[data="..."] now.'
    )


#: The settings a model parameter falls back to: (kind, what it names).
MODEL_SETTINGS = {
    TALKPIPE_MODEL_NAME: ("chat", "model"),
    TALKPIPE_SOURCE: ("chat", "source"),
    TALKPIPE_EMBEDDING_MODEL_NAME: ("embedding", "model"),
    TALKPIPE_EMBEDDING_MODEL_SOURCE: ("embedding", "source"),
}
#: Model parameters that do not say which setting they fall back to.
UNMARKED_MODELS = {
    ("makeVectorDatabase", "embedding_model"): TALKPIPE_EMBEDDING_MODEL_NAME,
    ("makeVectorDatabase", "embedding_source"): TALKPIPE_EMBEDDING_MODEL_SOURCE,
}


def model_warnings(composer: Composer, own: tuple[str, str] | None = None) -> str:
    """What compiling does not see either: a step that leaves its model or
    source out when no default is configured for it to fall back to. The
    agent is told with the edit, because it does not always ask for the
    defaults first. ``own`` is the (source, model) the agent runs on."""
    found = []
    kinds = set()
    for step in composer.steps():
        component = composer.component(step["name"], step["kind"])
        if component is None:
            continue
        lacking: dict[str, list[str]] = {}
        for param in component.params:
            setting = param.configured_by or UNMARKED_MODELS.get(
                (step["name"], param.name)
            )
            if setting not in MODEL_SETTINGS or _configured(setting):
                continue
            # a component with a default of its own runs without the setting
            if getattr(param, "configured_default", ""):
                continue
            if not str(step["params"].get(param.name) or "").strip():
                kind, what = MODEL_SETTINGS[setting]
                lacking.setdefault(kind, []).append(f"{what} ({param.name}=)")
        for kind, missing in lacking.items():
            kinds.add(kind)
            found.append(
                f"{step['id']} ({step['name']}) has no "
                + " and no ".join(missing)
                + f", and no default {kind} model is set for it to fall back to"
            )
    if not found:
        return ""
    how = []
    for kind in sorted(kinds):
        listed = "completion" if kind == "chat" else kind
        said = f'For a {kind} model call list_models(kind="{listed}") and pick one'
        if kind == "chat" and own and all(own):
            said += f": this chat runs on {own[1]} (source {own[0]}), which works"
        how.append(said + ".")
    return (
        " Will fail when run: "
        + " | ".join(found)
        + ". Set both on each of these steps. "
        + " ".join(how)
    )


def still_read(composer: Composer, step_id: str, before: Any) -> str:
    """Which other steps still name the field a step stored its result in,
    once its ``set_as`` has changed: they now read a field nobody sets."""
    now = composer.step(step_id)["params"].get("set_as")
    if not before or before == now or not isinstance(before, str):
        return ""
    word = re.compile(rf"(?<![\w.]){re.escape(before)}(?![\w])")
    readers = [
        f"{step['id']} ({step['name']}: "
        + ", ".join(
            f"{k}={v!r}" for k, v in step["params"].items() if word.search(str(v))
        )
        + ")"
        for step in composer.steps()
        if step["id"] != step_id
        and any(word.search(str(v)) for v in step["params"].values())
    ]
    if not readers:
        return ""
    return (
        f" The result is now in {now!r}, no longer in {before!r}, which these "
        f"steps still name: {'; '.join(readers)}. Change them too."
    )


#: The heading of a component that declares no category.
OTHER = "Other"


def heading_of(component: Any) -> str:
    """The heading of the Composer's component list that ``component`` is
    under: its declared category's, or ``OTHER``."""
    return CATEGORIES.get(getattr(component, "category", ""), OTHER)


def _under_headings(entries: Any) -> list[str]:
    """``(heading, text)`` pairs as one indented line per heading, in the
    component list's order, the undeclared last."""
    order = [*CATEGORIES.values(), OTHER]
    return [
        f"  {heading}: " + ", ".join(text for h, text in entries if h == heading)
        for heading in order
        if any(h == heading for h, _ in entries)
    ]


def _line(component: Any) -> str:
    """A component as ``find_components`` lists it."""
    heading = heading_of(component)
    return f"{component.name} ({component.kind}): {component.summary}" + (
        f" [{heading}]" if heading != OTHER else ""
    )


def search_components(components: Any, query: str = "", kind: str = "") -> str:
    """The sources and segments among ``components`` that ``query`` finds,
    one per line and best first, as ``find_components`` returns them.

    A word counts most in a component's name, then in its summary, its
    title and the words it declares it is found by, then in its
    documentation and parameters; a word of the same ``SYNONYMS`` group
    counts less. Components that have the words only in their documentation
    come last, ``MAX_DOC_ONLY`` of them at most. With ``kind``, the best of
    the other kind are named in a last line, so that a search for a segment
    does not hide the source that does the job. Each result names its
    heading in the component list; there is no search within one heading,
    because an agent that guesses the heading wrong then finds nothing."""
    offered = [c for c in components if c.kind in ("source", "segment")]
    words = query.lower().split()
    if not words:
        declared = any(heading_of(c) != OTHER for c in offered)
        return "\n".join(
            "\n".join(
                [f"{k}s:", *_under_headings([(heading_of(c), c.name) for c in mine])]
            )
            if declared
            else f"{k}s: " + ", ".join(c.name for c in mine)
            for k in ("source", "segment")
            if (not kind or k == kind) and (mine := [c for c in offered if c.kind == k])
        )
    scored = []
    for position, c in enumerate(offered):
        doc = " ".join(
            [c.doc, *(f"{p.name} {p.description or ''}" for p in c.params)]
        ).lower()
        # what it declares it is for reads as its summary does
        summary = " ".join(
            [c.summary, getattr(c, "title", ""), getattr(c, "words", "")]
        ).lower()
        found = [_word_score(w, c.name.lower(), summary, doc) for w in words]
        score = sum(worth for worth, _ in found)
        if score:
            scored.append((-score, position, any(d for _, d in found), c))
    scored.sort(key=lambda entry: entry[:2])
    mine = [e for e in scored if not kind or e[3].kind == kind]
    direct = [c for _, _, in_name, c in mine if in_name]
    by_doc = [c for _, _, in_name, c in mine if not in_name]
    listed = [
        _line(c) for c in (direct[:MAX_LISTED] + by_doc[:MAX_DOC_ONLY])[:MAX_LISTED]
    ]
    more = len(direct) + len(by_doc) - len(listed)
    if more > 0:
        listed.append(f"... and {more} more: narrow the query")
    others = [c.name for _, _, _, c in scored if kind and c.kind != kind][:5]
    if others:
        other = "source" if kind == "segment" else "segment"
        listed.append(f"Also, of kind {other}: {', '.join(others)}")
    return "\n".join(listed) or (
        "No component matches; try other words, or lambda for a Python expression."
    )


def workflow_tools(
    composer: Composer,
    on_ui: Callable[[Callable[[], str]], str],
    chat_model: Callable[[], tuple[str, str]] | None = None,
    runs: RunRecord | None = None,
    read_items: Callable[[], bool] | None = None,
) -> list[Any]:
    """The tools the agent reads and edits the workflow with; none of them
    runs it. ``chat_model`` gives the (source, model) the agent itself runs on, which
    ``get_default_models`` names when no chat default is set. ``runs``
    is told of each change. ``read_items`` says whether the user lets the
    agent read the items of their last run (their data, sent to the
    model); without it, ``get_items`` refuses. Each tool that touches
    the workflow does so on the Qt thread through ``on_ui``."""

    def built(said: str) -> str:
        """``said``, whether the workflow builds, and what to do next."""
        report = build_report(composer.script())
        if runs is not None:
            runs.edited = True
            runs.state = "changed"
        return (
            said
            + " "
            + report
            + field_warnings(composer)
            + index_warnings(composer)
            + table_warnings(composer)
            + question_notes(composer)
            + typed_input_notes(composer)
            + model_warnings(composer, chat_model() if chat_model else None)
            + shared_conversations(composer)
        )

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
        emits, its problems), the selected step, all problems, and the
        names of the user's own steps (My steps), which add_step adds like
        any other."""

        def read() -> str:
            return json.dumps(
                {
                    "script": composer.script(),
                    "steps": composer.steps(),
                    "selected": composer.selected(),
                    "problems": composer.problems(),
                    "my_steps": composer.my_steps(),
                },
                indent=1,
                default=str,
            )

        return on_ui(read)

    @tool
    def find_components(query: str = "", kind: str = "") -> str:
        """Sources and segments that can be added. With a query, one per
        line as "name (kind): summary [heading]", best matches first;
        without one, every name under the headings of the component list.
        The words are looked for in each component's name, summary,
        documentation and parameters and in the words it is known by, and
        words that mean the same here (ask and prompt, size and info, folder
        and directory) find each other, so describe what the step should do.

        Args:
            query: Words for what the component does; empty lists all.
            kind: "source" or "segment" to list only those; empty for both.
        """
        return on_ui(lambda: search_components(composer.components(), query, kind))

    @tool
    def describe_component(name: str, kind: str = "segment", after: str = "") -> str:
        """A component's documentation and parameters, what it is for, what
        it requires of the items it receives and what it emits. With
        ``after``, also how it would fit after that step: whether it does,
        the parameters that make it fit, and what to change if it does not.

        Args:
            name: The component's ChatterLang name.
            kind: "segment" or "source".
            after: The id of the step a segment would follow, such as
                "n3"; empty to leave the fit out.
        """

        def read() -> str:
            c = composer.component(name, kind)
            if c is None:
                raise WorkflowError(f"There is no {kind} called {name!r}.")
            fit: dict[str, Any] = {}
            if after and kind == "segment":
                composer.step(after)  # raises for an unknown step
                found = composer.fits_after(after).get(name)
                fit["fits_after"] = (
                    {k: v for k, v in found.items() if k != "specific" and v != ""}
                    if found
                    else "talkpipe cannot say"
                )
            interacts = getattr(c, "interacts", "")
            return json.dumps(
                {
                    "name": c.name,
                    "kind": c.kind,
                    "title": getattr(c, "title", ""),
                    "category": heading_of(c),
                    **({"interacts": f"{interacts} the user"} if interacts else {}),
                    **fit,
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
        """What can follow a step, as talkpipe works it out from the types
        the step emits. In this order: the step and what it emits; the
        segments that fit after a change, with the change to make (which
        of them suit depends on what the items are: text that is a file
        name wants a reader, after the cast its note names); the segments
        that ask for this kind of item, each with what it does, the
        parameters that make it fit and what it would emit; and those that
        take any item, by name under the headings of the component list.
        Use it to choose the next step and to answer what the user could do
        next.

        Args:
            step_id: The step's id, such as "n3".
        """

        def read() -> str:
            step = composer.step(step_id)  # raises for an unknown step
            emitted = step.get("emits")
            params = json.dumps(step.get("params") or {}, default=str)
            shown = f"{step['name']}[{params[1:-1][:MAX_PARAMS_SHOWN]}]"
            segments = {c.name: c for c in composer.components() if c.kind == "segment"}
            fits = sorted(composer.fits_after(step_id).items())

            def setting(fit: dict[str, Any]) -> str:
                return f"with {json.dumps(fit['params'])}" if fit["params"] else ""

            def made_for(name: str, fit: dict[str, Any]) -> str:
                emits = fit["emits"] if fit["emits"] not in ("", "unknown") else ""
                said = [
                    getattr(segments.get(name), "title", ""),
                    setting(fit),
                    f"emits {emits}" if emits else "",
                ]
                return f"    {name}: " + "; ".join(s for s in said if s)

            def named(name: str, fit: dict[str, Any]) -> tuple[str, str]:
                return heading_of(segments.get(name)), name + (
                    f" ({setting(fit)})" if fit["params"] else ""
                )

            # Every fit is listed: a cut-off alphabetical list hid print.
            yes = [(n, f) for n, f in fits if f["status"] == "yes"]
            # a talkpipe that does not say which ask for these items gets one list
            told = any("specific" in f for _, f in yes)
            lines = [
                f"{step_id} is {shown}" + (f" and emits {emitted}." if emitted else ".")
            ]
            possible = [(n, f) for n, f in fits if f["status"] == "possible"]
            if possible:
                # first: what the items are decides these, and a model
                # that reads only the first group then reads the data too
                lines.append(
                    "If the items are what these need (a change makes them fit):"
                )
                # talkpipe's note starts with the segment's name; segments
                # with the same note (a dozen readers of a path) share a line
                changes: dict[str, list[str]] = {}
                for n, f in possible:
                    note = f["note"].removeprefix(f"{n} ")
                    said = "; ".join(s for s in (setting(f), note) if s)
                    changes.setdefault(said, []).append(n)
                lines += [f"  {', '.join(ns)}: {said}" for said, ns in changes.items()]
            wanted = [(n, f) for n, f in yes if f.get("specific")]
            if wanted:
                lines.append("Ask for this kind of item:")
                for heading in [*CATEGORIES.values(), OTHER]:
                    under = [
                        made_for(n, f)
                        for n, f in wanted
                        if heading_of(segments.get(n)) == heading
                    ]
                    lines += [f"  {heading}", *under] if under else []
            rest = [named(n, f) for n, f in yes if not f.get("specific")]
            if rest:
                lines.append("Take any item:" if told else "Fit as they are:")
                lines += _under_headings(rest)
            if not (yes or possible):
                return "talkpipe cannot say what fits there."
            return "\n".join(lines)

        return on_ui(read)

    @tool
    def set_script(script: str) -> str:
        """Replace the whole workflow with a ChatterLang script. Nothing
        changes when the script does not parse.

        Args:
            script: The complete ChatterLang script.
        """

        def edit() -> str:
            # in one change, so that one Undo brings the old workflow back;
            # a script that fails changes nothing
            composer.import_script(script, replace=True)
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
            before = composer.step(step_id)["params"].get("set_as")
            composer.set_params(step_id, params)
            return (
                f"Set on {step_id}."
                + problems_of(step_id)
                + still_read(composer, step_id, before)
            )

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
        """What the user's last run of the workflow printed (its end, after
        the error lines of a long output)."""
        return on_ui(lambda: run_excerpt(composer.output()) or "Nothing has run yet.")

    @tool
    def get_items(step_id: str, limit: int = 5) -> str:
        """What a step passed on in the user's last run: how many items, the
        first few (each as its fields), the error that stopped it, what it
        warned about, and whether the workflow has changed since. Use it to
        see the fields a step really emits before using them further on.
        Only when the user allows it in Agent settings: the items are their
        data.

        Args:
            step_id: The step's id, such as "n3".
            limit: How many items to show, at most 10.
        """

        def read() -> str:
            # asked here, on the Qt thread, where the setting's box lives
            if read_items is None or not read_items():
                if runs is not None:
                    runs.note(ITEMS_NOT_READ_NOTE)
                return (
                    "Refused: the user has not let you read the items of their "
                    "runs (Agent settings: Let the agent read the items of the "
                    "last run). Tell them so, and that ticking it lets you look. "
                    "Do not state or guess any value of an item: you have not "
                    "seen one. You may say what get_workflow says each step emits."
                )
            seen = composer.items(step_id, max(1, min(limit, MAX_ITEMS)))
            if seen is None:
                return f"{step_id} has not run yet: the user runs the workflow."
            return json.dumps(seen, indent=1, default=str)

        return on_ui(read)

    @tool
    def how_to_write_a_step(wanted: str, after: str = "", name: str = "") -> str:
        """How to write a step of your own when no component does what is
        needed: the form of the Python file, its rules, and the fields of
        the items the step will receive. Write the file to the letter of
        this, then give it to keep_my_step.

        Args:
            wanted: What the step should do, in a sentence.
            after: The id of the step it will follow, if any (its fields
                are then included).
            name: The name the user asked for, if they gave one (letters,
                digits and underscores); empty to have one made from wanted.
        """

        def read() -> str:
            form = composer.step_request(wanted, after or None)
            return named_as(form, name)

        return on_ui(read)

    @tool
    def keep_my_step(code: str) -> str:
        """Add a step you wrote, as how_to_write_a_step describes, to the
        user's own steps (My steps). The user is shown the code and decides;
        once kept, add it to the workflow with add_step like any component.

        Args:
            code: The step's Python file (text around it is left out).
        """

        def keep() -> str:
            try:
                name = composer.add_my_step(code, STEP_AUTHOR)
            except WorkflowError as e:
                if runs is not None:
                    runs.note(f"*The step was not added to My steps: {e}*")
                return (
                    f"Not kept: {e} There is no such step now: do not add it "
                    "to the workflow, and tell the user it was not kept."
                )
            return (
                f"Kept as {name}: that is its name in a workflow, and the one "
                "to tell the user. Put it in with add_step."
                + (ON_FIELDS if "set_as" in code else "")
            )

        return on_ui(keep)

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

    def lacking(recipe: dict[str, Any]) -> str:
        """A note on the components of ``recipe`` that this install lacks."""
        if not recipe["missing"]:
            return ""
        names = ", ".join(recipe["missing"])
        return f" (Not usable as it is: this install has no {names}.)"

    @tool
    def list_recipes() -> str:
        """The Composer's recipes, built in and added by plugins and
        packages, one per line as "name: what it does".
        Each is a working ChatterLang workflow to start from; get_recipe
        gives its script."""
        return on_ui(
            lambda: (
                "\n".join(
                    f"{r['name']}: {r['summary']}{lacking(r)}"
                    for r in composer.recipes()
                )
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
            for recipe in composer.recipes():
                if recipe["name"].lower() == wanted:
                    return f"{recipe['summary']}{lacking(recipe)}\n\n{recipe['script']}"
            return f"There is no recipe called {name!r}; list_recipes gives the names."

        return on_ui(read)

    return [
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
        get_items,
        how_to_write_a_step,
        keep_my_step,
    ]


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
        f" Will mix the items: llmPrompt {', '.join(shared)} keeps one "
        "conversation across all its items, so each answer also sees the "
        "earlier items (the second file's summary then covers the first file "
        "too). Set multi_turn=False on it now, before you answer; leave it "
        "only if the user asked for one conversation that runs across the "
        "items."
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
        return (
            "It builds: every step can be created. That is all it shows: "
            "whether the steps work on the items only a run shows."
        )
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
        self.read_items = QCheckBox("Let the agent read the items of the last run")
        self.read_items.setToolTip(
            "Off: the agent sees the workflow and what each step declares, not "
            "your data. On: it can read the first items each step passed on in "
            "your last run, which sends them to the model"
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
        form.addRow(self.summarizing)
        form.addRow(self.read_items)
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
        self.read_items.toggled.connect(self._save)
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
        self.read_items.setChecked(str(self._value("read_items", "false")) == "true")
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
        store.setValue("read_items", "true" if self.read_items.isChecked() else "false")
        store.setValue("instructions", self.instructions.toPlainText().strip())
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
        self.read_items.setChecked(False)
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
            window = ((parse_model_params(params) if params else None) or {}).get(
                "num_ctx"
            )
            if (
                options["summarizing"]
                and isinstance(window, int)
                and window < MIN_SUMMARIZING_WINDOW
            ):
                raise ValueError(
                    f"num_ctx {window} is too small to summarize in: the "
                    "pane's tools and instructions fill most of it, so the "
                    "agent would lose what its tools just told it and call "
                    f"them again and again. Use {MIN_SUMMARIZING_WINDOW} or "
                    "more, or untick Summarize."
                )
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
        #: Whether this chat's agent has been given the list of recipes.
        self._recipes_told = False
        #: The dock the pane is in, once the plugin has added it.
        self.dock: Any = None
        #: The options the current chat was made with.
        self._chat_options: dict[str, Any] = {}
        #: Each conversation's number: a late answer to an earlier one is dropped.
        self.conversation = 0
        self.busy = False
        #: (role, text): role is "user", "agent", "step", "run" or "error".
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
        composer.run_started.connect(self._on_run_started)
        composer.run_finished.connect(self._on_run_finished)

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
        self.run_button = QPushButton("Send run to agent")
        self.run_button.setToolTip(
            "Give the agent the failed run's errors and output, and ask it to fix them"
        )
        self.run_button.clicked.connect(self.send_run)
        self.run_button.hide()
        self.status = QLabel()

        header = QHBoxLayout()
        header.addWidget(self.model_label, 1)
        header.addWidget(self.settings_button)
        buttons = QHBoxLayout()
        buttons.addWidget(self.status, 1)
        buttons.addWidget(self.run_button)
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

    def context_notes(self) -> str:
        """What the agent is told before each message, in brackets: the
        things it would otherwise have to think of asking for, and does
        not. The selected step; the user's own steps; that it may read the
        items of the last run, while the user allows it; and, with the
        first message of a chat, the recipes it can start from."""
        notes = []
        selected = self.composer.selected()
        if selected:
            name = self.composer.step(selected)["name"]
            notes.append(f"The selected step is {selected}, {name}.")
        mine = self.composer.my_steps()
        if mine:
            notes.append(
                "The user's own steps (My steps), added with add_step like any "
                f"component: {', '.join(mine)}."
            )
        if self.agent_settings.read_items.isChecked():
            notes.append(
                "The user lets you read the items of their last run: get_items works."
            )
        if not self._recipes_told:
            self._recipes_told = True
            recipes = [r for r in self.composer.recipes() if not r["missing"]]
            if recipes:
                notes.append(
                    "The Composer's recipes. Check this list before you build "
                    "anything: when one does what the user asks, or nearly, "
                    "read it with get_recipe and adapt it; do not work out "
                    "from components what a recipe already does:\n"
                    + "\n".join(f"- {r['name']}: {r['summary']}" for r in recipes)
                )
        return "".join(f"({note})\n\n" for note in notes)

    def new_chat(self) -> None:
        """Forget the conversation; an answer still on its way is dropped."""
        self.conversation += 1
        self.chat = None
        self._recipes_told = False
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
                lambda: (
                    options.get("source") or _configured(TALKPIPE_SOURCE),
                    options.get("model") or _configured(TALKPIPE_MODEL_NAME),
                ),
                self.runs,
                read_items=self.agent_settings.read_items.isChecked,
            ),
            progress=lambda line: self._progress.emit(conversation, line),
            **options,
        )

    # -- the user's runs ---------------------------------------------------

    def _on_run_started(self, mode: str) -> None:
        if mode == "run":
            self.runs.script = self.composer.script()
            self.runs.report = ""  # the run before this one no longer matters
            self.run_button.hide()

    def _on_run_finished(self, mode: str, exit_code: int) -> None:
        """A run the user started ended: keep its result for the agent, and
        when it failed say so in the chat and offer to send it."""
        if mode != "run":
            return
        runner = getattr(getattr(self.composer, "window", None), "runner", None)
        if getattr(runner, "stopped", False):
            return  # the user stopped it: its exit code is not a failure
        output = self.composer.output()
        self.runs.ran(output, exit_code, self.composer.script() != self.runs.script)
        if self.runs.failed:
            said = first_error(output) or f"exit code {exit_code}"
            self.transcript.append(("run", said))
            self.run_button.show()
            self._render()

    def write_step(self, request: str) -> None:
        """*Send to Agent* in the Composer's *Ask your AI assistant for a
        step*: the request goes to the agent as a message, and the agent
        keeps the step it writes with ``keep_my_step``, which shows the user
        the code first."""
        if self.dock is not None:
            self.dock.raise_()  # the pane may be a tab behind another
        if self.busy:
            said = "The agent is still working: send the request again when it has answered."
            self.transcript.append(("error", said))
            self._render()
            return
        self.send(WRITE_STEP + request)

    def send_run(self) -> None:
        """Send the failed run to the agent, asking it to fix what it shows."""
        self.send(FIX_RUN)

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
        if text is None:
            self.input.clear()
        self.transcript.append(("user", message))
        message = f"{self.context_notes()}{message}"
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
        # what the user's last run printed goes with the message, once
        report, told_of_failure = self.runs.take_report()
        self.run_button.hide()
        if report:
            message = f"{report}\n\n{message}"
        self._set_busy(True)
        self._render()
        conversation = self.conversation
        runs = self.runs
        runs.begin()

        def work() -> None:
            try:
                answer = chat.ask(message)
                # an edit that left something wrong: ask once, not for ever
                left = (
                    self.on_ui(lambda: left_wrong(self.composer)) if runs.edited else ""
                )
                if left and conversation == self.conversation:
                    answer = chat.ask(LEFT_WRONG.format(left=left))
                answer = noted_answer(answer, runs, told_of_failure)
            except Exception as e:  # the model failed: say so in the pane
                self._failed.emit(conversation, f"{type(e).__name__}: {e}")
            else:
                self._answered.emit(conversation, answer)

        threading.Thread(target=work, name="composer-agent", daemon=True).start()

    def _on_answer(self, conversation: int, answer: str) -> None:
        if conversation == self.conversation:
            self.transcript.append(("agent", said_here(answer)))
            self._set_busy(False)
            self._render()

    def _on_failure(self, conversation: int, error: str) -> None:
        if conversation == self.conversation:
            self.transcript.append(("error", error))
            self._set_busy(False)
            self._render()

    def _on_progress(self, conversation: int, line: str) -> None:
        if conversation == self.conversation:
            if line.startswith("agent: stopped at"):
                self.runs.stopped = True
            self.transcript.append(("step", in_pane_words(line)))
            self._render()

    def _set_busy(self, busy: bool) -> None:
        self.busy = busy
        self.send_button.setEnabled(not busy)
        self.status.setText("Working…" if busy else "")

    def _render(self) -> None:
        parts = []
        for role, text in self.transcript:
            if role == "user":
                parts.append("**You:** " + as_text(text))
            elif role == "agent":
                parts.append(text)
            elif role == "step":
                parts.append(f"*{as_text(text)}*")
            elif role == "run":
                parts.append(
                    f"**The run failed:** `{text}`. *Send run to agent* gives "
                    "the agent the run's output and asks it to fix it."
                )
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


#: The ``talkpipe.composer.recipes`` entry point: this package's recipes,
#: listed in the Recipes tab after the built-in ones (and read by the
#: Agent pane's ``list_recipes``, so the agent adapts them too).
RECIPES: tuple[Recipe, ...] = tuple(Recipe(*recipe) for recipe in AGENT_RECIPES)


def plugin(composer: Composer) -> AgentPane:
    """The ``talkpipe.composer.plugins`` entry point: add the Agent pane."""
    pane = AgentPane(composer)
    pane.dock = composer.add_pane(TITLE, pane)  # beside Selected step, not in front
    # Send to Agent, in the Composer's Ask your AI assistant for a step
    composer.add_assistant(TITLE, pane.write_step)
    return pane


__all__ = [
    "RECIPES",
    "AgentPane",
    "AgentSettings",
    "plugin",
    "system_prompt",
    "workflow_tools",
]
