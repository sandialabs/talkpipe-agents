"""The Agent pane: a chat in talkpipe's ChatterLang Composer that builds
and changes the workflow on the canvas.

talkpipe's Composer (``chatterlang_composer``, talkpipe 1.5 and later)
loads this module through the ``talkpipe.composer.plugins`` entry point;
install ``talkpipe-agents[composer]`` and it appears as a column to the
right of the Selected step panel. Each message goes to an
:class:`~talkpipe_agents.AgentChat` whose tools read the workflow, look
up components and edit the canvas through the Composer's plugin API
(:class:`talkpipe.app.composer.api.Composer`), so every change is
checked, drawn and undoable like one made by hand. The agent does not
run the workflow; the user presses Run.

The model is chosen in the pane (empty fields mean talkpipe's configured
``default_model_source`` / ``default_model_name``) and remembered.

Nothing here runs outside the Composer: the module imports Qt.
"""

from __future__ import annotations

import json
import threading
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
from talkpipe.app.composer.api import Composer, WorkflowError
from talkpipe.util.config import get_config
from talkpipe.util.constants import TALKPIPE_MODEL_NAME, TALKPIPE_SOURCE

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

#: What the chat shows before the first message.
INTRO = (
    '*Ask for a workflow ("read the PDFs in a folder and summarize each") '
    "or for a change to the one on the canvas. Every change the agent makes "
    "can be undone.*"
)

SYSTEM_PROMPT = """You help the user build and change a talkpipe workflow in the ChatterLang Composer. A workflow is a ChatterLang script, drawn as steps (sources and segments) linked on a canvas; the user sees every change you make at once and can undo it.

How to work:
- Look before you change: call get_workflow to see the steps, their ids, parameters, what each receives and emits, and the problems the Composer found.
- Use only components that exist. Find them with find_components and read describe_component before using one; never invent a component or a parameter name. fits_after lists the segments that can follow a step.
- When no component does a small transformation, lambda[expression="..."] applies a Python expression to each item (the item is called item), e.g. lambda[expression="item.upper()"].
- For a new workflow or a large rewrite, write the whole ChatterLang script with set_script (add_script adds pipelines beside what is there). For small changes, edit the steps: add_step, set_params, remove_step, link, unlink.
- After changing the workflow, call get_workflow again and fix every problem it lists before you answer.
- Leave a parameter out to keep its default; model and source parameters fall back to the user's configuration, so leave them out unless the user names a model.
- Do not run the workflow: the user runs it with the Run button. get_output shows what the last run printed, to help with a failure.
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


def workflow_tools(
    composer: Composer, on_ui: Callable[[Callable[[], str]], str]
) -> list[Any]:
    """The tools the agent reads and edits the workflow with. Each runs its
    work on the Qt thread through ``on_ui``."""

    def problems_of(step_id: str) -> str:
        found = composer.step(step_id)["problems"]
        return " Problems: " + "; ".join(found) if found else ""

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
                return _after_edit(composer, "The workflow is now that script.")
            composer.clear()
            try:
                composer.import_script(script)
            except WorkflowError:
                composer.undo()  # back to the workflow as it was
                raise
            return _after_edit(composer, "The workflow is now that script.")

        return on_ui(edit)

    @tool
    def add_script(script: str) -> str:
        """Add the pipelines of a ChatterLang script below the workflow.

        Args:
            script: One or more ChatterLang pipelines.
        """

        def edit() -> str:
            composer.import_script(script)
            return _after_edit(composer, "Added.")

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
            return _after_edit(composer, f"Removed {step_id}.")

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
            return f"Unlinked {upstream} from {downstream}."

        return on_ui(edit)

    @tool
    def get_output() -> str:
        """What the last run of the workflow printed (its end)."""
        return on_ui(lambda: composer.output()[-MAX_OUTPUT:] or "Nothing has run yet.")

    return [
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
        get_output,
    ]


def _after_edit(composer: Composer, said: str) -> str:
    """What an edit tells the agent: ``said``, and the problems now."""
    found = composer.problems()
    return said + (" Problems: " + "; ".join(found) if found else " No problems.")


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
            tools=workflow_tools(self.composer, on_ui),
            progress=lambda line: self._progress.emit(conversation, line),
            **options,
        )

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
            chat = self._chat_for_next_message()
        except Exception as e:  # no model configured, a missing extra, ...
            self.transcript.append(("error", f"{type(e).__name__}: {e}"))
            self._render()
            return
        self._set_busy(True)
        self._render()
        conversation = self.conversation

        def work() -> None:
            try:
                answer = chat.ask(message)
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
    composer.add_pane(TITLE, pane, area="column")
    return pane


__all__ = ["AgentPane", "AgentSettings", "plugin", "system_prompt", "workflow_tools"]
