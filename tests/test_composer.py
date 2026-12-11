"""The Agent pane of talkpipe's ChatterLang Composer, driven by the
scripted model: the real tools edit a real (offscreen) Composer window.
Skipped without the composer extra (talkpipe 1.5 and PySide6)."""

import os
import tempfile
import threading
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
pytest.importorskip("talkpipe.app.composer.api")

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication
from talkpipe.app.composer import plugins
from talkpipe.app.composer.ui.main_window import MainWindow

from talkpipe_agents import composer as agent_pane

SCRIPT = 'INPUT FROM echo[data="a,b"] | print'


@pytest.fixture(scope="session")
def app():
    # the pane's remembered model goes to a scratch directory
    QSettings.setPath(
        QSettings.Format.IniFormat,
        QSettings.Scope.UserScope,
        tempfile.mkdtemp(prefix="talkpipe-agents-composer-tests-"),
    )
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(app, monkeypatch):
    # plugins installed beside this package (this one included) stay out
    monkeypatch.setenv(plugins.DISABLE_VARIABLE, "1")
    w = MainWindow()
    w.confirm_discard = False
    yield w
    w.close()
    w.deleteLater()


@pytest.fixture
def pane(window):
    pane = agent_pane.plugin(window.composer)
    pane.source.setCurrentText("scripted")
    pane.model.setText("any")
    return pane


def wait(pane, timeout=10.0):
    """Let the agent's thread finish, serving its calls to the Qt thread."""
    deadline = time.monotonic() + timeout
    while pane.busy:
        assert time.monotonic() < deadline, "the agent did not answer"
        QApplication.processEvents()
        time.sleep(0.005)
    QApplication.processEvents()


def tools(window):
    return {
        t.tool_name: t
        for t in agent_pane.workflow_tools(window.composer, lambda f: f())
    }


def test_the_plugin_adds_the_agent_pane_in_a_column(window):
    pane = agent_pane.plugin(window.composer)
    [dock] = window.composer.panes()
    assert dock.windowTitle() == "Agent"
    assert dock.widget() is pane
    assert dock.property("area") == "column"


def test_the_agent_writes_a_workflow(window, pane, scripted_model):
    scripted_model.call("set_script", script=SCRIPT).say("I made it.")
    pane.send("Echo two letters and print them.")
    wait(pane)
    assert window.composer.script().strip().startswith('INPUT FROM echo[data="a,b"]')
    assert scripted_model.tool_results[0][:2] == ("set_script", "success")
    assert "No problems." in scripted_model.tool_results[0].text
    assert pane.transcript[0] == ("user", "Echo two letters and print them.")
    assert pane.transcript[-1] == ("agent", "I made it.")
    assert any(
        role == "step" and "set_script" in text for role, text in pane.transcript
    )
    assert "I made it." in pane.view.toPlainText()
    assert not scripted_model.remaining


def test_the_agent_edits_steps_and_the_user_can_undo(window, pane, scripted_model):
    window.composer.import_script(SCRIPT)
    source, printer = (s["id"] for s in window.composer.steps())
    scripted_model.call("remove_step", step_id=printer)
    scripted_model.call("add_step", name="toList", after=source)
    scripted_model.say("Done.")
    pane.send("Collect them in a list.")
    wait(pane)
    assert [s["name"] for s in window.composer.steps()] == ["echo", "toList"]
    assert [r.status for r in scripted_model.tool_results] == ["success", "success"]
    window.composer.undo()
    window.composer.undo()
    assert [s["name"] for s in window.composer.steps()] == ["echo", "print"]


def test_the_selected_step_goes_with_the_message(window, pane, scripted_model):
    window.composer.import_script(SCRIPT)
    first = window.composer.steps()[0]["id"]
    window.composer.select(first)
    scripted_model.say("That is the echo step.")
    pane.send("What is this?")
    wait(pane)
    [sent] = scripted_model.prompts[0]
    assert f"(The selected step is {first}, echo.)" in sent["content"][0]["text"]


@pytest.mark.filterwarnings("ignore::talkpipe_agents.testing.ScriptedToolErrorWarning")
def test_a_script_that_does_not_parse_changes_nothing(window, pane, scripted_model):
    window.composer.import_script(SCRIPT)
    before = window.composer.script()
    scripted_model.call("set_script", script="INPUT FROM | | nonsense[").say("Sorry.")
    pane.send("Break it.")
    wait(pane)
    assert window.composer.script() == before
    assert scripted_model.tool_results[0].status == "error"


def test_reading_tools_describe_the_workflow_and_the_components(window):
    window.composer.import_script(SCRIPT)
    found = tools(window)
    workflow = found["get_workflow"]()
    assert '"name": "echo"' in workflow
    assert '"script":' in workflow
    listed = found["find_components"](query="echo", kind="source")
    assert listed.splitlines()[0].startswith("echo (source):")
    assert "No component matches" in found["find_components"](query="zzzz-nothing")
    everything = found["find_components"]()
    assert everything.startswith("sources: ")
    assert "llmAgent" in everything
    # any of the words matches; more matching words rank higher
    ranked = found["find_components"](query="python expression zzzz").splitlines()
    assert ranked[0].startswith("lambda (segment):")
    described = found["describe_component"](name="llmAgent")
    assert '"configured_by": "default_model_name"' in described
    fits = found["fits_after"](step_id=window.composer.steps()[0]["id"])
    assert "print: yes" in fits
    assert found["get_output"]() == "Nothing has run yet."


def test_a_model_that_cannot_be_built_is_reported_in_the_pane(pane):
    pane.source.setCurrentText("nowhere")
    pane.send("Hello")
    assert not pane.busy
    role, text = pane.transcript[-1]
    assert role == "error"
    assert "unknown agent model source 'nowhere'" in text


def test_a_new_chat_drops_an_answer_still_on_its_way(pane, scripted_model):
    pane.send("First question")  # nothing scripted: the agent's turn fails
    pane.new_chat()
    assert not pane.busy
    assert pane.transcript == []
    deadline = time.monotonic() + 1
    while time.monotonic() < deadline:
        QApplication.processEvents()
        time.sleep(0.01)
    assert pane.transcript == []


def test_the_model_is_remembered(window, pane):
    pane.model.setText("remembered-model")
    again = agent_pane.AgentPane(window.composer)
    assert again.model.text() == "remembered-model"
    assert again.source.currentText() == "scripted"


@pytest.mark.filterwarnings("ignore::talkpipe_agents.testing.ScriptedToolErrorWarning")
def test_an_ended_conversation_cannot_edit_the_workflow(window, pane, scripted_model):
    pane.chat = pane.make_chat()
    tools = {t.tool_name: t for t in pane.chat.agent.tool_registry.registry.values()}
    pane.new_chat()
    with pytest.raises(RuntimeError, match="ended"):
        tools["add_script"](script=SCRIPT)
    assert window.composer.steps() == []


def test_a_closed_window_cannot_be_edited_by_a_late_agent(pane):
    pane.close()
    failures = []

    def late():
        try:
            pane.on_ui(lambda: None)
        except RuntimeError as e:
            failures.append(str(e))

    worker = threading.Thread(target=late)
    worker.start()
    worker.join(5)
    assert failures == ["the Composer window was closed"]


def test_the_instructions_teach_chatterlang():
    prompt = agent_pane.system_prompt()
    assert "INPUT FROM" in prompt
    assert "set_as" in prompt
