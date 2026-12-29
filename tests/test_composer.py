"""The Agent pane of talkpipe's ChatterLang Composer, driven by the
scripted model: the real tools edit a real (offscreen) Composer window.
Skipped without the composer extra (talkpipe 1.5 and PySide6)."""

import json
import os
import re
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
from talkpipe.app.composer import settings as composer_settings
from talkpipe.app.composer.ui.main_window import MainWindow

from talkpipe_agents import composer as agent_pane
from talkpipe_agents.recipes import AGENT_RECIPES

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
    pane.agent_settings.restore_defaults()  # what an earlier test remembered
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


def tools(window, read_items=None):
    return {
        t.tool_name: t
        for t in agent_pane.workflow_tools(
            window.composer, lambda f: f(), read_items=read_items
        )
    }


@pytest.fixture
def my_steps(tmp_path):
    """The steps the user keeps go to a folder of the test's own."""
    folder = tmp_path / "my_steps"
    composer_settings.set_my_steps_folder(folder)
    return folder


SHOUT = """Here is the step:
```python
from talkpipe.chatterlang import register_segment
from talkpipe.pipe import segment


@register_segment("shout_it")
@segment()
def shout_it(items):
    \"\"\"Shout.\"\"\"
    for item in items:
        yield str(item).upper()
```
"""


def test_the_plugin_adds_the_agent_pane_as_a_tab_that_is_not_in_front(window):
    pane = agent_pane.plugin(window.composer)
    [dock] = window.composer.panes()
    assert dock.windowTitle() == "Agent"
    assert dock.widget() is pane
    # a tab of the Selected step panel's group, where Recipes and Export are
    step = window.docks["Selected step"]
    assert dock in window.tabifiedDockWidgets(step)
    # and the tab that was in front still is
    window.show()
    QApplication.processEvents()
    assert not step.visibleRegion().isEmpty()
    assert dock.visibleRegion().isEmpty()


def test_the_agent_writes_a_step_of_its_own_that_the_user_keeps(window, my_steps):
    found = tools(window)
    request = found["how_to_write_a_step"](wanted="Shout each item")
    assert "Shout each item" in request
    assert "@register_segment" in request
    kept = found["keep_my_step"](code=SHOUT)
    assert "shout_it" in kept
    assert "add_step" in kept
    assert window.composer.my_steps() == ["shout_it"]
    assert (my_steps / "shout_it.py").exists()
    assert json.loads(found["get_workflow"]())["my_steps"] == ["shout_it"]
    # what the Composer refuses comes back for the agent to fix
    assert "does not define a step" in found["keep_my_step"](code="print('hi')")


def test_the_agent_reads_items_only_when_the_user_allows_it(window, monkeypatch):
    window.composer.import_script(SCRIPT)
    first = window.composer.steps()[0]["id"]
    seen = {
        "count": 2,
        "items": [{"value": "a"}],
        "failed": "",
        "warned": [],
        "stale": False,
    }
    monkeypatch.setattr(window.composer, "items", lambda step_id, limit=20: seen)
    refused = tools(window)["get_items"](step_id=first)
    assert "Agent settings" in refused
    assert '"a"' not in refused
    allowed = tools(window, read_items=lambda: True)["get_items"](step_id=first)
    assert '"count": 2' in allowed
    assert '"value": "a"' in allowed
    monkeypatch.setattr(window.composer, "items", lambda step_id, limit=20: None)
    assert "not run" in tools(window, read_items=lambda: True)["get_items"](
        step_id=first
    )


def test_send_to_agent_hands_a_step_request_to_the_pane(
    window, pane, scripted_model, my_steps
):
    [(name, ask)] = window.composer.assistants
    assert name == "Agent"
    scripted_model.call("keep_my_step", code=SHOUT).say("Kept shout_it.")
    ask("Write a step that shouts.")
    wait(pane)
    said = pane.transcript[0][1]
    assert said.startswith(agent_pane.WRITE_STEP)
    assert said.endswith("shouts.")
    assert window.composer.my_steps() == ["shout_it"]
    assert not scripted_model.remaining
    # busy with another message, the pane says so instead of dropping it
    pane.busy = True
    ask("Another one.")
    assert pane.transcript[-1][0] == "error"


def test_the_agent_writes_a_workflow(window, pane, scripted_model):
    scripted_model.call("set_script", script=SCRIPT).say("I made it.")
    pane.send("Echo two letters and print them.")
    wait(pane)
    assert window.composer.script().strip().startswith('INPUT FROM echo[data="a,b"]')
    assert scripted_model.tool_results[0][:2] == ("set_script", "success")
    assert "No problems." in scripted_model.tool_results[0].text
    assert pane.transcript[0] == ("user", "Echo two letters and print them.")
    # the pane says what the agent cannot: that nobody has run it yet
    assert pane.transcript[-1] == ("agent", f"I made it.\n\n{agent_pane.NOT_RUN_NOTE}")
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


def test_the_agent_is_sent_back_once_to_what_it_left_wrong(
    window, pane, scripted_model
):
    """A warning that came with an edit is sometimes answered past: the pane
    asks once more before the user sees the answer, and only once."""
    mixed = 'INPUT FROM echo[data="a,b"] | llmPrompt[model="m", source="ollama", system_prompt="Summarize."] | print'
    scripted_model.call("set_script", script=mixed)
    scripted_model.say("Done, each item is summarized on its own.")
    scripted_model.say("I left it as it was.")
    pane.send("Summarize each item.")
    wait(pane)
    # the edit, the answer, and the pane's one question about what is left
    assert len(scripted_model.prompts) == 3
    sent = scripted_model.prompts[2][-1]["content"][0]["text"]
    assert "keeps one conversation" in sent
    assert "not from the user" in sent
    assert pane.transcript[-1][1].startswith("I left it as it was.")
    # nothing left wrong: the first answer stands
    scripted_model.call(
        "set_script",
        script=mixed.replace('"Summarize."', '"Summarize.", multi_turn=False'),
    )
    scripted_model.say("Done.")
    pane.send("Again.")
    wait(pane)
    assert len(scripted_model.prompts) == 5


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
    # with no query, every name, under talkpipe's own headings
    everything = found["find_components"]().splitlines()
    assert everything[0] == "sources:"
    models = [
        line for line in everything if line.startswith("  Ask a language model: ")
    ]
    assert any("llmAgent" in line.split(": ")[1].split(", ") for line in models)
    # a result names its heading
    assert "[Fetch files and pages]" in found["find_components"](query="listFiles")
    # any of the words matches; more matching words rank higher
    ranked = found["find_components"](query="python expression zzzz").splitlines()
    assert ranked[0].startswith("lambda (segment):")
    described = found["describe_component"](name="llmAgent")
    assert '"configured_by": "default_model_name"' in described
    assert '"category": "Ask a language model"' in described
    assert '"title": "Let an agent answer, using tools"' in described
    echo = window.composer.steps()[0]["id"]
    # how it would fit after a step, in the same answer
    after = json.loads(found["describe_component"](name="readFile", after=echo))
    assert after["fits_after"]["status"] == "possible"
    fits = found["fits_after"](step_id=echo)
    # every fit is listed, however many talkpipe has (a cut hid print)
    assert re.search(r"\bprint\b", fits)
    # a segment that needs a change comes with talkpipe's note on the change
    # (segments with the same note share a line: readpdf, readtxt, ...)
    [readers] = [
        line for line in fits.splitlines() if re.match(r"  .*\breadpdf\b", line)
    ]
    assert "readtxt" in readers.split(": ")[0]
    assert 'cast[cast_type="path"]' in readers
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


@pytest.fixture
def configured(monkeypatch):
    """talkpipe's settings name a model, as Edit ▸ Settings would."""
    from talkpipe.util.config import reset_config

    monkeypatch.setenv("TALKPIPE_default_model_name", "settings-model")
    monkeypatch.setenv("TALKPIPE_default_model_source", "ollama")
    reset_config()
    yield
    reset_config()


def test_empty_fields_show_and_follow_the_settings(window, configured):
    pane = agent_pane.AgentPane(window.composer)
    pane.agent_settings.restore_defaults()
    settings = pane.agent_settings
    assert pane.model.placeholderText() == "settings-model  (from settings)"
    assert pane.source.lineEdit().placeholderText() == "ollama  (from settings)"
    assert "from your settings" in settings.note.text()
    assert "Edit ▸ Settings" in settings.note.text()
    assert pane.model_label.text() == "settings-model via ollama (from settings)"
    options = settings.options()
    assert (options["source"], options["model"]) == (None, None)
    # chosen here: said so, remembered, and the settings are one clear away
    pane.model.setText("my-model")
    assert "chosen for this pane and remembered" in settings.note.text()
    assert pane.model_label.text() == "my-model via ollama (chosen here)"
    again = agent_pane.AgentPane(window.composer)
    assert again.model.text() == "my-model"


def test_unset_settings_say_where_to_set_them(window, monkeypatch):
    from talkpipe.util.config import reset_config

    monkeypatch.delenv("TALKPIPE_default_model_name", raising=False)
    monkeypatch.delenv("TALKPIPE_default_model_source", raising=False)
    monkeypatch.setattr(agent_pane, "_configured", lambda key: "")
    reset_config()
    pane = agent_pane.AgentPane(window.composer)
    pane.agent_settings.restore_defaults()
    assert pane.model.placeholderText() == "not set"
    assert "(default_model_name)" in pane.agent_settings.note.text()
    assert pane.model_label.text() == "No model set: open Agent settings"
    # a message sent anyway is answered with where to choose one, not with
    # talkpipe's advice for scripts and environment variables
    pane.settings_button.setChecked(False)
    pane.send("print hello")
    role, text = pane.transcript[-1]
    assert role == "error"
    assert "ValueError" not in text
    assert "Agent settings" in text
    assert "Edit ▸ Settings" in text
    assert pane.settings_button.isChecked()
    assert not pane.busy


def test_the_settings_link_opens_the_composer_settings(window, pane, monkeypatch):
    opened = []
    pane.agent_settings._open_settings = lambda: opened.append(True)
    pane.agent_settings.note.linkActivated.emit("settings")
    assert opened == [True]


def test_the_parameters_reach_the_agent_and_are_remembered(
    window, pane, scripted_model
):
    settings = pane.agent_settings
    settings.temperature.setText("0.3")
    settings.model_params.setText('{"num_ctx": 32768}')
    settings.max_turns.setValue(12)
    settings.max_seconds.setValue(90)
    settings.max_total_tokens.setValue(50_000)
    settings.summarizing.setChecked(True)
    settings.instructions.setPlainText("Prefer short pipelines.")
    options = settings.options()
    assert options == {
        "source": "scripted",
        "model": "any",
        "temperature": 0.3,
        "model_params": {"num_ctx": 32768},
        "max_turns": 12,
        "max_seconds": 90.0,
        "max_total_tokens": 50_000,
        "summarizing": True,
        "instructions": "Prefer short pipelines.",
    }
    chat = pane.make_chat()
    assert chat.max_turns == 12
    assert chat.max_seconds == 90.0
    assert "Prefer short pipelines." in str(chat.agent.system_prompt)
    again = agent_pane.AgentPane(window.composer)
    assert again.agent_settings.options() == options
    settings.restore_defaults()
    assert settings.options()["max_turns"] == agent_pane.MAX_TURNS


def test_a_bad_entry_is_named_and_nothing_is_sent(pane, scripted_model):
    pane.agent_settings.model_params.setText("{not json")
    pane.send("Hello")
    role, text = pane.transcript[-1]
    assert role == "error"
    assert "model_params" in text
    # the field is named as the form labels it, with no exception type
    assert text.startswith("Model parameters: ")
    assert pane.agent_settings.error.isVisibleTo(pane.agent_settings)
    pane.agent_settings.model_params.clear()
    pane.agent_settings.temperature.setText("warm")
    with pytest.raises(ValueError, match="Temperature must be a number"):
        pane.agent_settings.options()


def test_changed_settings_carry_the_conversation_on(window, pane, scripted_model):
    scripted_model.say("First answer.").say("Second answer.")
    pane.send("One")
    wait(pane)
    first = pane.chat
    pane.agent_settings.temperature.setText("0.1")
    pane.send("Two")
    wait(pane)
    assert pane.chat is not first
    assert pane.transcript[-1] == ("agent", "Second answer.")
    # the second model call saw the first exchange
    assert scripted_model.calls == [1, 3]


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


def test_the_build_report_says_what_running_would_hit():
    assert agent_pane.build_report(SCRIPT).startswith("It builds: every step can be")
    assert "only a run shows" in agent_pane.build_report(SCRIPT)
    bad = agent_pane.build_report(
        'INPUT FROM echo[data="a"] | lambda[expression="len(filename)"]'
    )
    assert bad.startswith("It does not build.")
    assert "prohibited pattern 'file'" in bad
    assert agent_pane.build_report("") == "The workflow is empty."


def test_edits_report_whether_the_workflow_builds(window):
    found = {
        t.tool_name: t
        for t in agent_pane.workflow_tools(window.composer, lambda f: f())
    }
    said = found["set_script"](script=SCRIPT)
    assert "It builds" in said
    broken = found["add_step"](
        name="lambda",
        after=window.composer.steps()[0]["id"],
        params={"expression": "item +"},
    )
    assert "It does not build" in broken


def test_edits_note_an_llm_prompt_that_shares_one_conversation(window):
    found = {
        t.tool_name: t
        for t in agent_pane.workflow_tools(window.composer, lambda f: f())
    }
    said = found["set_script"](
        script='INPUT FROM echo[data="a,b"] | llmPrompt[system_prompt="x"] | print'
    )
    assert "keeps one conversation" in said
    # said as what goes wrong and what to do now, not as a remark
    assert "Will mix the items" in said
    assert "Set multi_turn=False on it now" in said
    said = found["set_script"](
        script='INPUT FROM echo[data="a,b"] | llmPrompt[multi_turn=False] | print'
    )
    assert "keeps one conversation" not in said


def test_the_agent_can_list_the_tools_an_agent_step_can_use(window):
    found = {
        t.tool_name: t
        for t in agent_pane.workflow_tools(window.composer, lambda f: f())
    }
    listed = found["list_agent_tools"]()
    assert "calculator: Evaluate an arithmetic expression" in listed
    assert "days_between:" in listed


def test_the_agent_sees_the_default_models(window, monkeypatch):
    monkeypatch.setattr(
        agent_pane,
        "get_config",
        lambda: {
            "default_model_name": "chatty",
            "default_model_source": "ollama",
            "default_embedding_model_name": "embeddy",
        },
    )
    said = tools(window)["get_default_models"]()
    chat, embedding = said.splitlines()
    assert chat.startswith("Default chat model: chatty (source ollama). Leave model")
    # half a default is no default: the agent is sent to the list
    assert embedding.startswith("Default embedding model: not set (only the model")
    assert 'list_models(kind="embedding")' in embedding


def test_without_a_chat_default_the_agent_is_told_its_own_model(window, monkeypatch):
    monkeypatch.setattr(agent_pane, "get_config", dict)
    found = {
        t.tool_name: t
        for t in agent_pane.workflow_tools(
            window.composer, lambda f: f(), chat_model=lambda: ("ollama", "mine")
        )
    }
    chat, embedding = found["get_default_models"]().splitlines()
    assert "not set" in chat
    assert "This chat runs on mine (source ollama)" in chat
    assert "mine" not in embedding


def test_an_edit_says_when_a_step_has_no_model_and_none_is_the_default(
    window, monkeypatch
):
    """It builds, and fails when run: the agent is told with the edit, not
    only when it thinks of asking for the defaults."""
    monkeypatch.setattr(agent_pane, "get_config", dict)
    edit = {
        t.tool_name: t
        for t in agent_pane.workflow_tools(
            window.composer, lambda f: f(), chat_model=lambda: ("ollama", "mine")
        )
    }
    start = 'INPUT FROM echo[data="q"] | '
    said = edit["set_script"](script=start + 'llmAgent[tools=["calculator"]] | print')
    assert "Will fail when run" in said
    assert "llmAgent) has no model (model=) and no source (source=)" in said
    assert 'list_models(kind="completion")' in said
    assert "mine (source ollama)" in said
    said = edit["set_script"](script=start + "llmEmbed | print")
    assert 'list_models(kind="embedding")' in said
    assert "mine" not in said
    # a step that names its model, or a default to fall back to: nothing said
    named = 'llmAgent[model="mine", source="ollama"] | print'
    assert "has no model" not in edit["set_script"](script=start + named)
    monkeypatch.setattr(
        agent_pane,
        "get_config",
        lambda: {"default_model_name": "a-chat", "default_model_source": "ollama"},
    )
    assert "has no model" not in edit["set_script"](script=start + "llmAgent | print")


def test_an_edit_says_when_an_index_does_not_store_the_text_it_embeds(window):
    """It builds and runs, and every later search finds documents with no
    text in them: the agent is told with the edit."""
    edit = {
        t.tool_name: t
        for t in agent_pane.workflow_tools(window.composer, lambda f: f())
    }
    start = (
        'INPUT FROM echo[data="notes/*.md"] | listFiles | readFile '
        '| llmEmbed[field="content", set_as="vector", model="m", source="ollama"] '
        '| addToLanceDB[path="/tmp/i", table_name="notes"'
    )
    said = edit["set_script"](script=start + ', metadata_field_list="source,title"]')
    assert "does not store the text" in said
    assert "'content'" in said
    assert "metadata_field_list" in said
    # the text is stored (also under another name), or everything is: nothing said
    for kept in (
        ', metadata_field_list="content,source"]',
        ', metadata_field_list="source, content:text"]',
        "]",
    ):
        assert "does not store the text" not in edit["set_script"](script=start + kept)
    # the text dropped before the index step, which then stores what is left
    dropped = start.replace(
        "| addToLanceDB", '| toDict[field_list="vector,source,title"] | addToLanceDB'
    )
    assert "does not store the text" in edit["set_script"](script=dropped + "]")


def test_an_edit_says_when_a_search_names_a_table_the_index_does_not_have(
    window, tmp_path
):
    """It runs and finds nothing: the index was written to another table."""
    import lancedb

    path = str(tmp_path / "index")
    lancedb.connect(path).create_table("notes", [{"id": "a", "vector": [0.0, 1.0]}])
    edit = {
        t.tool_name: t
        for t in agent_pane.workflow_tools(window.composer, lambda f: f())
    }
    ask = (
        'INPUT FROM echo[data="q"] | toDict[field_list="_:text"] '
        f'| ragToText[path="{path}", content_field="text", embedding_model="m", '
        'embedding_source="ollama", completion_model="c", completion_source="ollama"'
    )
    said = edit["set_script"](script=ask + "] | print")
    assert "has no table 'docs'" in said
    assert 'table_name="notes"' in said
    assert "has no table" not in edit["set_script"](
        script=ask + ', table_name="notes"] | print'
    )
    # which field of the incoming item the question is read from, every time
    assert "takes the question from the field 'text'" in said
    # an index that is not there yet: nothing to compare with
    missing = ask.replace(path, str(tmp_path / "later"))
    assert "has no table" not in edit["set_script"](script=missing + "] | print")


def test_an_edit_notes_that_prompt_waits_for_typed_input(window):
    edit = {
        t.tool_name: t
        for t in agent_pane.workflow_tools(window.composer, lambda f: f())
    }
    assert "waits for typed input" in edit["set_script"](
        script="INPUT FROM prompt | print"
    )
    said = edit["set_script"](script='INPUT FROM echo[data="q"] | print')
    assert "waits for typed input" not in said


def test_a_step_with_a_default_of_its_own_is_not_said_to_lack_a_model(monkeypatch):
    """A component may fall back to its own default when none is configured
    (ConfiguredBy("default_model_name", "its-own")): it runs, so no warning."""
    from types import SimpleNamespace as Of

    monkeypatch.setattr(agent_pane, "get_config", dict)

    def composer(default):
        param = Of(
            name="chat_model",
            configured_by="default_model_name",
            configured_default=default,
        )
        return Of(
            steps=lambda: [
                {"id": "s1", "name": "ask", "kind": "segment", "params": {}}
            ],
            component=lambda name, kind: Of(params=[param]),
        )

    assert "s1 (ask) has no model" in agent_pane.model_warnings(composer(""))
    assert agent_pane.model_warnings(composer("its-own")) == ""


def test_the_agent_can_list_the_sources_and_their_models(window, monkeypatch):
    sources = tools(window)["list_model_sources"]()
    assert "chat (completion): " in sources
    assert "ollama" in sources.splitlines()[0]
    assert "model2vec" in sources.splitlines()[1]

    def listing(source=None, kind=None, fail_on_error=False):
        if source == "down":
            raise ConnectionError("no server")
        models = {
            "completion": [("ollama", "b-chat"), ("ollama", "a-chat")],
            "embedding": [("model2vec", "tiny")],
        }[kind]
        return [{"source": s, "model": m, "capabilities": None} for s, m in models]

    monkeypatch.setattr(agent_pane, "listing", listing)
    list_models = tools(window)["list_models"]
    assert list_models().splitlines() == [
        'chat (completion) models, source="ollama": a-chat, b-chat',
        'embedding models, source="model2vec": tiny',
    ]
    assert list_models(kind="chat").startswith("chat (completion) models")
    assert "tiny" not in list_models(kind="completion")
    assert list_models(source="down") == "Could not list the models: no server"

    # with no chat default, the model the chat runs on is the one to pick
    monkeypatch.setattr(agent_pane, "get_config", dict)
    mine = {
        t.tool_name: t
        for t in agent_pane.workflow_tools(
            window.composer, lambda f: f(), chat_model=lambda: ("ollama", "b-chat")
        )
    }["list_models"]
    assert (
        mine()
        .splitlines()[1]
        .startswith('Of the chat models, pick b-chat (source="ollama")')
    )
    assert "pick b-chat" not in mine(kind="embedding")
    monkeypatch.setattr(
        agent_pane,
        "get_config",
        lambda: {"default_model_name": "a-chat", "default_model_source": "ollama"},
    )
    assert "pick b-chat" not in mine()


def test_the_agent_can_read_the_composer_recipes(window):
    from talkpipe.app.composer.builtin.recipes import RECIPES

    found = tools(window)
    listed = found["list_recipes"]().splitlines()
    assert len(listed) == len(RECIPES)  # plugins stay out in these tests
    assert listed[0] == f"{RECIPES[0].name}: {RECIPES[0].summary}"
    recipe = found["get_recipe"](name=RECIPES[0].name.upper())  # any case
    assert recipe.endswith(RECIPES[0].script)
    assert "list_recipes gives the names" in found["get_recipe"](name="nope")
    assert not window.composer.steps()  # reading a recipe changes nothing
    assert "call list_recipes" in agent_pane.system_prompt()


def test_the_agent_recipes_are_listed_whole_and_open_on_the_canvas(window, monkeypatch):
    # what installed packages offer is read when the recipes are first asked
    monkeypatch.setenv(plugins.DISABLE_VARIABLE, "0")
    composer = window.composer
    ours = {r["name"]: r for r in composer.recipes()[-len(AGENT_RECIPES) :]}
    assert list(ours) == [r.name for r in AGENT_RECIPES]
    assert all(not r["missing"] for r in ours.values())
    for recipe in AGENT_RECIPES:
        composer.import_script(recipe.script, replace=True)
        assert any(s["name"] == "llmAgent" for s in composer.steps()), recipe.name


def test_a_recipe_a_plugin_added_is_read_and_says_what_is_missing(window):
    window.composer.add_recipe(
        "Odd", "Uses a step nobody has.", "| noSuchSegment | print"
    )
    note = "(Not usable as it is: this install has no noSuchSegment.)"
    found = tools(window)
    assert found["list_recipes"]().splitlines()[-1] == (
        f"Odd: Uses a step nobody has. {note}"
    )
    assert note in found["get_recipe"](name="Odd")


def test_the_instructions_send_the_agent_to_the_defaults_first():
    prompt = agent_pane.system_prompt()
    assert "call get_default_models" in prompt
    assert prompt.index("get_default_models") < prompt.index("call list_models")


FAILING = 'INPUT FROM echo[data="a"] | lambda[expression="item.nope"] | print'


def run(window, timeout=60.0):
    """Press Run, as the user does, and wait for the run to end."""
    ended = []
    window.composer.run_finished.connect(lambda mode, code: ended.append(code))
    window.composer.run()
    deadline = time.monotonic() + timeout
    while not ended:
        assert time.monotonic() < deadline, "the run did not end"
        QApplication.processEvents()
        time.sleep(0.005)
    QApplication.processEvents()


def sent_to_model(scripted_model, turn=0):
    return scripted_model.prompts[turn][-1]["content"][0]["text"]


def test_no_tool_runs_the_workflow(window, pane):
    names = {
        t.tool_name for t in agent_pane.workflow_tools(window.composer, lambda f: f())
    }
    assert "test_run" not in names
    assert not {n for n in names if "run" in n}
    assert not hasattr(pane.agent_settings, "test_runs")


def test_a_failed_run_is_offered_to_the_agent_and_sent_with_one_click(
    window, pane, scripted_model
):
    window.composer.import_script(FAILING)
    assert pane.run_button.isHidden()
    run(window)
    # the chat says so and offers it; nothing has gone to the model
    role, said = pane.transcript[-1]
    assert role == "run"
    assert "nope" in said
    assert "The run failed" in pane.view.toPlainText()
    assert not pane.run_button.isHidden()
    assert not scripted_model.prompts
    scripted_model.call(
        "set_script", script='INPUT FROM echo[data="a"] | lambda[expression="item"]'
    ).say("Fixed.")
    pane.run_button.click()
    wait(pane)
    sent = sent_to_model(scripted_model)
    assert "the user ran the workflow" in sent
    assert "FAILED" in sent
    assert "'str' object has no attribute 'nope'" in sent
    assert agent_pane.FIX_RUN in sent
    assert ("user", agent_pane.FIX_RUN) in pane.transcript
    assert pane.run_button.isHidden()
    assert pane.transcript[-1][1].endswith(agent_pane.NOT_RUN_NOTE)


def test_a_run_goes_with_the_next_message_once(window, pane, scripted_model):
    window.composer.import_script(SCRIPT)
    run(window)
    assert pane.run_button.isHidden()  # it did not fail: nothing to offer
    assert not [role for role, _ in pane.transcript if role == "run"]
    scripted_model.say("It prints a and b.").say("Yes.")
    pane.send("Is that what it should print?")
    wait(pane)
    sent = sent_to_model(scripted_model)
    assert "exit code 0" in sent
    assert "FAILED" not in sent
    assert "a\nb" in sent
    assert pane.transcript[-1] == ("agent", "It prints a and b.")  # nothing added
    pane.send("Sure?")
    wait(pane)
    assert "the user ran the workflow" not in sent_to_model(scripted_model, 1)


def test_a_clean_run_shows_the_changed_workflow_working(window, pane, scripted_model):
    scripted_model.call("set_script", script=SCRIPT).say("Made.")
    pane.send("Make it.")
    wait(pane)
    assert pane.runs.state == "changed"
    run(window)
    assert pane.runs.state == ""
    window.composer.import_script(FAILING)
    run(window)
    assert pane.runs.state == "failed"


def test_a_failed_run_answered_without_a_change_says_so(window, pane, scripted_model):
    window.composer.import_script(FAILING)
    run(window)
    scripted_model.say("It looks fine to me.")
    pane.send_run()
    wait(pane)
    assert pane.transcript[-1][1].endswith(agent_pane.STILL_FAILED_NOTE)


def test_a_run_of_a_workflow_changed_since_is_told_as_such(window, pane):
    window.composer.import_script(FAILING)
    run(window)
    assert "changed since" not in pane.runs.report
    pane.runs.ran("Error: x", 1, changed_since=True)
    assert "which has been changed since" in pane.runs.report


def test_a_new_run_replaces_the_offer_of_the_one_before(window, pane):
    window.composer.import_script(FAILING)
    run(window)
    assert not pane.run_button.isHidden()
    window.composer.clear()
    window.composer.import_script(SCRIPT)
    run(window)
    assert pane.run_button.isHidden()
    assert "exit code 0" in pane.runs.report


def test_a_long_output_keeps_its_errors():
    line = "Error: the first file could not be read"
    output = line + "\n" + "x" * (agent_pane.MAX_OUTPUT * 2)
    shown = agent_pane.run_excerpt(output)
    assert shown.startswith(line)
    assert len(shown) < agent_pane.MAX_OUTPUT + 200
    assert agent_pane.run_excerpt("a\nb\n") == "a\nb"
    assert "NOTHING" in agent_pane.run_report("", 0, False, False)


def test_segments_made_for_the_items_come_before_those_that_take_anything(
    window, monkeypatch
):
    """talkpipe's `specific` (the component list's two shades) orders the
    answer; a talkpipe without it gets one list."""
    window.composer.import_script(SCRIPT)
    echo = window.composer.steps()[0]["id"]

    def fit(status="yes", **more):
        return {"status": status, "params": {}, "emits": "", "note": "", **more}

    fits = {
        "toDict": fit(specific=False),
        "splitText": fit(specific=True, emits="str"),
        "llmPrompt": fit(specific=True, params={"field": "text"}),
        "readFile": fit("possible", specific=False, note="Put cast before it."),
        "readpdf": fit("possible", specific=False, note="readpdf Put cast before it."),
        "scale": fit("no", specific=False),
    }
    monkeypatch.setattr(window.composer, "fits_after", lambda _id: fits)
    said = tools(window)["fits_after"](step_id=echo)
    # the step and its data first: what the items are decides what suits
    assert said.splitlines()[0] == 'n1 is echo["data": "a,b"] and emits str.'
    change, made, anything = (
        said.index("If the items are what these need (a change makes them fit):"),
        said.index("Ask for this kind of item:"),
        said.index("Take any item:"),
    )
    assert change < said.index("  readFile, readpdf: Put cast before it.") < made
    assert made < said.index("splitText: Split long text; emits str") < anything
    assert (
        made < said.index('llmPrompt: Ask a model; with {"field": "text"}') < anything
    )
    assert anything < said.index("  Choose items and fields: toDict")
    assert "scale" not in said
    # a talkpipe that does not say which are specific: one list, by heading
    for each in fits.values():
        del each["specific"]
    said = tools(window)["fits_after"](step_id=echo)
    assert "Fit as they are:" in said
    assert "Take any item:" not in said
    assert "  Work on text: splitText" in said


def test_a_question_that_changes_nothing_is_just_answered(window, pane, scripted_model):
    window.composer.import_script(SCRIPT)
    scripted_model.call("get_workflow").say("It echoes two letters.")
    pane.send("What does it do?")
    wait(pane)
    assert pane.transcript[-1] == ("agent", "It echoes two letters.")


def test_the_instructions_tell_building_from_working():
    prompt = agent_pane.system_prompt()
    assert "You cannot run the workflow" in prompt
    assert "test_run" not in prompt
    assert "never quietly build something else" in prompt
    assert "askFile (directory=True for a folder)" in prompt
    assert "listFiles emits each path as a string" in prompt


class _Param:
    def __init__(self, name, description=""):
        self.name, self.description = name, description


class _Component:
    def __init__(self, name, summary, doc="", params=(), kind="segment", **declared):
        self.name, self.summary, self.doc, self.kind = name, summary, doc, kind
        self.params = tuple(_Param(*p) for p in params)
        for part in ("category", "title", "words"):  # absent before talkpipe 1.5
            if part in declared:
                setattr(self, part, declared[part])


LIBRARY = [
    _Component("prompt", "Lines typed by the user.", kind="source"),
    _Component("askFile", "Ask the user for a file (or a folder).", kind="source"),
    _Component("listFiles", "List the files matching a pattern."),
    _Component("fileInfo", "Emit a file's metadata (size, modification time)."),
    _Component("shingle", "Cut text into pieces.", params=[("size", "Piece length")]),
    _Component("monitor", "Watch a service.", doc="Reports its status."),
    _Component("readcsv", "Read rows.", doc="Each row of the spreadsheet."),
    _Component("fork", "Split the stream.", kind="fork"),
]


def found(query, kind=""):
    lines = agent_pane.search_components(LIBRARY, query, kind).splitlines()
    return [line.split(" (")[0] for line in lines]


def test_the_search_reads_the_documentation_and_the_parameters():
    # a word in the name or summary comes before one only in a parameter
    assert found("size") == ["fileInfo", "shingle"]
    # in the documentation a word counts whole: "stat" is not "status"
    assert "monitor" in found("status")
    assert "monitor" not in found("stat")


def test_words_that_mean_the_same_find_each_other():
    # "info" is in fileInfo's name; shingle only has a "size" parameter
    assert found("stat") == ["fileInfo", "shingle"]
    assert found("prompt") == ["prompt", "askFile"]  # the word itself comes first
    assert found("directory")[0] == "askFile"  # its summary says "folder"
    assert found("spreadsheet") == ["readcsv"]


def test_the_search_reads_what_a_component_declares_it_is_for():
    """talkpipe 1.5's category, title and words: the words people use for
    a step find it, and results say which heading it is under."""
    split = _Component(
        "splitText",
        "Split.",
        category="text",
        title="Break up long text",
        words="chunks",
    )
    library = [*LIBRARY, split]
    search = agent_pane.search_components
    assert search(library, "chunks") == "splitText (segment): Split. [Work on text]"
    assert search(library, "break").startswith("splitText (segment)")
    # with no query, every name by heading; the undeclared are "Other"
    assert "  Work on text: splitText" in search(library)
    assert "  Other: listFiles, " in search(library)


def test_a_search_of_one_kind_names_the_best_of_the_other():
    lines = agent_pane.search_components(LIBRARY, "file", "segment").splitlines()
    assert [line.split(" (")[0] for line in lines[:2]] == ["listFiles", "fileInfo"]
    assert lines[-1] == "Also, of kind source: askFile"
    assert "fork" not in agent_pane.search_components(LIBRARY, "", "")
    assert agent_pane.search_components(LIBRARY, "", "source") == (
        "sources: prompt, askFile"
    )
    assert "No component matches" in agent_pane.search_components(LIBRARY, "zzzz")


def test_components_found_only_by_their_documentation_are_few(monkeypatch):
    many = [_Component(f"s{i}", "A step.", doc="Uses a file.") for i in range(30)]
    lines = agent_pane.search_components([*LIBRARY, *many], "file").splitlines()
    assert lines[-1] == "... and 20 more: narrow the query"
    assert sum(line.startswith("s") and "A step." in line for line in lines) == 10


def test_the_agent_finds_what_the_installed_components_can_do(window):
    find = tools(window)["find_components"]
    assert "askFile (source)" in find(query="prompt")
    assert (
        find(query="file", kind="segment")
        .splitlines()[-1]
        .startswith("Also, of kind source: askFile")
    )


# -- what a newcomer ran into -------------------------------------------------


def test_one_undo_takes_back_a_script_the_agent_wrote(window):
    window.composer.import_script(SCRIPT)
    tools(window)["set_script"](
        script='INPUT FROM echo[data="x"] | firstN[n=1] | print'
    )
    assert "firstN" in window.composer.script()
    window.composer.undo()
    assert window.composer.script().split() == SCRIPT.split()


def test_an_edit_says_when_a_field_is_set_on_plain_text(window):
    """It builds, and fails on the first item: a step of the user's own
    stores its result in a field by default."""
    window.composer.import_script(SCRIPT)
    edit = tools(window)
    echo = window.composer.steps()[0]["id"]
    said = edit["add_step"](
        name="lambda", after=echo, params={"expression": "item", "set_as": "copy"}
    )
    assert "Will fail when run" in said
    assert 'toDict[field_list="_:text"]' in said
    # with fields to set it on, nothing is said
    fine = 'INPUT FROM echo[data="a"] | toDict[field_list="_:text"]'
    said = edit["set_script"](
        script=fine + ' | lambda[field="text", expression="item", set_as="copy"]'
    )
    assert "Will fail when run" not in said


def test_renaming_a_result_names_the_steps_that_still_read_it(window):
    window.composer.import_script(
        'INPUT FROM echo[data="a"] | toDict[field_list="_:text"] '
        '| lambda[field="text", expression="item", set_as="answer"] '
        '| formatItem[field_list="text:Text,answer:Answer"] | print'
    )
    step = next(s["id"] for s in window.composer.steps() if s["name"] == "lambda")
    said = tools(window)["set_params"](step_id=step, params={"set_as": "reply"})
    assert "no longer in 'answer'" in said
    assert "formatItem" in said
    assert "field_list" in said
    # the same field again, or another parameter, says nothing of it
    said = tools(window)["set_params"](step_id=step, params={"expression": "item"})
    assert "no longer" not in said


def test_a_step_gets_the_name_the_user_asked_for(window):
    form = tools(window)["how_to_write_a_step"](
        wanted="Reverse the order of the words", name="reverseWords"
    )
    assert '@register_segment("reverseWords")' in form
    assert "def reverseWords(" in form
    assert "reverse_the_order" not in form
    # no name, or one that is no Python name, keeps the Composer's
    made = agent_pane.named_as(form, "")
    assert agent_pane.named_as(form, "two words") == made == form


def test_the_agent_is_told_what_it_does_not_ask_for(window, pane, my_steps):
    """Its own steps, the recipes and the permission to read items go with
    the message: asked to look them up, the model did not."""
    first = pane.context_notes()
    assert "The Composer's recipes" in first
    assert "My steps" not in first
    assert "get_items works" not in first
    tools(window)["keep_my_step"](code=SHOUT)
    pane.agent_settings.read_items.setChecked(True)
    window.composer.import_script(SCRIPT)
    window.composer.select(window.composer.steps()[0]["id"])
    second = pane.context_notes()
    assert "The Composer's recipes" not in second  # once a chat
    assert "My steps" in second
    assert "shout_it" in second
    assert "get_items works" in second
    assert "The selected step is" in second
    pane.new_chat()
    assert "The Composer's recipes" in pane.context_notes()
    pane.agent_settings.restore_defaults()


def test_the_chat_shows_tool_lines_and_empty_answers_as_they_are(pane):
    assert agent_pane.as_text("read *.md and a_b") == r"read \*.md and a\_b"
    assert agent_pane.as_text("one\ntwo") == "one  \ntwo"
    assert agent_pane.said_here("  \n") == agent_pane.NO_ANSWER
    said = agent_pane.said_here(
        "(the agent stopped at its turns limit (1) before answering — "
        "raise the limit or ask a smaller question)"
    )
    assert "Model calls limit (1)" in said
    assert "Agent settings" in said
    pane.transcript.append(("step", "agent → set_script({'x': '*.md'})"))
    pane._render()
    assert "*.md" in pane.view.toPlainText()


# -- what a second newcomer ran into ------------------------------------------


def test_the_pane_says_what_the_agent_did_not_do(window, pane, my_steps):
    """Stopped by a limit, refused the items or told No, the model went on
    to describe as done what was not: the pane says what happened."""
    runs = agent_pane.RunRecord()
    edit = {
        t.tool_name: t
        for t in agent_pane.workflow_tools(
            window.composer, lambda f: f(), runs=runs, read_items=lambda: False
        )
    }
    runs.begin()
    assert agent_pane.noted_answer("Done.", runs, False) == "Done."
    said = edit["get_items"](step_id="n1")
    assert said.startswith("Refused")
    assert "guess" in said
    window._may_load = lambda *a, **k: False  # the user presses No
    said = edit["keep_my_step"](code=SHOUT.replace("shout_it", "declined_step"))
    assert "Not kept" in said
    assert "do not add it" in said
    runs.stopped = True
    answer = agent_pane.noted_answer("I set the workflow.", runs, False)
    assert agent_pane.ITEMS_NOT_READ_NOTE in answer
    assert "was not added to My steps: The user chose not to add" in answer
    assert agent_pane.UNCHANGED_NOTE in answer
    # a limit that stopped it after a change: the change is what is noted
    runs.begin()
    runs.stopped = runs.edited = True
    answer = agent_pane.noted_answer("Done.", runs, False)
    assert agent_pane.UNCHANGED_NOTE not in answer
    assert agent_pane.NOT_RUN_NOTE in answer
    # and the pane hears of the limit from the chat's own progress line
    pane._on_progress(pane.conversation, "agent: stopped at the turns limit (1)")
    assert pane.runs.stopped
    assert pane.transcript[-1] == (
        "step",
        "agent: stopped at the Model calls limit (1)",
    )
    assert "Tokens limit" in agent_pane.in_pane_words("its total_tokens limit (1)")


def test_summarizing_needs_a_window_with_room_for_the_tools(pane):
    settings = pane.agent_settings
    settings.summarizing.setChecked(True)
    settings.model_params.setText('{"num_ctx": 8192}')
    with pytest.raises(ValueError, match="too small to summarize"):
        settings.options()
    settings.model_params.setText('{"num_ctx": 16384}')
    assert settings.options()["summarizing"]
    settings.summarizing.setChecked(False)
    settings.model_params.setText('{"num_ctx": 8192}')
    assert settings.options()["model_params"] == {"num_ctx": 8192}
    settings.restore_defaults()
