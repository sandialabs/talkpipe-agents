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


def tools(window):
    return {
        t.tool_name: t
        for t in agent_pane.workflow_tools(window.composer, lambda f: f())
    }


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


def test_the_agent_writes_a_workflow(window, pane, scripted_model):
    run_allowed(pane, "never")  # so it is not sent back to run what it wrote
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
    settings.model_params.setText('{"num_ctx": 8192}')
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
        "model_params": {"num_ctx": 8192},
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
    assert agent_pane.build_report(SCRIPT) == "It builds: every step can be created."
    bad = agent_pane.build_report(
        'INPUT FROM echo[data="a"] | lambda[expression="len(filename)"]'
    )
    assert bad.startswith("It does not build.")
    assert "prohibited pattern 'file'" in bad
    assert agent_pane.build_report("") == "The workflow is empty."


def test_edits_report_whether_the_workflow_builds(window):
    found = {
        t.tool_name: t
        for t in agent_pane.workflow_tools(window.composer, lambda f: f(), lambda: True)
    }
    said = found["set_script"](script=SCRIPT)
    assert "It builds" in said
    assert "call test_run" in said
    broken = found["add_step"](
        name="lambda",
        after=window.composer.steps()[0]["id"],
        params={"expression": "item +"},
    )
    assert "It does not build" in broken
    assert "test_run" not in broken
    # without test runs the tool is not there, nor the nudge
    plain = agent_pane.workflow_tools(window.composer, lambda f: f())
    assert "test_run" not in {t.tool_name for t in plain}


def run_allowed(pane, mode):
    settings = pane.agent_settings
    settings.test_runs.setCurrentIndex(settings.test_runs.findData(mode))


def test_the_agent_can_test_run_the_workflow(window, pane, scripted_model):
    run_allowed(pane, "always")
    scripted_model.call("set_script", script=SCRIPT).call("test_run").say(
        "It prints a and b."
    )
    pane.send("Make it and check it.")
    wait(pane, timeout=60)
    name, status, text = scripted_model.tool_results[1]
    assert (name, status) == ("test_run", "success")
    assert "exit code 0" in text
    assert "a\nb" in text
    assert "a\nb" in window.composer.output()  # the run shows in the Output tab


def test_a_test_run_the_user_does_not_allow_does_not_happen(
    window, pane, scripted_model
):
    run_allowed(pane, "never")
    scripted_model.call("set_script", script=SCRIPT).call("test_run").say("Press Run.")
    pane.send("Make it and check it.")
    wait(pane)
    assert "did not allow a test run" in scripted_model.tool_results[1].text
    assert not window.composer.output()


def test_asking_each_time_asks_and_a_closed_question_means_no(pane, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    asked = []
    monkeypatch.setattr(QMessageBox, "exec", lambda box: asked.append(box.text()))
    run_allowed(pane, "ask")
    assert pane.permit_run() is False
    assert "wants to run the workflow" in asked[0]
    run_allowed(pane, "always")
    assert pane.permit_run() is True


def test_edits_note_an_llm_prompt_that_shares_one_conversation(window):
    found = {
        t.tool_name: t
        for t in agent_pane.workflow_tools(window.composer, lambda f: f())
    }
    said = found["set_script"](
        script='INPUT FROM echo[data="a,b"] | llmPrompt[system_prompt="x"] | print'
    )
    assert "keeps one conversation" in said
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
    assert len(listed) == len(RECIPES)
    assert listed[0] == f"{RECIPES[0].name}: {RECIPES[0].summary}"
    recipe = found["get_recipe"](name=RECIPES[0].name.upper())  # any case
    assert recipe.endswith(RECIPES[0].script)
    assert "list_recipes gives the names" in found["get_recipe"](name="nope")
    assert not window.composer.steps()  # reading a recipe changes nothing
    assert "call list_recipes" in agent_pane.system_prompt()


def test_a_recipe_whose_components_are_missing_says_so(window, monkeypatch):
    from talkpipe.app.composer.builtin.recipes import Recipe

    recipe = Recipe("Odd", "Uses a step nobody has.", "| noSuchSegment | print")
    monkeypatch.setattr(agent_pane, "recipes", lambda: [recipe])
    note = "(Not usable as it is: this install has no noSuchSegment.)"
    found = tools(window)
    assert found["list_recipes"]() == f"Odd: Uses a step nobody has. {note}"
    assert note in found["get_recipe"](name="Odd")


def test_the_instructions_send_the_agent_to_the_defaults_first():
    prompt = agent_pane.system_prompt()
    assert "call get_default_models" in prompt
    assert prompt.index("get_default_models") < prompt.index("call list_models")


def test_a_test_run_waits_until_the_problems_are_fixed(window, pane, scripted_model):
    run_allowed(pane, "always")
    scripted_model.call(
        "set_script", script='INPUT FROM echo[data="a"] | print;\n| print'
    ).call("test_run").say("Fixing.")
    pane.send("Make it.")
    wait(pane)
    assert scripted_model.tool_results[1].text.startswith("Not run: fix these problems")
    assert not window.composer.output()


FAILING = 'INPUT FROM echo[data="a"] | lambda[expression="item.nope"] | print'


def test_an_agent_that_did_not_run_its_change_is_sent_back(
    window, pane, scripted_model
):
    run_allowed(pane, "always")
    scripted_model.call("set_script", script=SCRIPT).say("It builds, so it works.")
    scripted_model.call("test_run").say("It prints a and b.")
    pane.send("Make it.")
    wait(pane, timeout=60)
    assert not scripted_model.remaining
    # the user sees the checked answer only, with nothing added
    assert pane.transcript[-1] == ("agent", "It prints a and b.")
    assert [role for role, _ in pane.transcript].count("agent") == 1
    assert not pane.runs.unchecked


def test_an_answer_about_a_workflow_never_run_says_so(window, pane, scripted_model):
    run_allowed(pane, "always")
    scripted_model.call("set_script", script=SCRIPT).say("Done.").say("Still done.")
    pane.send("Make it.")
    wait(pane)
    assert not scripted_model.remaining
    answer = pane.transcript[-1][1]
    assert answer.startswith("Still done.")
    assert "Not test-run" in answer


def test_an_answer_after_a_failed_run_says_so(window, pane, scripted_model):
    run_allowed(pane, "always")
    scripted_model.call("set_script", script=FAILING).call("test_run")
    scripted_model.say("It works.").say("It works, really.")
    pane.send("Make it.")
    wait(pane, timeout=60)
    assert not scripted_model.remaining
    assert pane.runs.state == "failed"
    assert "last test run of this workflow failed" in pane.transcript[-1][1]


def test_a_run_the_user_refused_is_not_asked_for_again(
    window, pane, scripted_model, monkeypatch
):
    from PySide6.QtWidgets import QMessageBox

    asked = []
    # a dialog closed without a choice means no
    monkeypatch.setattr(QMessageBox, "exec", lambda box: asked.append(box.text()))
    run_allowed(pane, "ask")
    scripted_model.call("set_script", script=SCRIPT).call("test_run")
    scripted_model.say("Press Run.")
    pane.send("Make it.")
    wait(pane)
    assert len(asked) == 1
    assert pane.transcript[-1] == ("agent", "Press Run.")


def test_a_question_that_changes_nothing_is_just_answered(window, pane, scripted_model):
    run_allowed(pane, "always")
    window.composer.import_script(SCRIPT)
    scripted_model.call("get_workflow").say("It echoes two letters.")
    pane.send("What does it do?")
    wait(pane)
    assert pane.transcript[-1] == ("agent", "It echoes two letters.")


def test_the_instructions_tell_building_from_working():
    prompt = agent_pane.system_prompt()
    assert "say plainly that it is untested" in prompt
    assert "never quietly build something else" in prompt
    assert "askFile (directory=True for a folder)" in prompt
    assert "listFiles emits each path as a string" in prompt
