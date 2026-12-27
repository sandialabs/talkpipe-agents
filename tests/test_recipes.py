"""The recipes this package adds to the Composer's Recipes tab, offline:
every script compiles, and the ones that need no network or index run
with the scripted model as their summaries say. The Composer listing them
is tested in test_composer.py."""

import pytest
from talkpipe.chatterlang import compiler
from talkpipe.pipe import interact
from talkpipe.util.config import reset_config

from talkpipe_agents.recipes import (
    AGENT_RECIPES,
    ANSWER_WITH_TOOLS,
    RULE_AS_TOOL,
    TRIAGE_AND_ASK,
)


@pytest.fixture
def defaults(monkeypatch):
    """The models set in Edit ▸ Settings, as the recipes expect: the
    scripted chat model, and an embedding model that is built without
    a call (compiling builds the steps, not the model)."""
    for key, value in {
        "DEFAULT_MODEL_SOURCE": "scripted",
        "DEFAULT_MODEL_NAME": "any",
        "DEFAULT_EMBEDDING_MODEL_SOURCE": "ollama",
        "DEFAULT_EMBEDDING_MODEL_NAME": "nomic-embed-text",
    }.items():
        monkeypatch.setenv(f"TALKPIPE_{key}", value)
    reset_config()
    yield
    reset_config()


def test_the_recipes_have_names_and_summaries_of_their_own():
    names = [r.name for r in AGENT_RECIPES]
    assert len(set(names)) == len(names)
    assert all(r.name.startswith("Agent: ") and r.summary for r in AGENT_RECIPES)


@pytest.mark.parametrize("recipe", AGENT_RECIPES, ids=lambda r: r.name)
def test_every_recipe_compiles_and_uses_an_agent(recipe, defaults):
    assert "llmAgent[" in recipe.script
    compiler.compile(recipe.script)


def run(recipe):
    return list(compiler.compile(recipe.script).as_function(single_in=False)())


def test_answer_with_tools_sets_each_answer_beside_its_question(
    defaults, scripted_model, capsys
):
    scripted_model.call("calculator", expression="0.175 * 2480").say("It is 434.")
    scripted_model.call("current_time").say("There are 6 days.")
    scripted_model.call("days_between", start="2027-03-14", end="2027-03-14").say(
        "It is a Sunday."
    )
    run(ANSWER_WITH_TOOLS)
    out = capsys.readouterr().out
    assert "Question: What is 17.5% of 2,480?\nAnswer: It is 434." in out
    assert scripted_model.tool_results[0].text == "434"
    assert not scripted_model.remaining


def test_the_rule_tool_applies_the_rate_and_the_minimum(
    defaults, scripted_model, capsys
):
    claim = scripted_model.call("mileage_allowance", text="38")
    claim.call("mileage_allowance", text="38").call("mileage_allowance", text="71")
    claim.call("calculator", expression="15.96 + 15.96 + 29.82")
    claim.say("61.74 euros: 15.96 twice and 29.82.")
    scripted_model.call("mileage_allowance", text="6").say("5.00 euros, the minimum.")
    run(RULE_AS_TOOL)
    assert [r.text for r in scripted_model.tool_results] == [
        "15.96",
        "15.96",
        "29.82",
        "61.74",
        "5.0",
    ]
    assert "Allowance: 5.00 euros, the minimum." in capsys.readouterr().out


class _Desk(interact.InteractionHost):
    """Answers each question with the next answer and keeps the table."""

    def __init__(self, *answers):
        self.answers, self.asked, self.rows = list(answers), [], []

    def ask(self, request):
        self.asked.append(request.props["label"])
        return self.answers.pop(0)

    def show(self, update):
        self.rows += update.props.get("add", [])


def test_triage_asks_the_user_and_builds_the_table(defaults, scripted_model, capsys):
    scripted_model.say("billing")
    scripted_model.call(
        "ask_user", question="Accounts or billing for the login ticket?"
    ).say("accounts")
    scripted_model.say("engineering")
    desk = _Desk("accounts")
    interact.set_host(desk)
    try:
        run(TRIAGE_AND_ASK)
    finally:
        interact.set_host(None)
    assert desk.asked == ["Accounts or billing for the login ticket?"]
    assert [row[-1] for row in desk.rows] == ["billing", "accounts", "engineering"]
    assert capsys.readouterr().out.split() == ["billing", "accounts", "engineering"]
