"""What the segments declare to talkpipe's tools: types, configured
parameters and checks. talkpipe before 1.5 has none of it, so these tests
are skipped there."""

import pytest

pytest.importorskip("talkpipe.pipe.check")

from talkpipe import catalog
from talkpipe.chatterlang import compiler
from talkpipe.pipe.core import PipeTypeWarning
from talkpipe.pipe.signature import describe

from talkpipe_agents.testing import ScriptedJudge

SEGMENTS = ("llmAgent", "scriptTool", "findingTool", "judgeFindings")


def emits(name, **params):
    return describe(catalog.signature_of(name, **params).io.emits)


@pytest.mark.parametrize("name", SEGMENTS)
def test_every_segment_declares_its_types_and_what_it_is_for(name):
    signature = catalog.signature_of(name)
    assert signature.declared
    # listed under "Ask a language model", with a title of its own
    assert signature.category == "model"
    assert signature.title


def test_llm_agent_takes_text_and_emits_or_sets_the_answer():
    assert emits("llmAgent") == "str"
    assert emits("llmAgent", set_as="answer") == "the input item with 'answer': str"
    requires = catalog.signature_of("llmAgent", field="q").io.requires
    assert [(r.path, r.converts) for r in requires] == [("q", True)]


def test_llm_agent_with_findings_reads_the_question_and_sets_the_outcome():
    signature = catalog.signature_of(
        "llmAgent",
        judge=True,
        set_as="answer",
        findings_as="outcome",
        question_field="question",
    )
    assert describe(signature.io.emits) == (
        "the input item with 'answer': str with 'outcome': unknown"
    )
    assert "question" in [getattr(r, "path", None) for r in signature.io.requires]
    assert "outcome" in [getattr(r, "name", None) for r in signature.io.requires]
    # without the findings loop those parameters do nothing
    assert emits("llmAgent", findings_as="outcome") == "str"


def test_tool_definitions_pass_items_through():
    assert emits("scriptTool") == emits("findingTool") == "the input item"


def test_judge_findings_sets_judgements_or_kept_findings():
    assert emits("judgeFindings").startswith("the input item with 'judged': list[")
    assert "keep: bool" in emits("judgeFindings")
    assert emits("judgeFindings", drop_ignored=True, set_as="kept") == (
        "the input item with 'kept': list[unknown]"
    )
    # every field it reads may be missing
    requires = catalog.signature_of("judgeFindings").io.requires
    assert all(r.lenient for r in requires if hasattr(r, "lenient"))


def test_set_as_on_text_is_reported_when_the_script_compiles():
    with pytest.warns(PipeTypeWarning, match="set_as"):
        compiler.compile(
            'INPUT FROM echo[data="a"] | llmAgent[source="scripted", model="m", '
            'set_as="answer"]'
        )


@pytest.mark.parametrize("name", ["llmAgent", "judgeFindings"])
def test_model_and_source_are_marked_as_configured(name):
    configured = {p["name"]: p["configured_by"] for p in catalog.parameters_of(name)}
    assert configured["model"] == "default_model_name"
    assert configured["source"] == "default_model_source"


@pytest.mark.parametrize("name", ["llmAgent", "judgeFindings"])
def test_the_model_steps_can_be_tested(name, scripted_model):
    assert catalog.check_params(name) == ("model", "source", "model_params")
    scripted_model.say("OK")
    result = catalog.check_step(f'{name}[source="scripted", model="m"]')
    assert result.ok, result.message
    assert result.message == "model 'm' answered via scripted"
    assert not scripted_model.remaining


def test_a_failed_check_says_why(scripted_model):
    unknown = catalog.check_component("llmAgent", source="nowhere", model="m")
    assert not unknown.ok
    assert "unknown agent model source 'nowhere'" in unknown.message
    # the scripted model has nothing to say: the call fails
    silent = catalog.check_component("llmAgent", source="scripted", model="m")
    assert not silent.ok
    assert silent.message.startswith("model 'm' did not answer via scripted:")


def test_a_judge_with_its_own_generate_function_passes_without_a_model():
    result = catalog.check_component("judgeFindings", generate=lambda prompt: "")
    assert result.ok


def test_the_tool_definitions_declare_no_check():
    assert catalog.check_params("scriptTool") is None
    assert catalog.check_params("findingTool") is None


def test_declared_types_hold_when_the_segments_run(monkeypatch, scripted_model):
    """``TALKPIPE_CHECK_SIGNATURES`` makes each component check what it
    emits against its declaration. talkpipe reads it once, at import."""
    monkeypatch.setattr("talkpipe.pipe.core._check_conformance", True)
    from talkpipe_agents import LLMAgent

    scripted_model.say("Paris")
    agent = LLMAgent(source="scripted", model="m", field="q", set_as="a")
    assert list(agent([{"q": "Capital of France?"}])) == [
        {"q": "Capital of France?", "a": "Paris"}
    ]
    judge = ScriptedJudge(keep=lambda finding: finding.text == "x")
    [item] = judge([{"question": "q", "findings": ["x", "y"]}])
    assert [j["keep"] for j in item["judged"]] == [True, False]


def test_the_tool_definitions_ask_for_no_input():
    """A recipe that starts with one was taken for a workflow that reads
    typed input. Read by talkpipe's ``is_setup`` (after 1.5.0b1)."""
    from talkpipe_agents.script_tools import FindingTool, ScriptTool
    from talkpipe_agents.segments import LLMAgent

    assert ScriptTool.__setup__ is True
    assert FindingTool.__setup__ is True
    assert not getattr(LLMAgent, "__setup__", False)
