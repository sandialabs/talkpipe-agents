"""The examples on docs/examples.md, offline: every ChatterLang example
compiles, and the Python example's tool is called and answers as the page
says. docs/examples/check_examples.py runs them against a live model."""

import re
from pathlib import Path

import pytest
from talkpipe.chatterlang import compiler
from talkpipe.util.config import reset_config

DOC = Path(__file__).parent.parent / "docs" / "examples.md"
MARKED = re.compile(r"<!-- (check|pane): (\w+) -->\n```(\w*)\n(.*?)\n```", re.S)


def marked(kind, language=None):
    return {
        m[2]: m[4]
        for m in MARKED.finditer(DOC.read_text())
        if m[1] == kind and (language is None or (m[3] or "chatterlang") == language)
    }


def test_the_page_has_its_examples():
    assert set(marked("check")) == {
        "arithmetic",
        "notes",
        "side_by_side",
        "script_tool",
        "python_tool",
    }
    assert set(marked("pane")) == {
        "words",
        "words_filter",
        "questions",
        "summaries",
        "rag_index",
        "rag_ask",
    }


@pytest.mark.parametrize("name", sorted(marked("check", "chatterlang")))
def test_every_script_compiles(name, monkeypatch):
    # compiling builds the steps, not the model: no model is needed
    compiler.compile(marked("check", "chatterlang")[name])


def test_the_notes_the_examples_read_are_there():
    notes = DOC.parent / "examples" / "notes"
    assert sorted(p.name for p in notes.glob("*.md")) == [
        "health.md",
        "house.md",
        "travel.md",
    ]


def test_the_python_example_runs_its_tool(monkeypatch, scripted_model, capsys):
    monkeypatch.setenv("TALKPIPE_DEFAULT_MODEL_SOURCE", "scripted")
    monkeypatch.setenv("TALKPIPE_DEFAULT_MODEL_NAME", "any")
    reset_config()
    scripted_model.call("shipping_cost", weight_kg=4, zone="B").say("It costs $27.00.")
    scripted_model.call("shipping_cost", weight_kg=12, zone="C").say(
        "It costs $118.80."
    )
    try:
        exec(compile(marked("check")["python_tool"], "<example>", "exec"), {})
    finally:
        reset_config()
    assert [r.text for r in scripted_model.tool_results] == ["27.00", "118.80"]
    assert capsys.readouterr().out == "It costs $27.00.\nIt costs $118.80.\n"
