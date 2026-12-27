"""Starter workflows with an agent in them, for the Composer's Recipes tab.

talkpipe's ChatterLang Composer (1.5.0b1 and later) lists the recipes that
installed packages name in the ``talkpipe.composer.recipes`` entry point
after its own. These are this package's: each puts ``llmAgent`` to work
the way a real workflow would, with tools, the findings loop, a tool
written in ChatterLang, or a question to the user, on sample data that
needs no files of the reader's own. The models are the ones set in
Edit ▸ Settings, so none is named.

This module is plain data and imports nothing from Qt; the Composer's
``Recipe`` objects are made from it in :mod:`talkpipe_agents.composer`.
"""

from __future__ import annotations

from typing import NamedTuple


class AgentRecipe(NamedTuple):
    """A named ChatterLang script and what it is for, as the Composer's
    ``Recipe`` takes them."""

    name: str
    summary: str
    script: str


ANSWER_WITH_TOOLS = AgentRecipe(
    "Agent: answer with tools",
    "An agent answers each question with tools instead of guessing: a "
    "calculator, today's date and the days between two dates. The answer "
    "is set beside the question, and both are printed.",
    """INPUT FROM echo[data="What is 17.5% of 2,480?|How many days are there from today to 2027-01-01?|What day of the week is 2027-03-14?", delimiter="|"]
| toDict[field_list="_:question"]
| llmAgent[field="question", set_as="answer", tools=["calculator", "current_time", "days_between", "think"], max_turns=6, system_prompt="Answer with the tools, never from memory: work out every number and date with them. Answer in one short sentence."]
| formatItem[field_list="question:Question,answer:Answer"]
| print""",
)

RULE_AS_TOOL = AgentRecipe(
    "Agent: a rule of your own as a tool",
    "scriptTool turns a short ChatterLang script into a tool: here the "
    "office's mileage rate (0.42 per km, with a 5.00 minimum per trip). The "
    "agent reads each expense claim, calls the tool for every trip in it "
    "and adds the amounts up with the calculator. Change the rate in the "
    "tool's script. The tool is a step of its own, first on the canvas; a "
    "notice in the Output that the input box is empty is about that step, "
    "and the workflow has run.",
    """scriptTool[name="mileage_allowance", description="The allowance for one trip, in euros, at the office rate: 0.42 per km and never less than 5.00. Pass the distance of one trip in km, as a number.", script="| cast[cast_type='float'] | lambda[expression='round(max(5.0, 0.42 * item), 2)']"];
INPUT FROM echo[data="Two trips to the Delft site, 38 km each, and one to the airport, 71 km.|A 6 km trip to the post office.", delimiter="|"]
| toDict[field_list="_:claim"]
| llmAgent[field="claim", set_as="allowance", tools=["mileage_allowance", "calculator"], max_turns=8, system_prompt="You work out mileage allowances. Call mileage_allowance once for every trip in the claim, then add the amounts with calculator. Reply with the total in euros and how it is made up, in one sentence."]
| formatItem[field_list="claim:Claim,allowance:Allowance"]
| print""",
)

CHECK_A_PAGE = AgentRecipe(
    "Agent: check a web page and keep what answers",
    "The findings loop: the agent fetches the page named in the question, "
    "every passage it finds is judged against the question by the model, "
    "and only the ones that help are kept. The answer is built from those, "
    "and a note says what was kept and how the run ended. It needs the "
    "network.",
    """INPUT FROM echo[data="What does https://peps.python.org/pep-0020/ say about errors?"]
| toDict[field_list="_:question"]
| llmAgent[field="question", set_as="answer", findings_as="findings", judge=True, tools=["fetch_url_findings"], max_turns=6, max_seconds=180, system_prompt="Answer from the pages you fetch, not from memory, and quote them where you can, in plain quotation marks without reference marks."]
| formatItem[field_list="question:Question,answer:Answer,findings.note:Findings"]
| print""",
)

SEARCH_YOUR_DOCUMENTS = AgentRecipe(
    "Agent: search your documents",
    "Like Ask your documents, but an agent searches: findingTool turns a "
    "search of the index that Index documents for search builds into a "
    "tool, the first search is made with your question, and the agent "
    "searches again with other words until the judged findings answer it. "
    "It asks for your question when it runs, and uses the embedding and "
    "language models set in Edit ▸ Settings. The tool is a step of its own, "
    "first on the canvas; a notice in the Output that the input box is "
    "empty is about that step, and the workflow has run.",
    """findingTool[name="search_docs", description="Search the indexed documents. Pass a short query in the words the documents would use; each result is a passage of one document.", script="| llmEmbed | searchLanceDB[path='./my_index', table_name='docs', limit=5]"];
INPUT FROM askText[label="Your question about the documents"]
| toDict[field_list="_:question"]
| llmAgent[field="question", set_as="answer", judge=True, first_tool="search_docs", tools=["search_docs"], max_turns=10, system_prompt="Search at most three times, then answer. Answer from the documents you find with search_docs. Name each document you used in words, as in (from garden.md), not with reference marks. If the documents do not answer the question, say so."]
| lambda[field="answer", expression="item or 'No answer: the agent used up its model calls searching, which usually means the documents do not say. Ask in other words, or raise max_turns on the llmAgent step.'"]
| print""",
)

TRIAGE_AND_ASK = AgentRecipe(
    "Agent: sort tickets, asking when unsure",
    "An agent routes each support ticket to a team. When a ticket could go "
    "to more than one, it asks you with ask_user, which the Composer shows "
    "as a question to answer; a run nobody attends lets it decide. The "
    "result builds up in a table on the Dashboard. To sort your own "
    "tickets, replace the echo step with readTable on your file.",
    """INPUT FROM echo[data="I was charged twice for my March invoice.|I cannot log in since I changed my email address, and my last invoice went to the old one.|The export button crashes the app.", delimiter="|"]
| toDict[field_list="_:ticket"]
| llmAgent[field="ticket", set_as="team", tools=["ask_user"], max_turns=4, system_prompt="Route the support ticket to one team: billing, accounts or engineering. If it could belong to more than one, ask the user which team with ask_user: quote the ticket in your question and name the choices. Reply with the team's name only."]
| showTable[field_list="ticket,team", title="Tickets"]
| extractProperty[property="team"]
| print""",
)

#: Every recipe, in the order the Recipes tab lists them.
AGENT_RECIPES: tuple[AgentRecipe, ...] = (
    ANSWER_WITH_TOOLS,
    RULE_AS_TOOL,
    CHECK_A_PAGE,
    SEARCH_YOUR_DOCUMENTS,
    TRIAGE_AND_ASK,
)
