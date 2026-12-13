# The findings loop

*Part of the [talkpipe-agents](../README.md) documentation. Read
[Tools and skills](tools-and-skills.md) first; this page builds on the
tool registry and `scriptTool`.*

Many agents gather before they answer: they call a search, a lookup, a
calculation, a fetch, one result at a time, until they know enough. Any
one call may or may not help. If the model has to sort the useful
results from the rest on its own turns, it spends a turn on every
decision and can skip deciding altogether. The findings loop moves that
work into the agent loop:

```
tool → findings → judge → session → reply to the model
```

- A **finding tool** returns *findings* (pieces of information) rather
  than prose. It knows nothing about the loop.
- After each call, and before the model sees the result, a **judge**
  (one batched model call) decides keep or ignore for every new
  finding and grades its relevance from 1 to 5. It judges against the
  question and against what this call was `looking_for`; the default
  is keep, and a finding is ignored only when it is off the question or
  repeats one already known nearly word for word.
- A per-question **session** accumulates the kept findings, best
  first, skips any it has already decided on, and enforces the stop
  rule. At `max_kept` a better-graded finding displaces the weakest
  kept one, so the list is the best N findings, not the first N.
- The model then reads a standard reply: the kept findings in full,
  one line per ignored finding with the reason, what is already known,
  and how many turns it has left. It chooses its next call from that,
  and ends the run by calling `enough_information`.

Turning it on is one parameter:

```
INPUT FROM "How tall is the Eiffel Tower, according to my notes?"
| llmAgent[source="ollama", model="gpt-oss", tools=["search_notes"], judge=True]
| print
```

`search_notes` is a finding tool from the complete example below. Save
that example as `findings_example.py` and the script runs with
`chatterlang_script --load-module findings_example.py --script '…'`.

## A complete example in Python

This example has three finding tools of different kinds: a search over
notes, a calculation, and a URL fetch. One agent with `judge=True`
answers from what they turn up:

```python
# findings_example.py
import urllib.request
from html.parser import HTMLParser

from talkpipe_agents import Finding, LLMAgent, finding_tool

NOTES = {
    "eiffel.md": "The Eiffel Tower in Paris is 330 metres tall including antennas.",
    "washington.md": "The Washington Monument in Washington, D.C. is 169 metres tall.",
    "bananas.md": "Bananas are botanically berries and grow in clusters called hands.",
}


@finding_tool
def search_notes(query: str, looking_for: str = "") -> list[Finding]:
    """Search my notes by keyword; returns the notes sharing a word with the query.

    Args:
        query: Keywords to search for.
        looking_for: What this search should find that the answer still lacks.
    """
    words = {w.lower().strip("?.,") for w in query.split() if len(w) > 3}
    return [
        Finding(text, label=name, source=name)
        for name, text in NOTES.items()
        if words & {w.lower().strip("?.,") for w in text.split()}
    ]


@finding_tool
def calculate(expression: str, looking_for: str = "") -> str:
    """Evaluate an arithmetic expression such as 330 / 169.

    Args:
        expression: The arithmetic expression.
        looking_for: What this calculation should establish.
    """
    if not set(expression) <= set("0123456789.+-*/() "):
        return f"cannot evaluate {expression!r}"
    return f"{expression} = {eval(expression):.4g}"  # digits and operators only


class _Text(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []

    def handle_data(self, data):
        if data.strip():
            self.parts.append(data.strip())


@finding_tool
def fetch_page(url: str, looking_for: str = "") -> Finding:
    """Fetch a web page and return its text.

    Args:
        url: The https:// URL to fetch.
        looking_for: What this page should supply.
    """
    request = urllib.request.Request(url, headers={"User-Agent": "findings-example"})
    with urllib.request.urlopen(request, timeout=20) as response:
        parser = _Text()
        parser.feed(response.read(200_000).decode("utf-8", "replace"))
    return Finding(" ".join(parser.parts)[:3000], label=url, source=url)


if __name__ == "__main__":
    agent = LLMAgent(
        source="ollama",
        model="gpt-oss",
        tools=["search_notes", "calculate", "fetch_page"],
        judge=True,
        progress=print,
    )
    question = "Using my notes, how many times taller is the Eiffel Tower than the Washington Monument?"
    [answer] = agent([question])
    print(answer)
    print([f.source for f in agent.last_outcome.findings])
```

Run it with `python findings_example.py`. The `__main__` guard lets
other code import the file just for its tools: the script above loads
it with `--load-module`, and the offline test at the end of this page
imports it. `progress=print` shows the trace as the agent works. A run
looks like this (abridged):

```
agent → search_notes({'looking_for': 'height of Eiffel Tower', 'query': 'Eiffel Tower height'})
agent · keep f1 (eiffel.md) — Provides the height of the Eiffel Tower (330 m) … Kept 1 finding(s), at most 10. 7 of 8 turns left.
agent ← search_notes: 1 finding(s), kept 1, ignored 0. Kept 1 finding(s), at most 10. 7 of 8 turns left.
agent → search_notes({'looking_for': 'height of Washington Monument', 'query': 'Washington Monument height'})
agent · keep f2 (washington.md) — Provides the height of the Washington Monument (169 m) … Kept 2 finding(s), at most 10. 6 of 8 turns left.
agent → calculate({'expression': '330 / 169', 'looking_for': 'ratio of Eiffel Tower height to Washington Monument height'})
agent · keep f3 (calculate) — Provides the computed ratio of 1.953 … Kept 3 finding(s), at most 10. 5 of 8 turns left.
agent → enough_information({'reason': 'The kept findings provide both heights and the calculated ratio, enough to answer the question.'})
Agent judged it had enough to answer (The kept findings provide both heights and the calculated ratio, enough to answer the question): kept 3 findings after 3 calls, ignored 0.
```

After the answer, the last line printed is the kept findings' sources,
`['eiffel.md', 'washington.md', '']`. The empty one is the
calculation: `calculate` returns a plain string, which becomes a
finding labelled with the tool's name but with no source. Return a
`Finding` or a dict with a `source` (as `search_notes` does) when the
answer should be able to cite it.

The question says "my notes" so the agent starts with `search_notes`.
Asked without it, gpt-oss sometimes reads Wikipedia with `fetch_page`
instead, and a 3000-character slice of a page rarely holds the height.

Each kept line is the judge's decision, made inside the loop. The
countdown runs down with every turn the agent takes, and the last line
is the run's outcome, which `agent.last_outcome.note` also holds.

## Finding tools

`@finding_tool` turns an ordinary function into an agent tool and
registers it by name, the way `register_agent_tool` does. As with any
tool, the docstring describes the tool to the model and the type hints
give its schema. The function can return:

- `Finding` objects;
- strings (each one a finding labelled with the tool's name);
- dicts with `text` (or `content`), plus optional `label`, `source` and
  `key` (other keys go to `meta`);
- talkpipe `SearchResult`s, or dicts shaped like one (`doc_id`,
  `score`, `document`), through `Finding.from_search_result`.

It can return one of these or a list of them. A `Finding` has:

| Field | Meaning |
|---|---|
| `text` | what the judge and the agent read |
| `label` | a title, file name or URL; names the finding in the trace and the "already known" notes |
| `source` | where it came from; the answer cites it |
| `key` | its identity across calls, so the same finding returned twice is decided only once; defaults to a hash of `text` (a search hit's `doc_id`) |
| `meta` | anything else; a search hit's original `SearchResult` is kept as `meta["result"]` |

A finding tool may take a `looking_for` argument. This is a
convention, not a requirement: the model says in one phrase what the
call should find that the answer still lacks, and the judge keeps a
finding that supplies exactly that, even if it is not the whole
answer. Once the run is over (the agent has said it has enough, the
maximum is kept, or the time budget is spent), the tool refuses
further calls without running the function.

`@finding_tool(min_score=0.4)` sets a score floor: results whose
`Finding.search_score` (a search hit's score, or a numeric `meta["score"]`)
is under it are left out before the judge sees them, and the model is
told how many were — so a search whose best hit is weak costs no judge
call, and the model knows to try other terms rather than reading "no
results" as "nothing exists". Findings with no score always pass. The
scale is the tool's (a vector search's similarity is not a keyword
search's BM25 score), which is why the floor belongs with the tool and
not with the session.

Outside the loop, a finding tool is still an ordinary tool. Given to an
agent without `judge=True`, its findings come back as numbered text.

## Finding tools in chatterlang

`findingTool` is `scriptTool` for findings. Each item the script emits
becomes a finding. With it, adding a tool is a script edit, with no
Python:

```
findingTool[name="read_page",
            description="Fetch a web page by its https:// URL and return its text, in passages.",
            input_description="The https:// URL of the page to read.",
            script="| downloadURL | htmlToText | splitText[criteria=1500]"];
INPUT FROM "According to https://www.iana.org/help/example-domains what are example.com and example.net for?"
| llmAgent[source="ollama", model="gpt-oss",
           tools=["read_page", "enough_information"], judge=True]
| print
```

Each 1500-character passage of the page is judged separately, so only
the passages that help reach the answer. The items the script emits
take the same shapes a `@finding_tool` function may return: a string
is a finding labelled with the tool's name and no source, while a dict
with `text` and, optionally, `label`, `source` and `key` names its
finding, so the trace and `last_outcome` can tell findings apart.

The tool takes `text`, which is fed to the script as its input
stream, and `looking_for`, which goes to the judge. Like `scriptTool`,
the tool is registered when the script compiles, and each call runs a
fresh instance of the script. `min_score=` gives it a score floor, as
for `@finding_tool`, for a script that emits search results.
`make_finding_tool(name, description, script, min_score=…)` builds the
same tool from Python.

## The file and web tools as finding tools

Three of the shipped tools have finding variants, so a question over a
folder of documents or the web gets the loop with nothing to write:
`read_file_findings` returns a file in passages (at most 1000 characters
each, `passage_chars`, cut at paragraph breaks where there are any),
`fetch_url_findings` does the same for an http(s) page, and
`search_files_findings` returns one finding per file with a match,
holding its matching lines as `line: text`. Each passage or file is
judged on its own, a passage or file already seen is "already known"
rather than sent again, and the finding's `source` is the path or URL
for the answer to cite. They read and fetch exactly as `read_file`,
`search_files` and `fetch_url` do (the same formats, the same bounds)
and take `looking_for` like any finding tool; the plain tools stay for
an agent that wants the text itself.

```
INPUT FROM "What do the notes in ./docs say about the backup schedule?"
| llmAgent[source="ollama", model="gpt-oss",
           tools=["search_files_findings", "read_file_findings"], judge=True]
| print
```

## A search index before the agent asks

A talkpipe search can also feed the model before it calls any tool.
`SearchMemoryStore` wraps a `TextSearchable` (anything with
`text_search(query, limit)`, such as a `WhooshFullTextIndex`) or a
callable taking the query and a result limit (for a vector index: embed
the query, call its `vector_search`) as a [Strands memory
store](https://strandsagents.com/latest/documentation/docs/user-guide/concepts/agents/memory/).
Given to `llmAgent` or `AgentChat` as `memory=` (from Python; one
store, a list, or a `MemoryManager` configured by hand), the store is
searched with each item (each message, in a chat) and the hits are put
before the model in a `<memory>` block, without a tool call and without
entering the conversation history. Each entry carries the hit's label
and source with its text, so the model can cite them. The manager's own
`search_memory` tool is left off, so what the agent searches for itself
still goes through its finding tools and the judge: the index answers
the plain question up front, and the loop is for what that misses.
`max_search_results` (default 5) and `min_score` (a floor on the hit's
score, as for finding tools) bound what is injected.

```python
from talkpipe.search.whoosh import WhooshFullTextIndex

from talkpipe_agents import LLMAgent, SearchMemoryStore

index = WhooshFullTextIndex("notes.idx")
step = LLMAgent(
    source="ollama", model="gpt-oss", judge=True, tools=["search_files_findings"],
    memory=SearchMemoryStore(index, name="notes", min_score=1.0),
)
```

`notes.idx` is an index that already exists, filled by talkpipe's
indexing segments or with the index's own `add_document`; opening a
path that holds none stops with `Fields must be provided when creating
a new index`. Two things decide whether the store finds anything:

- **The whole message is the query.** talkpipe's full-text indexes
  (`WhooshFullTextIndex`, `SQLiteFullTextIndex`) return only documents
  that contain every word of it, so a question written as a sentence
  ("When is the car registration due?") usually finds nothing where the
  keywords alone ("car registration") would. Nothing is injected then,
  without a warning, and the agent is left to its tools. For questions
  in plain language, pass a callable instead: one that searches a vector
  index, or one that reduces the message to keywords before calling
  `text_search`.
- **`min_score` is on the index's own scale**, which differs between
  index types and from one collection to the next. Print the scores of a few
  searches (`index.text_search("car registration", 5)`) before choosing
  a floor; leave it out to inject every hit.

## A first call before the agent

Many questions are answered by the first call: a search for the
question itself finds what is needed, and an agent run on top only
costs turns. `first_tool` names a finding tool to call with the
question before the agent's first turn. The tool runs, its findings are
judged exactly as a call from inside the loop would be, and then:

- when the judge's verdict is that what it kept answers the question,
  the run has enough (the trace says `enough information, by the
  judge's verdict`, the outcome's `ending` is `judge_enough`) and the
  agent is told to answer from the kept findings at once, without
  searching: one tool call, one judge call, one model turn;
- otherwise the agent opens on the call's reply and the judge's
  `missing` phrase, told not to repeat that call, so its turns go to
  the gap.

```
INPUT FROM "How tall is the Eiffel Tower, according to my notes?"
| llmAgent[source="ollama", model="gpt-oss", tools=["search_notes"], judge=True,
           first_tool="search_notes"]
| print
```

The question is passed as the tool's first parameter (`query` above).
A tool that fails is traced and the agent starts as if nothing had
been called. The pieces are available on their own:
`JudgeFindings.seed(tool, findings, args=…)` judges findings a host
obtained itself and ends the session on the verdict
(`FindingsSession.accept_verdict`), and
`FindingsSession.opening_prompt(reply, tool=…)` writes the agent's
first message for either case (or, without a reply, for a run where
nothing has been called yet). An application that answers in a step
of its own, from the kept findings, skips the agent entirely when
`accept_verdict` returns true; talkpipe-vault's agent search does so.

The judge's `enough` is advice when the agent runs and a decision here,
which is why it is derived from the judge's list of the facts the answer
needs rather than taken from the model: a judge asked only "is this
enough?" says yes whenever every chunk it saw was relevant, and turns
multi-step questions into single-search answers. Whether the list is
strict enough for a given model is still the application's call to
measure.

## `llmAgent` parameters

| Parameter | Default | Meaning |
|---|---|---|
| `judge` | `False` | `True` runs the loop and judges with the agent's own model and source; from Python, a `FindingsJudge` (or `ScriptedJudge`) to judge with instead |
| `findings` | `False` | runs the loop without a judge: the agent sees every finding with an id and decides itself with `keep_finding` / `ignore_finding`. Each of those calls takes a turn, so raise `max_turns` (default 8) for more than a couple of findings. `judge` wins when both are set |
| `max_kept` | `10` | the most findings one item may keep. This is a backstop, not a goal: once it is reached, a finding the judge grades above the weakest kept one displaces it, the other relevant ones are passed over, and the run is over |
| `question_field` | — | the property holding the question findings are judged against (default: the prompt) |
| `findings_as` | — | sets the run's `FindingsOutcome` on the item, which must be a dict (see below) |
| `hooks` | — | from Python: more [Strands hook providers](https://strandsagents.com/latest/documentation/docs/user-guide/concepts/agents/hooks/) for every agent |
| `memory` | — | from Python: Strands memory stores (a `SearchMemoryStore`, say), singly or as a list, searched with each item and put before the model without a tool call; or a `MemoryManager` (see above) |
| `first_tool` | — | with the loop on: a finding tool to call with the question before the agent's first turn, judged first (see above) |

`max_seconds` (an `llmAgent` and `AgentChat` parameter, not only the
loop's) is the wall-clock budget per item: once spent, every further
tool call is refused and the model is told to answer from what it has.
With the loop on, the outcome then says the run "hit its N-second time
budget" unless the agent had already said it had enough; `max_turns`
stays the hard cap on turns.

The loop, `findings_as` and `hooks` are `llmAgent`'s; `AgentChat` has
none of them (it does take `memory`). The loop judges only what finding tools return: with no
finding tool among `tools`, there is nothing to judge, and each item
ends "stopped without saying it had enough" with nothing kept.

`findings_as` (like `set_as`) needs dict items. In chatterlang, turn a
prompt into one first and name its field:

```
INPUT FROM "How tall is the Eiffel Tower, according to my notes?"
| toDict[field_list="_:question"]
| llmAgent[source="ollama", model="gpt-oss", tools=["search_notes"], judge=True,
           field="question", set_as="answer", findings_as="outcome"]
| print
```

With the loop on, `llmAgent` does four things:

- It appends the protocol (how to use `looking_for` and when to call
  `enough_information`) to the system prompt.
- It adds `enough_information` to the tools if it is not already there
  (plus `keep_finding` and `ignore_finding` with `findings=True`).
- It starts a fresh session for every item, even with
  `multi_turn=True`.
- It appends the turn countdown to every tool reply, including replies
  from tools that are not finding tools. The countdown is counted
  against `max_turns`.

The agent's final reply is its answer, written from the kept findings,
as the protocol asks.

`enough_information` is refused while nothing is kept: there would be
nothing to answer from. When a question cannot be answered from what
the tools find, the agent says so instead.

### The outcome

After each item, `last_outcome` holds a `FindingsOutcome`:

- `findings`: the kept `Finding`s, best first: by the judge's grade,
  ties in keep order. A finding kept without a grade (by hand, or by a
  judge whose reply gave none) ranks as the default grade, 3, so a run
  without grades keeps in arrival order;
- `note`: one line saying how the run ended: it judged it had enough,
  filled the maximum, hit its time budget, hit the turn cap, found
  nothing relevant to keep, stopped without saying it had enough, or
  stopped with an error;
- `ending`: the same as a code, for an application that words the note
  itself: `judge_enough` (the first call's findings answered it, by the
  judge's verdict, with no agent turn), `enough`, `capacity`, `timeout`,
  `turn_cap`, `nothing_relevant`, `undecided` or `error`
  (`talkpipe_agents.findings.ENDINGS` maps each to its words);
- `trace`: every progress line;
- `sufficient` and `missing`: the judge's last verdict on what is kept,
  whether it would answer the question (`None` when the judge gave
  none) and what the answer still lacks — derived from the judge's list
  of the facts the answer needs when it gave one (see
  [The pieces](#the-pieces-for-use-elsewhere));
- `error` and `undecided`.

### Answering with talkpipe's RAG segments

Instead of the agent's own reply, you can answer from the kept findings
with talkpipe's RAG stages, like any retrieval. `Finding.to_search_result()`
gives back the original `SearchResult`, or builds one from the
finding's text, label and source. The lines below continue the
complete example's `__main__` block, where `agent` and `question` are
defined:

```python
    from talkpipe.llm.chat import LLMPrompt
    from talkpipe.pipelines.basic_rag import AppendRAGSources, ConstructRAGPrompt

    answer = (
        ConstructRAGPrompt(prompt_directive="Answer the question.",
                           background_field="_background", content_field="question",
                           set_as="prompt")
        | LLMPrompt(source="ollama", model="gpt-oss", field="prompt", set_as="partial")
        | AppendRAGSources(partial_answer_field="partial", set_as="answer")
    ).as_function(single_in=True, single_out=True)

    outcome = agent.last_outcome
    result = answer({"question": question,
                     "_background": [f.to_search_result() for f in outcome.findings]})
    print(result["answer"])
```

The background goes in the field `_background` because that is the
field `AppendRAGSources` reads its sources from; under any other name
the answer comes back with no sources appended. With it, the answer
ends with a `Sources:` list: `eiffel.md`, `washington.md` and
`calculate`. The calculation has no source (a plain-string finding has
none), so `AppendRAGSources` lists it by its label, the tool's name.

## The pieces, for use elsewhere

Each part also works on its own, so the loop can be carried into
another system with different tools:

- **`FindingsSession(question, max_kept=…, max_turns=…, max_seconds=…,
  tell=…)`** holds one question's state. It provides `register` (short ids `f1`,
  `f2`, …, deduplicated by key), `apply` (keep or ignore, with the
  judge's grade), `kept` (best first), `ignored`, `notes`,
  `known_notes()`, `seen_keys()`, `score_of`, `displaceable_by` (at
  capacity, the weakest kept finding a grade would displace),
  `declare_enough`, `note_verdict` / `verdict_note` (the judge's view
  of what is kept, as recorded and as told to the model),
  `accept_verdict` (end the run on that view), the `guard`
  that finding tools enforce, `note_turn`
  / `turns_left` / `turns_note()`, `timed_out`, `reply(...)` (the standard tool
  reply, including which findings a call displaced), `opening_prompt(...)`,
  `ending(...)` and `outcome(...)`. The
  `stop_instruction` argument sets what the agent is told once the run
  is over. The default tells it to answer from the kept findings; an
  application that answers in a later step can tell it to reply `done`.
- **`FindingsJudge`** is the judge. Its `judge(findings, question,
  looking_for, known, seen)` returns `Judgement`s in order. The model
  is any agent model source; `generate=` (prompt in, reply text out)
  replaces it, and subclasses can override `decide`. Replies are read
  leniently by `parse_judgements`: JSON bare, fenced or in prose, a
  bare list, or one `<id> <keep|ignore> <reason>` line per finding.
  Each JSON decision may carry a `score`, the 1-to-5 relevance grade
  the prompt asks for; a reply without grades reads as before, and its
  decisions rank as the default grade. The reply's object may also
  carry the judge's verdict on the whole. The prompt asks for it as a
  list of *needs*, `needed`: the facts a complete answer needs — the
  fact asked for, every fact it depends on that the question refers to
  without stating (which particular thing is meant, its kind, the value
  recorded for it), and each condition the question sets — each with
  `found`, the id of the kept finding that states that fact about the
  particular thing asked, or `null`. The verdict is then derived in
  code, not taken from the model: `enough` only when every need is
  found, `missing` the facts that are not. This is what stops a judge
  from waving a question through because every chunk it saw was
  relevant: a finding about a kind of thing (what a class of openers
  supports) does not state which kind this one is, and the list makes
  that gap explicit. A reply without the list may still say `enough`
  and `missing` in prose, which is read as before; `parse_verdict`
  reads all of it (`Verdict.needs`), and `judge` returns it on its list
  as `needs`, `enough` and `missing` (`None` and `""` when the reply
  gave none). The session keeps the list across calls (`session.needs`,
  ids `N1`, `N2`, …): the judge is shown it on every later call, to
  mark what a new finding now states and to add facts the kept findings
  reveal the answer depends on, and a need counts as covered only while
  the finding that states it is kept. The session passes the verdict
  on: the tool reply lists the needs and their coverage, tells the model
  what the judge finds missing, or to call `enough_information` when
  every need is covered, and the outcome carries it as `sufficient` and
  `missing`. The agent still decides; the verdict is advice, except for
  a call judged before the agent (`first_tool`), which the verdict ends.
  Some models ignore a requested output format, so schema-guided
  generation alone is not enough. A reply cut off mid-JSON by the
  model's output limit still yields the decisions that are complete,
  and the findings a reply left undecided — cut off or skipped — are
  asked about again on their own, under the same labels (`retries`,
  default 1); `batch_size` judges at most that many findings per model
  call, for a model whose replies get long. When the model call fails,
  or a finding is still undecided after the retries, the finding is
  kept with a `not judged: …` reason and the run goes on. A model that cannot be built at all (no
  model configured, an unknown source, a missing provider extra) raises
  instead, since every judgement would fail the same way.
- **`judgeFindings`** is the same judge as a segment, for pipelines
  without an agent:

  ```
  | judgeFindings[source="ollama", model="gpt-oss", findings_field="hits",
                  question_field="question", drop_ignored=True]
  ```

  Like `llmAgent`, it falls back to the configured default model when
  `source`/`model` are left out.

  The findings field holds a list in any of the shapes a finding tool
  may return (strings, dicts with `text`, `Finding`s, search results).
  It sets `judged` to `{"finding", "keep", "reason", "score"}` dicts
  (`score` is the grade, or `None` when the model gave none), or, with
  `drop_ignored`, to the kept findings only.
- **`JudgeFindings(session, judge)`** is the Strands hook provider.
  Install it on any Strands `Agent`, together with your finding tools
  and `enough_information`, and the loop runs there (add
  `talkpipe_agents.Deadline(max_seconds)` to the hooks for the time
  budget; it is what `llmAgent` installs behind `max_seconds`). Without a judge,
  findings are registered and shown undecided. `session_of(tool_context)`
  gives any other tool the running session, to look a finding up by id
  or add a line to the trace. `llmAgent` also tells
  the model how the loop works, in its system prompt; a bare agent
  needs the same text, `talkpipe_agents.findings.FINDINGS_PROTOCOL`
  (`FINDINGS_PROTOCOL_UNJUDGED` without a judge), or it may answer
  without calling a tool:

  ```python
  from strands import Agent

  from talkpipe_agents import (
      FindingsJudge, FindingsSession, JudgeFindings, build_agent_model,
      enough_information,
  )
  from talkpipe_agents.findings import FINDINGS_PROTOCOL

  from findings_example import search_notes

  question = "How tall is the Eiffel Tower, according to my notes?"
  session = FindingsSession(question, max_kept=5, max_turns=6)
  agent = Agent(
      model=build_agent_model("ollama", "gpt-oss"),
      system_prompt="You are a helpful assistant.\n\n" + FINDINGS_PROTOCOL,
      tools=[search_notes, enough_information],
      hooks=[JudgeFindings(session, FindingsJudge(source="ollama", model="gpt-oss"))],
      callback_handler=None,
  )
  print(agent(question))
  print(session.outcome().note)
  ```

## Testing it offline

`talkpipe_agents.testing.ScriptedJudge` decides by label instead of
asking a model. Pair it with the [scripted model](testing.md) and the
whole loop runs offline:

```python
# test_findings_example.py — next to findings_example.py
from talkpipe_agents import LLMAgent
from talkpipe_agents.testing import ScriptedJudge

import findings_example  # noqa: F401  (registers search_notes)


def test_answers_from_the_kept_note(scripted_model):
    scripted_model.call("search_notes", query="Eiffel Tower height")
    scripted_model.call("enough_information", reason="have the height")
    scripted_model.say("330 metres.")
    judge = ScriptedJudge(keep={"eiffel.md"})
    step = LLMAgent(source="scripted", model="any", tools=["search_notes"], judge=judge)

    assert list(step(["How tall is the Eiffel Tower?"])) == ["330 metres."]
    assert [f.label for f in step.last_outcome.findings] == ["eiffel.md"]
    assert judge.batches == [["eiffel.md"]]
```

`ScriptedJudge(keep=...)` takes either the labels to keep, or a
callable that is given each `Finding` and returns `True`/`False`,
`(keep, reason)` or `(keep, reason, score)`, the last to test grading
and displacement at `max_kept`. `error=` makes every judgement fail, for testing the
keep-everything fallback. `batches` and `prompts` record what each
judgement was shown. To test the JSON or prose parsing as well, use
`judge=True`: the judge then asks the scripted model, so script its
reply as a `.say(...)` right after the tool call it judges.
