# Examples

Two kinds of example, all of which read the three short notes in
[`docs/examples/notes`](examples/notes):

- **Agent steps in a pipeline**: scripts that put `llmAgent` to work on
  questions a model alone gets wrong (arithmetic, dates, your own files).
- **Building pipelines with the Agent pane**: what to type into the
  ChatterLang Composer's Agent pane to build and change a workflow.

Run them from the root of a clone of this repository, so that the
relative path `docs/examples/notes` points at the notes, or put your own
notes in a folder of that name.

More workflows with an agent in them, on sample data that needs no files
of your own, are in the Composer's Recipes tab once the package is
installed: see [Recipes](composer.md#recipes).

## The model

The examples leave `source` and `model` out, so they use talkpipe's
configured default. No particular model is required: everything here
works with any provider's model that can call tools. How well it works
depends on the model's size, and on which half of the page you are in:

- **Agent steps in a pipeline** (the first five examples) ask a model to
  call one or two tools. A small model does that well.
- **The Agent pane** asks a model to build a whole workflow: find the
  components, set their parameters, connect the fields. A small model
  does that less reliably: now and then it leaves the canvas empty,
  reads a field the items do not have, or builds an answer step with no
  search in it. Use a large model for the pane.

Measured with OpenAI's gpt-oss through Ollama, in two sizes: the 120B
model as `gpt-oss:120b-cloud` (Ollama's cloud copy; `gpt-oss:120b` when it
runs on your own server), 20 runs of each example, and the 20B model as
`gpt-oss`, 5 runs of each. The two figures for the pane are with default
models configured and with none (see
[How these examples are tested](#how-these-examples-are-tested)):

| Example | gpt-oss 120B | gpt-oss 20B |
|---|---|---|
| The five pipeline examples | 20 of 20 each | 5 of 5 each |
| Pane 1: count the words | 20 of 20, 20 of 20 | 3 of 5, 5 of 5 |
| Pane 2: an agent in the workflow | 20 of 20, 20 of 20 | 5 of 5, 4 of 5 |
| Pane 3: summarize each note | 20 of 20, 20 of 20 | 5 of 5, 4 of 5 |
| Pane 4: index the notes, then ask | 20 of 20, 20 of 20 | 4 of 5, 4 of 5 |

So the larger model built every workflow right in every run, and the
smaller one got about one pane run in six wrong (34 of 40). Figures like
these move from day to day with a hosted model: the pane tells the agent
what is wrong with a workflow as it builds it and sends it back once to
anything it leaves standing, which is what keeps them steady. These are
two models from one family, not a ranking: with another provider, pick
its large tool-calling model for the pane and expect similar. The
settings for the larger one:

```bash
export TALKPIPE_DEFAULT_MODEL_SOURCE=ollama
export TALKPIPE_DEFAULT_MODEL_NAME=gpt-oss:120b-cloud
# only for an Ollama server on another machine:
export TALKPIPE_OLLAMA_SERVER_URL=http://my-server:11434
```

The same two settings can go in `~/.talkpipe.toml` as
`default_model_source` and `default_model_name`, or in the Composer's
Edit ▸ Settings. To see each tool call as it happens, add
`--logger_levels talkpipe_agents:INFO` to `chatterlang_script`.

## Agent steps in a pipeline

Save a script in a file, say `example.tp`, and run it with
`chatterlang_script --script example.tp`.

### 1. Arithmetic and dates, done by tools

A model asked "how many days from June 2 to September 15" often answers
from memory and is off by a day or two. Give it `calculator` and
`days_between` and it works the answer out instead:

<!-- check: arithmetic -->
```
INPUT FROM echo[data="How many days are there from 2026-06-02 to 2026-09-15?|What is 18% of 2480?|I save 125 a week. How many whole weeks until I have 3000?", delimiter="|"]
| llmAgent[tools=["calculator", "days_between"],
           system_prompt="Answer with the number first, then one short sentence. Use the tools for every calculation."]
| print
```

```
105 days. That is the span from June 2, 2026 to September 15, 2026.
446.4 – that's 18% of 2,480.
24 weeks. That is the smallest whole number of weeks to reach at least 3000.
```

`echo` splits its data on `delimiter`, so each question is one item, and
each item gets an agent of its own. The tools are named in `tools=` and
nothing else is available to the agent.

### 2. Questions about your own notes

The file tools are read-only: `list_files` lists a folder,
`search_files` finds the files that contain some words, and `read_file`
reads one. With them the agent looks the answer up instead of guessing:

<!-- check: notes -->
```
INPUT FROM "When is my dentist appointment, and who is it with?"
| llmAgent[tools=["list_files", "search_files", "read_file"],
           system_prompt="You answer questions from the notes in the folder docs/examples/notes. Look in the notes before you answer, and say which file the answer came from."]
| print
```

```
Your dentist appointment is on April 14, 2026 at 09:00, with Dr. Okafor.
(Answer taken from docs/examples/notes/health.md.)
```

The system prompt says where the notes are and asks for the file the
answer came from, so you can check it.

### 3. A list of questions, answered side by side

Most talkpipe segments can read one field of an item (`field`) and store
their result in another (`set_as`), so the rest of the item travels on.
Here each question becomes a dictionary, the agent's answer is stored
next to it, and `formatItem` prints both:

<!-- check: side_by_side -->
```
INPUT FROM echo[data="When does the Lisbon trip start?|What is the hotel confirmation number?|How many days are there from the flu shot to 2026-12-01?", delimiter="|"]
| toDict[field_list="_:question"]
| llmAgent[field="question", set_as="answer",
           tools=["list_files", "read_file", "days_between"],
           system_prompt="You answer questions from the notes in the folder docs/examples/notes. Read the notes before you answer, and answer in one short sentence."]
| formatItem[field_list="question:Question,answer:Answer"]
| print
```

```
Question: When does the Lisbon trip start?
Answer: The Lisbon trip starts on 2026-06-02.
Question: What is the hotel confirmation number?
Answer: The hotel confirmation number is LX-4471.
Question: How many days are there from the flu shot to 2026-12-01?
Answer: There are 59 days between the flu shot (2026-10-03) and 2026-12-01.
```

The third question takes two steps: the agent reads the date of the flu
shot from the notes, then hands both dates to `days_between`. Swap
`formatItem` for `dumpsJsonl` to get JSON lines for another program.

### 4. A rule of your own, as a tool written in ChatterLang

`scriptTool` turns a short ChatterLang script into a tool. Here the
office's agreed exchange rate becomes a tool, so the agent converts with
that rate instead of one it remembers:

<!-- check: script_tool -->
```
scriptTool[name="eur_to_usd",
           description="Convert an amount in euros to US dollars at the agreed rate of 1.08. Pass the amount as a number.",
           script="| cast[cast_type='float'] | scale[multiplier=1.08]"];

INPUT FROM "My travel notes give a budget for the Lisbon trip. How much is that in US dollars?"
| llmAgent[tools=["list_files", "read_file", "eur_to_usd"],
           system_prompt="You answer questions from the notes in the folder docs/examples/notes. Use eur_to_usd for any conversion to dollars."]
| print
```

```
The budget for the Lisbon trip is 1,800 EUR, which is $1,944 at the
agreed rate of 1.08.
```

The `scriptTool` statement ends with `;` and comes first: it registers
`eur_to_usd` when the script is compiled, so the `llmAgent` after it can
name it. The tool's body is any pipeline: a lookup in a file, a search
of an index, a call to another model.

### 5. A Python function as a tool

From Python, any function with type hints and a docstring is a tool. The
docstring tells the model what the tool does and what each argument
means:

<!-- check: python_tool -->
```python
from talkpipe.pipe import io

from talkpipe_agents import LLMAgent

RATES = {"A": 4.50, "B": 6.75, "C": 9.90}  # dollars per kilogram


def shipping_cost(weight_kg: float, zone: str) -> str:
    """The cost of shipping a parcel, in dollars.

    Args:
        weight_kg: The parcel's weight in kilograms.
        zone: The destination zone: A, B or C.
    """
    rate = RATES.get(zone.strip().upper())
    if rate is None:
        return f"There is no zone {zone!r}; the zones are A, B and C."
    return f"{weight_kg * rate:.2f}"


questions = io.echo(
    data="What does it cost to ship 4 kg to zone B?|What does it cost to ship 12 kg to zone C?",
    delimiter="|",
)
agent = LLMAgent(
    tools=[shipping_cost],
    system_prompt="Answer in one sentence. Use shipping_cost for every price.",
)
for answer in (questions | agent)():
    print(answer)
```

```
Shipping a 4 kg parcel to zone B costs $27.00.
Shipping a 12 kg parcel to zone C costs $118.80.
```

The rates live in your code, where they can be tested and changed, and
the model decides when to call the function and with what. To use the
tool from a ChatterLang script instead, register it by name with
`register_agent_tool` (see [Getting started](getting-started.md)).

## Building pipelines with the Agent pane

Install the Composer with the `composer` extra and start it from the
folder that holds `docs/examples/notes`: the root of a clone of this
repository, or any folder with a copy of
[the three notes](examples/notes)
under that path. The requests below name the notes by that relative
path, and a workflow reads a relative path from the folder the Composer
was started in.

```bash
pip install "talkpipe-agents[composer]"
chatterlang_composer
```

(The pane needs talkpipe-agents 0.5.0 or later.)

The Agent pane is a tab on the right, beside Selected step and Recipes;
click it to bring it forward. Its top line names the model
it uses. To pick another, open **Agent settings**; empty fields follow
Edit ▸ Settings ([details](composer.md#agent-settings)). Type a request in
the box at the bottom and press Enter. The agent's steps scroll by as it
works, and the canvas changes as it edits. Every change can be undone
with Edit ▸ Undo.

The agent builds the workflow and checks that every step can be
created. It does not run it: press **Run** yourself, and the output
shows in the Output tab. If the run fails, the chat says so and a **Send
run to agent** button appears; one click gives the agent the run's
errors and asks it to fix them. Whatever the run printed also goes with
your next message, so you can say what is wrong with it without pasting.
When no component does what you want, the agent can offer to write a
step of your own, which you see and keep before it is used
([details](composer.md#asking-for-a-step)).

### 1. Count the words in each note

Type:

<!-- pane: words -->
```text
Build a workflow that lists the .md files in docs/examples/notes, reads each one, and prints each file's name with the number of words in it.
```

The agent looks up the components it needs and writes a pipeline such as:

```
INPUT FROM echo[data="docs/examples/notes/*.md"]
| listFiles[full_path=True]
| readtxt
| lambda[expression="item.source.split('/')[-1] + ': ' + str(len(item.content.split())) + ' words'"]
| print
```

**Run** prints:

```
health.md: 27 words
house.md: 28 words
travel.md: 24 words
```

The agent often prints each file's whole path
(`/home/you/docs/examples/notes/health.md: 27 words`), since that is
what the listing emits. "Only the file's name, not the whole path" as a
next message gives the lines above.

Then change it. Type:

<!-- pane: words_filter -->
```text
Only keep the notes that mention Lisbon.
```

The agent adds a filter, such as
`| lambdaFilter[expression="'Lisbon' in item.content"]`, after the step
that reads the files. Run again and only `travel.md: 24 words` is left.

### 2. Put an agent in the workflow

The pane can build workflows that use agents themselves. Start a **New
chat** and an empty canvas (File ▸ New opens one in a new tab), then type:

<!-- pane: questions -->
```text
Make a workflow where an agent that can use the calculator and days_between tools answers each of these questions, and prints each question with its answer: How many days are there from 2026-06-02 to 2026-09-15? What is 18% of 2480?
```

The result is close to example 3 above: the questions as dictionaries,
an `llmAgent` step with `field="question"`, `set_as="answer"` and the two
tools, and a step that prints both. Run it:

```
How many days are there from 2026-06-02 to 2026-09-15? => There are 105 days between June 2 2026 and September 15 2026.
What is 18% of 2480? => 18% of 2,480 is 446.4.
```

### 3. Summarize each note with a model

Again from a new workflow, type:

<!-- pane: summaries -->
```text
Build a workflow that reads each .md file in docs/examples/notes, has a language model write a one-sentence summary of it, and prints the file's name followed by the summary.
```

The agent uses `llmPrompt`, which falls back to the same configured
model, with `set_as` so the file's name stays on the item, and
`multi_turn=False` so each summary sees only its own note:

```
INPUT FROM echo[data="docs/examples/notes/*.md"]
| listFiles
| readtxt
| llmPrompt[field="content", set_as="summary", multi_turn=False,
            system_prompt="Summarize the note in one sentence."]
| fillTemplate[template="{title}: {summary}"]
| print
```

```
health.md: A dentist cleaning with Dr. Okafor on 2026-04-14 at 09:00, a flu shot on 2026-10-03, and a running club every Saturday at 08:00 by the river.
house.md: The car registration must be renewed by 2026-03-30, the furnace filter needs changing every 90 days, and Rossi Plumbing (555-0142) is the plumber.
travel.md: A Lisbon trip from 2026-06-02 to 2026-06-09 at Casa do Rio (confirmation LX-4471), with a budget of 1800 EUR.
```

Without `multi_turn=False`, `llmPrompt` keeps one conversation across
the items, so a later summary can draw on the earlier notes. The agent
usually sets it, not always; with three short notes the summaries tend
to come out right either way. If a run shows one note's facts in
another's summary, ask the agent to give each note an answer of its own.

### 4. Index the notes, then ask them a question

Two workflows: one that fills a vector database, and one that answers a
question from it (retrieval-augmented generation). Both need an embedding
model, and the second a chat model as well. The agent starts from the
Composer's own recipes (`list_recipes`, `get_recipe`) when one is close
to the request. Before it adds a step that
uses a model, the agent looks at your defaults (`get_default_models`). For
a kind that has one, it leaves the step's model and source out, so the
workflow follows your settings. For a kind that has none, it lists the
models your sources offer (`list_models`), picks one and sets it on every
step that needs it. It does not always say which: the model is in the
step's `model` parameter, and in the script it shows.

From a new workflow, type:

<!-- pane: rag_index -->
```text
Build a workflow that reads each .md file in docs/examples/notes and stores it with an embedding of its text in a vector database at /tmp/notes_index, replacing what the database held before. Print each file's name as it is stored.
```

With a default embedding model configured, the agent builds something
like:

```
INPUT FROM echo[data="docs/examples/notes/*.md"]
| listFiles
| readtxt
| llmEmbed[field="content", set_as="vector"]
| addToLanceDB[path="/tmp/notes_index", table_name="docs", overwrite=True,
               metadata_field_list="content,source,title"]
| print[field_list="title"]
```

Then type:

<!-- pane: rag_ask -->
```text
Now replace the workflow with one that answers the question "Who is my dentist and when is my next appointment?" from that database, using the notes it finds there as background for a language model, and prints the answer.
```

```
INPUT FROM echo[data="Who is my dentist and when is my next appointment?"]
| toDict[field_list="_:text"]
| ragToText[path="/tmp/notes_index", table_name="docs", content_field="text"]
| print
```

```
Your dentist is Dr. Okafor, and your next appointment, a cleaning, is on 2026-04-14 at 09:00 (health.md).
```

With no defaults configured, the same two requests give the same steps
with a model and a source set on them, for example
`llmEmbed[model="nomic-embed-text:latest", source="ollama", ...]`, and the
same embedding model in both workflows: an index can only be searched
with the model that filled it. For the chat model it picks the one the
pane itself runs on.

### Asking for changes

- **Select a step first** and the agent is told which one, so "change
  this to read PDF files" or "put the answer in a field called reply"
  needs no step name.
- **Ask about a failure.** After a run fails, "The run failed. Read its
  output and fix the workflow." has the agent read the Output tab
  (`get_output`) and repair what it finds. Name the output: asked only
  "Why did that fail?", the agent tends to answer from the workflow's
  steps without reading what the run printed.
- **Be specific about the output** ("print the name and the count",
  "one line per file"): the agent builds what you describe.
- Each change the agent makes is one undo step, and one request can take
  several (a rewritten workflow is one; a field renamed on three steps
  is three), so press Edit ▸ Undo until the canvas is as it was. **New
  chat** starts the conversation over without touching the canvas.
- The fourth walkthrough is the hardest for a model, and a small one
  gets the pane's workflows wrong more often ([The model](#the-model)). When a run
  fails, **Send run to agent** is the next step, not a rewrite of the
  request; when the agent keeps building it wrongly, a larger model is.

## How these examples are tested

`docs/examples/check_examples.py` runs every example on this page
against a live model, as written here. Each ChatterLang and Python
example is run by itself. Each pane example is typed into a real
(offscreen) Composer; the workflow it builds is run as you would run
it, and a run that fails is sent back with **Send run to agent**. The
script
checks every answer: the numbers and names above, and for the pane, that
the workflow builds without problems and prints what it should.

```bash
export TALKPIPE_DEFAULT_MODEL_SOURCE=ollama TALKPIPE_DEFAULT_MODEL_NAME=gpt-oss:120b-cloud
export TALKPIPE_DEFAULT_EMBEDDING_MODEL_SOURCE=ollama TALKPIPE_DEFAULT_EMBEDDING_MODEL_NAME=nomic-embed-text
python docs/examples/check_examples.py --repeat 20
python docs/examples/check_examples.py --only pane --no-defaults --repeat 20
```

For the pane it also checks how each workflow chooses its models: left
out where a default is configured, a model the provider lists where
none is, and one embedding model for an index and its search.
`--no-defaults` runs the pane examples as a user with no default models:
the agent keeps the configured chat model as its own, and the defaults
are taken away before it starts. A run can then fail on a weak model the
agent was free to pick; read such a failure for whether the workflow
itself is right.

A release is checked with the larger model of [The model](#the-model),
where every example must pass at least 95% of its runs. A smaller model
does not meet that for the pane; the table there says how far off it is.
Run one check at a time: every pane example clears the index folder of
the fourth walkthrough when it starts.

It prints a pass count per example, and the failures in full. The pane
examples need the `composer` extra. The offline test suite checks only
that every script on this page compiles (`tests/test_examples_doc.py`).
