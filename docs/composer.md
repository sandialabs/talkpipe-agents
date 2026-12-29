# In the ChatterLang Composer

talkpipe 1.5 comes with the ChatterLang Composer (`chatterlang_composer`),
a desktop app for building workflows by drag and drop. This package works
with it in three ways: its segments tell the Composer what they are for,
what they take and emit, and what they need; it adds an **Agent** pane, a
chat that builds and changes the workflow on the canvas and can write a
step of your own; and it adds [recipes](#recipes) with an agent in them to
the Recipes tab.

The package requires talkpipe 1.5.0 or later; the `composer` extra adds
the Composer itself:

```bash
pip install "talkpipe-agents[composer]"
chatterlang_composer
```

The `composer` extra is in talkpipe-agents 0.5.0 and later. 0.4 has none
(pip says so in a warning and installs no Composer), so upgrade an older
install: `pip install --upgrade "talkpipe-agents[composer]"`.

### Choosing a model

The Agent pane, the recipes and every step that uses a model need to know
which one. Set it once for all of them, in the Composer:

1. **Edit ▸ Settings**, on the **TalkPipe configuration** tab.
2. Choose `default_model_source`, type the provider (for a local
   [Ollama](https://ollama.com): `ollama`), and press **Save to file**
   to keep it, or **Set for this session** to try it.
3. Do the same for `default_model_name`, with a model that can call tools
   (with Ollama, one you have pulled, typed as `ollama list` shows it:
   `gpt-oss:latest`, say).
   Any tool-calling model runs the recipes and the agent steps. The
   Agent pane builds workflows, which takes a large model: with a small
   one it works, but it often builds a workflow wrongly or leaves the
   canvas empty. With gpt-oss, the 120B model (`gpt-oss:120b-cloud`, or
   `gpt-oss:120b` on your own server) got each walkthrough right at
   least 19 times in 20 and the 20B one (`gpt-oss:latest`) as few as 1
   in 5; the figures are under [The model](examples.md#the-model). To
   keep a small model for the steps and give the pane a large one, set
   the pane's own in [Agent settings](#agent-settings).
4. The recipes that search documents also need an embedding model:
   `default_embedding_model_source` and `default_embedding_model_name`
   (with Ollama, `nomic-embed-text` after `ollama pull nomic-embed-text`).

**Save to file** writes `~/.talkpipe.toml`, which every talkpipe command
reads; the same keys work there by hand and as environment variables (see
[Model providers](model-providers.md)). To use another model in the Agent
pane only, type it in the pane's own [Agent settings](#agent-settings).
With nothing set, the pane opens those settings and says so.

Without the extra, the segments work as before and the declarations
below still reach talkpipe's compiler and `talkpipe.catalog`; only the
Composer window and its Agent pane are missing. `chatterlang_composer`
then stops with the `pip install` that adds it.

## What the segments declare

All four segments are listed in the Composer's component list under
**Ask a language model**, each with a title that says what it does, and
are found by the words people use for it (*agent*, *tools*, *findings*):

| Segment | Listed as |
|---|---|
| `llmAgent` | Let an agent answer, using tools |
| `judgeFindings` | Judge findings against a question |
| `scriptTool` | Make a script a tool for an agent |
| `findingTool` | Make a script a finding tool for an agent |

What each takes and emits:

| Segment | Takes | Emits |
|---|---|---|
| `llmAgent` | text: the item, or its `field` (anything else is turned into text) | the answer, or the item with the answer under `set_as` |
| `judgeFindings` | an item with the findings, the question and the optional fields (each may be missing) | the item with the judgements under `set_as` (with `drop_ignored`, the kept findings) |
| `scriptTool`, `findingTool` | anything | the items they receive |

With the findings loop on (`judge=True` or `findings=True`), `llmAgent`
also reads `question_field` and sets `findings_as`. Because of these
declarations the Composer marks where each step fits and fills in `field`
when you attach one, and the ChatterLang compiler warns about a mistake
before anything runs, such as `set_as` on a plain string:

```
INPUT FROM echo[data="a"] | llmAgent[set_as="answer"]
```

(wrap the string first: `| toDict[field_list="_:question"] |
llmAgent[field="question", set_as="answer"]`).

`model` and `source` on `llmAgent` and `judgeFindings` are marked as read
from the configuration (`default_model_name`, `default_model_source`), so
the Composer shows the configured model in the empty field.

## Testing a step

`llmAgent` and `judgeFindings` declare a check, so the Composer shows the
test mark on their steps: a yellow mark while the step has not been
tested, which is not a problem (the Problems tab stays empty), and a
green tick once it has passed. **Run ▸ Test Selected Step** (F7) tests
the step you clicked. Testing one builds the step's model (its
`source`, `model` and `model_params`, or the configured defaults) and has
it answer one short prompt, which is one very small request to the
provider. A failure says why, in the provider's words:

```
model 'qwen3:4b' did not answer via ollama: ResponseError: model 'qwen3:4b'
not found (on the Ollama server at http://localhost:11434; pull it there
with `ollama pull qwen3:4b`) (status code: 404)
```

The same check runs outside the Composer:

```python
from talkpipe import catalog

print(catalog.check_step('llmAgent[source="ollama", model="llama3.2"]'))
```

A passed check stays valid while `model`, `source` and `model_params` keep
their values. `scriptTool` and `findingTool` need no outside service and
declare no check.

## The Agent pane

The pane is a tab beside the Selected step panel, with the Composer's
Recipes and Export tabs; it does not take the front when the window
opens, so click its tab to use it. The View and Plugins menus show it
again after it is closed. Its top line says
which model the agent uses and where that comes from. Ask for a workflow ("read the PDFs in a folder and
summarize each with a model") or for a change to the one on the canvas
("only keep the first two items"). When a step is selected, the agent is
told which one, so "change this to…" works.

The agent works with the same Composer the user does:

- `get_workflow` reads the script, each step (its id, parameters, what it
  receives and emits, its problems), the Problems list and the names of
  your own steps (*My steps*), which it adds like any other component.
- `find_components`, `describe_component` and `fits_after` look up what
  is installed, so it uses real components and parameters.
  `find_components` looks for the words in each component's name,
  summary, documentation and parameters, and in the title and the words
  it declares it is found by (*chunks* finds `splitText`), best matches
  first, and words that mean the same find each other (*prompt* finds
  `askFile`, *size* or *stat* finds `fileInfo`). Each result names its
  heading in the component list, and with no query every name is listed
  under those headings. A search for one kind also names the best
  matches of the other, so a search for a segment does not hide the
  source that does the job. `describe_component` says what a component
  is for and whether it asks you or shows you something as it runs, and,
  given a step, how it would fit after it.
- `fits_after` is how the agent answers "what could I do next?" and
  chooses what follows a step, from the types talkpipe works out rather
  than from memory. It starts with the step, its parameters and what it
  emits, so the agent sees the data and not only its type. Then come the
  segments that fit after a change, with talkpipe's note on the change
  (after a step that emits text, the file readers "need a path: put
  `cast[cast_type="path"]` before it"): they are first because which of
  them suit depends on what the items are, a file name or a sentence.
  Then the segments that fit as they are, by name under the headings of
  the component list. The segments
  that ask for this kind of item are listed apart from those that take
  any item (the two shades of the component list), each with what it
  does and what it would emit; with that, the agent offers text steps
  for a sentence and readers for a file name more reliably.
- `list_recipes` and `get_recipe` read the Composer's recipes, the
  starter workflows of its Recipes tab: the built-in ones and those
  that plugins and installed packages add. The pane gives the agent
  their names and what each is for with the first message of a chat, so
  when a request is close to one the agent reads it and adapts it; when
  none is, it works the steps out from the components. A recipe that
  needs a component this install lacks is marked as such.
- `get_default_models` reads the chat and embedding models set as
  defaults (Edit ▸ Settings). `list_model_sources` and `list_models`
  list the providers and the models they offer now. For a step that
  needs a model, the agent looks at the defaults first and leaves the
  step's model and source out where one is set, so the workflow follows
  your settings. Where none is set, it lists the models, picks one, sets
  it on every step that needs it and tells you which. For a chat model
  it picks the one the pane itself runs on, which is known to work.
  Steps that fill and search the same index get the same embedding
  model.
- `set_script` and `add_script` write ChatterLang. `add_step`,
  `set_params`, `remove_step`, `link` and `unlink` edit single steps.
- `check_workflow` builds every step as Run would, without running
  anything. It catches what the canvas cannot see, such as a `lambda`
  expression that is not valid Python. Every edit tool's reply includes
  the same report, along with the Problems list.
- `list_agent_tools` lists the tools an `llmAgent` step can name in
  `tools=`, so a workflow with an agent in it uses the shipped tools
  instead of reinventing them.
- `get_output` reads what your last run printed.
- `get_items` reads the first items a step passed on in your last run,
  so the agent sees which fields really arrive before it uses them. Those
  are your data, so it only works when you tick **Let the agent read the
  items of the last run** in [Agent settings](#agent-settings); otherwise
  the agent works from what each step declares.
- `how_to_write_a_step` and `keep_my_step` write a step of your own when
  no component does the job: the first gives the agent the Composer's
  form for a step (and the fields of the step it will follow), the
  second hands the file to the Composer. You are shown the code and who
  wrote it, and decide; a kept step is one of *My steps*, saved in your
  steps folder, and the agent can then put it in the workflow. Say what
  to call it ("as a step called reverse_words") and that is its name;
  otherwise the Composer makes one from the description. Such a step
  reads one field of each item and stores its result in another, so
  after a step that emits plain text the agent first gives the items a
  field (`toDict[field_list="_:text"]`). The agent
  offers this rather than doing it unasked, and prefers a component or a
  `lambda` when one will do.

None of the tools runs the workflow. The agent never does: a run can
write and delete files, send mail and change an index, so it happens
only when you press **Run**. The pane then passes the result to the
agent:

- **A run that fails** (it ends with an error code, or prints an error
  or a traceback) shows in the chat as *The run failed* with the first
  error, and a **Send run to agent** button appears beside Send. One
  click sends the agent the run's errors and the end of its output and
  asks it to fix them. Nothing goes to the model until you click. A run
  you stopped yourself is not counted as failed.
- **Any run** goes with your next message: the agent is told that you
  ran the workflow, how it ended and what it printed, so "that is not
  what I wanted" needs no pasting. Each run is passed on once. When the
  run failed and your next message asks for something else, say so too
  ("the last run failed; fix that first"): the agent has the failure but
  may go straight to what you asked.
- **What the pane adds to an answer.** The agent cannot run the
  workflow, and a model stopped part-way tends to describe what it was
  about to do as done. So the pane, not the model, adds a line in
  italics under the answer when the workflow was changed and has not
  been run; when a limit in Agent settings stopped the agent before it
  changed anything; when you pressed No on a step it wrote; and when it
  asked for the items of your run without being allowed to read them.
  "It builds" in an answer means that every step can be created,
  nothing more: only a run shows that a workflow works.
- **While the agent works** the pane shows *Working…* and its tool calls
  as they happen, and Send waits. There is no stop button: **New chat**
  abandons the answer (what the agent already changed stays, and Edit ▸
  Undo takes it back), and the limits below end a message that goes on
  too long.

"It builds" is not "it works", and the pane says which you have. An
answer that changed the workflow ends with *Not run yet*, and an answer
to a failed run that left the workflow as it was ends with a note that
the run will fail again.

### Asking for a step

The Composer puts together a request for a step that any AI assistant
can answer: **Edit ▸ Ask an AI Assistant for a Step…**, or **Copy a
request for your AI assistant…** when a search in the component list
finds nothing. With this pane installed
it has a **Send to Agent** button: the request goes to the pane as a
message, the agent writes the step to the form the request gives and
keeps it with `keep_my_step`, and you are shown the code before it is
added. It is not put in the workflow unless you ask. A request holds
some of your items only if you ticked that in the dialog. While the agent
is answering another message, the pane says so instead.

Every edit tool answers with the Composer's problems and with whether the
workflow builds, and with two things building does not show: a step
that stores its result in a field of items that are plain text, which
fails on the first item, and, when the field a step writes to is
renamed, the later steps that still read the old one.

Every edit goes through the Composer's plugin API. Each one is checked
and drawn at once, and Undo takes it back. A script that does not parse
changes nothing. The agent fixes what the edit replies report before it
answers. Each step it takes shows in the pane as it happens, and a
message gets up to 30 model calls.

### Agent settings

**Agent settings** at the top of the pane opens the agent's settings.
**Source** and **Model** work as they do on an `llmPrompt` step. Left
empty, they follow talkpipe's settings (`default_model_source`,
`default_model_name`, set in **Edit ▸ Settings**). The empty field shows
that value with "(from settings)", and a note says where it comes from,
with a link that opens Edit ▸ Settings. Type a source or model to use
another one in this pane: the note then says it was chosen here, and
clearing the field follows your settings again. When nothing is set
anywhere, the settings open by themselves and say where to set it.

The other fields:

| Field | What it does |
|---|---|
| Temperature | The sampling temperature; empty for the model's own |
| Model parameters | Provider request parameters as JSON, as `llmAgent`'s `model_params`. With Ollama they are its options, e.g. `{"num_ctx": 32768}` for a longer context, or `{"num_predict": 8192}` for longer replies from a model that thinks first |
| Model calls | Model calls per message (30 by default); one call may make several tool calls. A message that uses them all up is answered "the agent stopped at its Model calls limit (30) before answering": raise this number, or ask for less at once |
| Time | A time budget per message, in seconds (0: none); once it is spent, the agent's tool calls are refused and it answers with what it has, a few seconds later. The model call under way is not cut off, so a very short budget is overrun |
| Tokens | A soft cap on the input and output tokens of one message (0: none); a message that reaches it is answered "the agent stopped at its Tokens limit" |
| Summarize the start of long conversations | Have the model summarize all but the newest messages when the context window is nearly full, instead of dropping the oldest. With Ollama, which cuts a long conversation without saying so, set `num_ctx` in Model parameters: that is the window it fills. Give it 16384 or more (`{"num_ctx": 32768}` is a good start): the pane's tools and instructions take about 5,000 tokens, and in a smaller window the agent loses what its tools just told it and repeats them, so the pane refuses to summarize in one. Nothing in the chat marks a summary: the conversation just carries on |
| Let the agent read the items of the last run | Off by default. On, `get_items` shows the agent the first items each step passed on in your last run, which sends them to the model |
| Extra instructions | Added to the agent's instructions, e.g. "Prefer local models" |

Everything is remembered between sessions, and **Restore defaults**
clears it. A change applies from the next message, and the conversation
carries on with it. A field that cannot be read (a temperature that is
not a number, model parameters that are not JSON) is named in red under
the fields and in the chat, and the message is not sent. The limits are remembered like the rest: a Time or Tokens limit set to try something out still applies next time, and the line above the chat shows only the model, so open Agent settings (or press Restore defaults) when messages stop sooner than expected.

The pane uses `AgentChat` with these tools, so a model that handles tool
calls well works best. Tests drive it offline with the scripted model,
like any other agent (see [testing](testing.md)).

## Recipes

The package adds five recipes to the Composer's Recipes tab, after the
built-in ones, through the `talkpipe.composer.recipes` entry point. Each
puts `llmAgent` to work as a real workflow would, on sample data, with
the models set in Edit ▸ Settings. Open one, run it, then change it to
your own data. The Agent pane reads them too (`list_recipes`), so it
adapts them when you ask for something close.

| Recipe | What the agent does |
|---|---|
| Agent: answer with tools | answers questions with the calculator and the date tools instead of from memory, the answer set beside each question |
| Agent: a rule of your own as a tool | `scriptTool` turns an office mileage rate into a tool; the agent calls it for every trip in a claim and adds the amounts up |
| Agent: check a web page and keep what answers | the [findings loop](findings.md): passages of the fetched page are judged against the question, and the answer rests on the ones kept. Needs the network |
| Agent: search your documents | `findingTool` turns a search of the index that the built-in *Index documents for search* builds into a tool (run that recipe on your folder first, from the same folder); it asks for your question when it runs, the first search uses it, and the agent searches again in other words until the findings answer it |
| Agent: sort tickets, asking when unsure | routes support tickets to a team, asking you with `ask_user` when a ticket could go to more than one; the results build up in a table on the Dashboard |

The two recipes that define a tool (`scriptTool`, `findingTool`) show it
as a step of its own, first on the canvas, with "0 items": it defines
the tool and passes nothing on. The Composer knows from the two
segments' own declaration that they only define something, so such a
workflow shows no input box and its exported script reads no input.

`ask_user` puts its question wherever the run is hosted: in the Composer
a dialog asks it, in a terminal a typed line answers it, and in a run
nobody attends (a served workflow, a script with its input redirected)
the agent is told you are not available and decides by itself. Press
Cancel to decline; the agent is told that too.

An application built on this package can offer recipes of its own the
same way, in a `talkpipe.composer.recipes` entry point of its own: see
[talkpipe's Composer guide](https://github.com/sandialabs/talkpipe/blob/main/docs/api-reference/chatterlang-composer.md#recipes-from-a-plugin-or-a-package).
