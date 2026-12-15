# In the ChatterLang Composer

talkpipe 1.5 comes with the ChatterLang Composer (`chatterlang_composer`),
a desktop app for building workflows by drag and drop. This package works
with it in two ways: its segments tell the Composer what they take, emit
and need, and it adds an **Agent** pane, a chat that builds and changes
the workflow on the canvas.

The package requires talkpipe 1.5; the `composer` extra adds the Composer
itself:

```bash
pip install "talkpipe-agents[composer]"
chatterlang_composer
```

Until 0.5.0 is released, name the pre-release, or pip installs 0.4, which
has no `composer` extra (pip says so in a warning and installs no
Composer): `pip install "talkpipe-agents[composer]>=0.5.0a1"`.

Without the extra, the segments work as before and the declarations
below still reach talkpipe's compiler and `talkpipe.catalog`; only the
Composer window and its Agent pane are missing. `chatterlang_composer`
then stops with the `pip install` that adds it.

## What the segments declare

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
test mark on their steps. Testing one builds the step's model (its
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
  receives and emits, its problems) and the Problems list.
- `find_components`, `describe_component` and `fits_after` look up what
  is installed, so it uses real components and parameters.
  `find_components` looks for the words in each component's name,
  summary, documentation and parameters, best matches first, and words
  that mean the same find each other (*prompt* finds `askFile`, *size*
  or *stat* finds `fileInfo`). A search for one kind also names the best
  matches of the other, so a search for a segment does not hide the
  source that does the job.
- `list_recipes` and `get_recipe` read the Composer's recipes, the
  starter workflows of its Recipes tab: the built-in ones and those
  that plugins and installed packages add. Before it builds a kind of
  workflow for the first time in a chat, the agent looks for a recipe
  that is close enough to the request and adapts it; when none is, it
  works the steps out from the components. A recipe that needs a
  component this install lacks is marked as such.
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
  what I wanted" needs no pasting. Each run is passed on once.

"It builds" is not "it works", and the pane says which you have. An
answer that changed the workflow ends with *Not run yet*, and an answer
to a failed run that left the workflow as it was ends with a note that
the run will fail again.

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
| Model calls | Model calls per message (30 by default); one call may make several tool calls. A message that uses them all up is answered "the agent stopped at its turns limit (30) before answering": raise this number, or ask for less at once |
| Time | A time budget per message; once it is spent, the agent answers with what it has |
| Tokens | A soft cap on the input and output tokens of one message |
| Summarize the start of long conversations | Have the model summarize old messages instead of dropping them |
| Extra instructions | Added to the agent's instructions, e.g. "Prefer local models" |

Everything is remembered between sessions, and **Restore defaults**
clears it. A change applies from the next message, and the conversation
carries on with it. A field that cannot be read (a temperature that is
not a number, model parameters that are not JSON) is named in red under
the fields and in the chat, and the message is not sent.

The pane uses `AgentChat` with these tools, so a model that handles tool
calls well works best. Tests drive it offline with the scripted model,
like any other agent (see [testing](testing.md)).
