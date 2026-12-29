# Changelog

All notable changes to talkpipe-agents are recorded here. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## Unreleased

## 0.5.0 (2026-12-29)

### Changed

- **Requires talkpipe 1.5.0 or later**, the released version, in place
  of the 1.5 pre-releases. The documentation no longer tells you to name
  a pre-release when installing.

### Fixed

- **Agent pane: a search workflow that finds nothing is caught as it is
  built.** Asked to index documents and then answer from the index, the
  agent sometimes built workflows that ran without an error and answered
  "No relevant information found". Each cause is now reported to it with
  the edit that makes it, so it corrects the workflow before answering:
  an index step that does not store the text it embeds
  (`metadata_field_list` without it, or a `toDict` that dropped it); a
  search that names a table the index on disk does not have; and which
  field of the incoming item a search step reads the question from. A
  workflow that starts with `prompt` is told that it waits for typed
  input. The pane's instructions say the same. With no default models
  set, the "index the notes, then ask" walkthrough went from 12 of 20
  to 20 of 20 runs on the same day and model.
- **Agent pane: the agent is sent back, once, to what it left wrong.**
  An edit's reply tells the agent what is wrong with the workflow (a
  problem the Composer found, a step with no model, an `llmPrompt` that
  will mix its items, an index without its text). Now and then it
  answered all the same. When its answer leaves any of these standing,
  the pane asks it once more to fix them, or to say why one must stay,
  before you see the answer. The note about one shared conversation now
  says what goes wrong ("Will mix the items") and is not counted for a
  workflow that takes typed lines, which is a conversation.

### Documentation

- **The figures on the examples page are measured again** on this
  version: the large model built every workflow right in all 20 runs of
  each example, with default models set and with none. The examples
  checker prints the workflow of the turn before on a failure, and the
  workflow of a run that never ends.
- **Agent pane: no false "Will fail when run" for a step with a default
  model of its own.** With no default model configured, an edit warned
  about every step that left its model out, including a step whose
  component falls back to a default it declares itself (as
  talkpipe-vault's search and answer segments do). Such a step runs, so
  it is no longer named.

## 0.5.0b1 (2026-12-28)

### Added

- **Recipes with an agent in them.** The package adds five starter
  workflows to the Composer's Recipes tab through talkpipe's
  `talkpipe.composer.recipes` entry point: answering with tools, a rule
  of your own as a `scriptTool`, checking a web page with the findings
  loop, searching your documents with a `findingTool` and `first_tool`,
  and sorting tickets with `ask_user` and a table on the Dashboard. They
  run on sample data with the models set in Edit ▸ Settings, and the
  Agent pane reads them like the built-in ones. The scripts are plain
  data in `talkpipe_agents.recipes` (`AGENT_RECIPES`).
- **The Agent pane writes steps of your own.** `how_to_write_a_step`
  gives the agent the Composer's form for a step and `keep_my_step` hands
  the file to the Composer, which shows you the code and lets you decide;
  a kept step is one of *My steps*, and `get_workflow` lists them. The
  pane is also an assistant of the Composer's *Ask your AI assistant for
  a step*: **Send to Agent** passes the request to the pane.
- **The agent can read the items of your last run** with `get_items`,
  when **Let the agent read the items of the last run** is ticked in
  Agent settings. It is off by default: the items are your data, sent to
  the model.
- The segments declare what they are for: all four are listed under
  *Ask a language model* in the Composer, each with a title of its own
  ("Let an agent answer, using tools") and words to find it by.
  `declare_category` in `talkpipe_agents.declared` sets the attribute
  older talkpipe releases ignore.

### Changed

- **Python 3.14 and 3.15 are tested and listed.** CI runs the tests on
  3.11 to 3.15, as talkpipe's does, and the package's classifiers name
  both.

- **The docs say what model size the Agent pane needs.** Any
  tool-calling model works; a small one builds workflows poorly. The
  examples page gives the measured pass counts for gpt-oss 120B and 20B,
  and the Composer guide and README point to it.

- **The Agent pane answers "what can come next?" from talkpipe's types.**
  `fits_after` now gives the agent what talkpipe works out, not a list of
  names: the step, its parameters and what it emits, the segments that
  fit after a change with talkpipe's note on the change to make (segments
  with the same note share a line), and the rest under the headings of
  the component list. When talkpipe says which segments ask for this
  kind of item, they are listed apart from those that
  take anything, each with its title and what it would emit.
  The agent's instructions send it there to choose a next step and
  whenever it is asked what could follow, which it used to answer from
  memory. `find_components` also searches each component's title and the
  words it declares it is found by, names each result's heading, and
  lists every name by heading when there is no query;
  `describe_component` adds the title, the heading, whether the step
  asks or shows, and, with `after`, how it would fit after a step.
- **`AgentChat(summarizing=True)` uses Strands' `context_manager`.** The
  `conversation_manager` it passed is deprecated in strands-agents 1.71
  and goes in 2.0, and warned on every summarizing chat. It still does
  one thing: the model summarizes the start of the conversation, and
  tool results are not shortened and no archive tool is added to the
  agent (`summarizing_context` in `talkpipe_agents.chat`). When it does
  so has changed. The summary used to wait for the provider to refuse a
  conversation as too long, which Ollama never does (it cuts a long one
  without saying so), so with Ollama nothing was ever summarized. Now
  all but the newest four messages are summarized when Strands'
  estimate reaches 85% of the model's context window, the values of
  its own `"auto"` preset; with Ollama the window is `num_ctx` in the
  model parameters. The summary is made before Strands' last resort
  drops the oldest messages, which with a thinking model would
  otherwise come first (`SummarizeBeforeDropping`). A model whose
  window Strands does not know gets a one-time warning from Strands
  that it assumes 200,000 tokens.
- **`ask_user` asks through talkpipe's `ask`**, so the question goes
  wherever the run is hosted: a dialog in the Composer, a typed line in a
  terminal. A run nobody attends is told the user is not available, as
  before, and a user who declines (Cancel, Ctrl+D) is reported as
  declining. A callable given to `make_ask_user` still replaces it.

### Fixed

Found in a newcomer's pass over the Composer integration, following only
the documentation:

- **The example checker stops a run that never ends.** A workflow that
  waits for typed input used to hold every example after it;
  `check_examples.py` now stops it and counts one failure.
- **A step with no model is named with the edit.** With no default
  model configured, the agent sometimes wrote a model step without
  `model` and `source` and never asked what the defaults were, so the
  workflow built and failed when run. Every edit's reply now names such
  a step, says to pick a listed model, and names the model the chat
  itself runs on.
- **One Undo takes back a workflow the agent rewrote.** `set_script`
  cleared the canvas and then drew the script, so the first Undo left an
  empty canvas.
- **A step the agent writes no longer fails on its first run.** A step
  written to the Composer's form stores its result in a field, which
  fails on items that are plain text, and the agent said such a workflow
  built. Every edit now names a step that sets a field on plain items
  ("Will fail when run"), `keep_my_step` says what the kept step needs,
  and the instructions say to give the items a field first.
- **The step gets the name you asked for.** `how_to_write_a_step` takes
  the name; it was made from the description, and the agent then called
  the step by a name it did not have.
- **Renaming a result names the steps that still read it.** After
  `set_params` changes a step's `set_as`, the reply lists the later
  steps that still name the old field, which printed `None` before.
- **The agent starts from the recipes, uses your own steps and reads
  items once you allow it.** It was told to look these up and did not:
  the pane now gives it the recipes with the first message of a chat,
  and your steps and the permission to read items with every message.
- **Several fixed texts become several items**: the instructions give
  the `echo` with `delimiter` form (a line break in `data` made one
  item); a model step with a job gets a `system_prompt` saying it; a
  changed parameter keeps the rest of what it said; and the functions a
  `lambda` has are listed.
- Tool lines and your own messages show in the chat as they are (`*.md`
  lost its star and turned the rest italic), an empty answer is said to
  be one, and the limit that stops a message is called *Model calls*, as
  in Agent settings.
- Recipes: *search your documents* asks for the question once, in a
  dialog (`askText`), where `prompt` left two places to type; its answer
  names the documents in words; the ticket recipe's question quotes the
  ticket.
- Documentation: how to choose a model in the Composer, step by step;
  where the example notes come from without a clone; what the yellow
  test mark means and how to test a step; File ▸ New opens a tab.

Found in a second newcomer's pass, on the branch with the above fixed:

- **The pane says what the agent did not do.** Stopped by a limit before
  it changed anything, the agent still answered "I've set the workflow"
  (3 of 3) on an empty canvas; refused the items of a run, it gave a
  value it had not seen (3 of 3); told No on a step it wrote, it
  answered as if the step existed (2 of 2). The pane now adds its own
  line under such an answer, the refusals tell the model not to guess,
  and the instructions say a refused call did nothing.
- **"It builds" no longer reads as "it works".** The build report says
  that only a run shows whether the steps work, and the instructions
  tell the agent to say the workflow has not been run.
- **Summarizing in a window that is too small is refused.** With
  `num_ctx` 8192 the pane's own tools and instructions left so little
  room that the agent repeated the same tool calls up to its limit (7 of
  18 messages). The pane asks for 16384 or more.
- The limits are called what Agent settings calls them, in the progress
  line too (*Model calls*, *Tokens*).
- Recipe *search your documents*: a question the documents do not
  answer printed nothing (the agent ran out of model calls searching);
  it now has ten calls, is told to answer after three searches, and
  the recipe itself prints a line saying so when no answer came.
- Documentation: Time is in seconds and is overrun by the call under
  way; limits are remembered between sessions; one request can take
  several Undos; there is no stop button; Export of a tool-defining
  recipe; the walkthroughs say where the model often differs from the
  output shown.

- `scriptTool` and `findingTool` declare that they only set something up
  (talkpipe's `declare_setup`), so the
  Composer no longer takes a recipe that starts with one for a workflow
  that reads typed input: no input box, no "input box is empty" notice,
  and exports that do not read standard input.

- The Agent pane's `fits_after` lists every segment that fits. It cut
  an alphabetical list at 60, so with talkpipe 1.5.0b1's new table steps
  `print` and everything after it went unmentioned. Segments that fit as
  they are now go by name on one line.

### Dependencies

- talkpipe 1.5.0b2 is now the lowest talkpipe this works with, for the
  Composer's recipes entry point, its step-writing and item-reading
  plugin calls, categories, the segments `fits_after` says ask for a
  kind of item, and `declare_setup`.
- strands-agents 1.71 is now the lowest Strands this works with (it was
  1.50), for the `context_manager` below. The lock moves from 1.61.1 to
  1.71.0.

## 0.5.0a2 (2026-12-14)

### Changed

- **The Composer's Agent pane no longer runs the workflow.** The
  `test_run` tool, the Test runs setting and its dialog (all new in
  0.5.0a1) are removed: a run can write and delete files or send mail,
  so it happens only when the user presses Run. The pane passes the
  result to the agent instead. A run that fails is announced in the
  chat with a **Send run to agent** button, which sends the run's errors
  and the end of its output and asks for a fix; and whatever the last
  run printed goes with the user's next message, once. `get_output` now
  shows the error lines of a long output before its end.
  `workflow_tools` loses its `permit_run` parameter.
- The Agent pane's `find_components` finds components by what they do.
  It reads each component's documentation and parameters as well as its
  name and summary, ranks a find in the name above one in the summary
  above one in the documentation, and lets words that mean the same find
  each other (ask and prompt, size and info, folder and directory). A
  search limited to segments or to sources also names the best matches
  of the other kind.
- An answer that changed the workflow ends with a note that it has not
  been run, and an answer to a failed run that left the workflow as it
  was ends with a note that the run will fail again.
- The agent's instructions now say that a workflow that builds is not
  shown to work, that it must say so when it cannot do what was asked
  instead of building something else, that `listFiles` emits path
  strings and a `lambda` cannot touch the file system, and that a
  question to the user is asked with `askFile`, `askText`, `askUrl` or
  `askChoice` rather than `prompt`. They tell the agent that it cannot
  run the workflow, never to say that it works, and to fix the cause a
  run shows.
- talkpipe 1.5.0a7 is now the lowest talkpipe this works with
  (`talkpipe>=1.5.0a7`, for the dependency and the `composer` extra; it
  was 1.5.0a6).
- The Agent pane's `list_recipes` and `get_recipe` read the recipes that
  Composer plugins and installed packages add, as well as the built-in
  ones, through the plugin API that talkpipe 1.5.0a7 added.

## 0.5.0a1 (2026-12-13)

### Added

- Declared types for talkpipe 1.5's tools. `llmAgent` takes text (the
  item or its `field`) and emits the answer or sets it as `set_as`, with
  `question_field` and `findings_as` declared when the findings loop is
  on; `judgeFindings` declares the fields it reads (each may be missing)
  and the judgements it sets; `scriptTool` and `findingTool` pass items
  through. The ChatterLang compiler now reports, for instance, `set_as`
  on a plain string, and the Composer marks where each step fits.
- `model` and `source` of `llmAgent` and `judgeFindings` are marked as
  read from the configuration, so the Composer shows the configured
  model in the empty field.
- A check for `llmAgent` and `judgeFindings`: the Composer's test mark
  (or `talkpipe.catalog.check_step`) builds the step's model and has it
  answer one short prompt, and says what is wrong when it cannot.
- An Agent pane for talkpipe's ChatterLang Composer: a chat beside the
  canvas that builds and changes the workflow. Its agent reads the
  workflow, looks up the installed components and edits the canvas
  through the Composer's plugin API, so every change is checked, drawn
  and undoable, and it fixes the problems the Composer reports before it
  answers. Its Agent settings work like an
  `llmPrompt` step's form: an empty source or model follows Edit ▸
  Settings, which the field and a note show (with a link there), and
  one typed in is the pane's own. Temperature, model parameters, model
  calls, time and token budgets, summarizing and extra instructions can
  be set too. All of it is remembered, and a change carries the
  conversation on.
- The Agent pane's agent chooses models by your settings. It reads the
  default chat and embedding models (`get_default_models`) before it
  adds a step that needs one, and leaves model and source out where a
  default is set. Where none is, it lists the providers' models
  (`list_model_sources`, `list_models`, talkpipe 1.5's model listing),
  picks one and says which; for a chat model it picks the one the pane
  runs on. It also reads the Composer's recipes (`list_recipes`,
  `get_recipe`) and adapts one that is close enough to the request.
- The Agent pane's agent checks its work. Every edit's reply says whether
  the workflow builds, so it catches what the canvas cannot see, such as
  a `lambda` expression talkpipe refuses (`check_workflow` does the same
  at any time). With the user's permission, which Agent settings ▸ Test
  runs sets to ask each time (the default), allowed or never, it runs the
  workflow as Run does and fixes it until the output is what was asked
  for (`test_run`).
- `docs/examples.md`: worked examples of agent steps in pipelines
  (arithmetic and dates, questions about your notes, answers kept next
  to their questions, a ChatterLang script and a Python function as
  tools) and of building pipelines in the Agent pane, with sample notes.
  `docs/examples/check_examples.py` runs them against a live model
  and checks every answer.
- A `composer` extra, which installs talkpipe's Composer.

### Changed

- talkpipe 1.5 is now required (`talkpipe>=1.5.0a6`, a pre-release until
  1.5.0 is out); earlier releases are no longer supported.

### Fixed

- `ScriptedJudge` declares the judge's types; its signature named no
  field, which failed under `TALKPIPE_CHECK_SIGNATURES=1`.
- A tool call the model server could not parse is retried again with
  newer Ollama servers and Ollama's cloud, whose error is worded
  differently ("the model returned a tool call that could not be
  parsed"); it used to end the run.
- The Agent pane answers a message sent with no model set by saying
  where to choose one (Agent settings, or Edit ▸ Settings) and opening
  Agent settings, instead of talkpipe's advice for script parameters and
  environment variables.
- Documentation: how to install the 0.5 pre-release (a plain `pip install
  talkpipe-agents` still gives 0.4, which has no `composer` extra); what
  an install without the `composer` extra keeps; the development setup
  now installs the `composer` extra, without which the Agent pane's tests
  are skipped, and mentions `TALKPIPE_CHECK_SIGNATURES=1`; the sample
  output of the side-by-side example matches what `formatItem` prints.
- `docs/examples/check_examples.py` closes its Composer window when it is
  done, so a passing run no longer ends in a Qt traceback.
- The Agent pane reports a setting it cannot read, or a model it cannot
  build, in plain words: the chat line no longer starts with the
  exception's type (`ValueError:`), and bad model parameters are named
  as the form labels them (`Model parameters: …`).
- The notepad example on `docs/tools-and-skills.md` sets `max_turns=20`;
  with the default of 8 the agent ran out of model calls while keeping
  its notes and the script printed an empty answer.
- Documentation: what `SearchMemoryStore` needs to find anything (an
  index that exists, a query the index can match, since talkpipe's
  full-text indexes want every word of the message, and a `min_score` on
  the index's own scale); how to ask the Agent pane about a failed run so
  that it reads the output; what the pane says when a message uses up its
  model calls.
- Release procedure: the security scan is written out as commands (the
  scanners need an environment of their own; `safety` does not start in
  the development environment), the build step says to install `build`
  and `twine`, and the model check says what a run without a tool call
  means.

## 0.4.1 (2026-12-13)

### Security

- Dependency floors raised to clear the Dependabot advisories against
  0.4.0, with no change to the package's code: `filelock>=4.3.0`
  (30 advisories), `lxml-html-clean>=0.4.7` (2) and `dnspython>=2.9.2`
  (1). `uv.lock` moves to filelock 4.4.0, lxml-html-clean 0.4.7 and
  dnspython 2.9.2.

## 0.4.0 (2026-11-05)

### Added

- A first call before the agent. `llmAgent[first_tool="…"]` (with the
  findings loop on) calls that finding tool with the question before
  the agent's first turn and judges its findings; when the judge finds
  them enough, the agent only answers, taking no search turn, and
  otherwise it opens on the call's reply and what is missing. The
  pieces are public for hosts that run the call themselves:
  `JudgeFindings.seed(tool, findings, args=…)`,
  `FindingsSession.accept_verdict()` (end the run on the judge's
  verdict; `enough_by` says whether the agent or the judge ended it)
  and `FindingsSession.opening_prompt(reply, tool=…)`.
- `FindingsOutcome.ending` names how a run ended as a code
  (`judge_enough`, `enough`, `capacity`, `timeout`, `turn_cap`,
  `nothing_relevant`, `undecided`, `error`; `FindingsSession.ending()`
  computes it, `ENDINGS` holds the words), so an application can word
  the note its own way without re-deriving the conditions.
- `session_of(tool_context)` and `finding_function(tool)` are public:
  the running session for a tool that is not a finding tool, and the
  function behind a finding tool.
- The judge gives a verdict on the whole as well as a decision per
  finding: whether what is known plus what it keeps would answer the
  question (`enough`) and, if not, what the answer still lacks
  (`missing`). The verdict is structural: the judge lists the facts a
  complete answer needs (`needed`: the fact asked for, the facts it
  depends on that the question does not state, the conditions it sets),
  citing for each the kept finding that states it, and `enough` is
  computed from that list — true only when every fact is found — rather
  than taken from the model (`Need`, `Verdict.needs`, `Judged.needs`).
  The session keeps the list across calls (`FindingsSession.needs`,
  `note_needs`), shows it to the judge on every later call, counts a
  fact as covered only while its finding is kept, and lists the needs
  in the tool reply. A reply without the list is read as before. `parse_verdict` reads it (`parse_judgements` is
  unchanged), `FindingsJudge.judge` returns it on its list (`Judged`),
  the tool reply tells the model what the judge finds missing, or to
  call `enough_information` when the judge finds what is kept
  sufficient, the trace says `Judge: enough to answer` / `Judge: still
  missing …`, and `FindingsOutcome` carries it as `sufficient` and
  `missing`. A reply without the fields gives no verdict, so judges and
  models that do not supply one behave as before. `ScriptedJudge` takes
  `enough=` and `missing=`.
- Finding variants of the file and web tools: `read_file_findings`
  (a file in passages of at most `passage_chars` characters, 1000 by
  default, cut at paragraph breaks), `fetch_url_findings` (the same for a page) and
  `search_files_findings` (one finding per file with a match, holding
  its matching lines). Under the findings loop each passage or file is
  judged on its own, deduplicated across calls and cited by its path or
  URL; outside it they are ordinary tools. `read_file`, `search_files`
  and `fetch_url` are unchanged.
- `SearchMemoryStore`: a talkpipe search (a `TextSearchable` or a
  callable taking the query and a limit) as a Strands memory store, and
  `memory=` on `llmAgent` and `AgentChat` (from Python) to install one
  or more: each item's best matches are put before the model in a
  `<memory>` block, without a tool call and outside the conversation
  history. `min_score` floors the hits; the manager's `search_memory`
  tool is left off so the agent's own searches still go through its
  finding tools and the judge. `memory_manager()` builds the manager.
- `max_seconds` on `llmAgent` and `AgentChat`: a wall-clock budget per
  item (per `ask()`). Once it is spent, every further tool call is
  cancelled before it runs with a reply telling the model to answer
  from what it has; `max_turns` stays the hard cap. With the findings
  loop on, the outcome says the run "hit its N-second time budget".
  The hook behind it, `Deadline`, can be installed on any Strands
  agent.
- `min_score` on `@finding_tool`, `make_finding_tool` and
  `findingTool`: a floor on the findings' scores (`Finding.search_score`, new:
  a search hit's score or a numeric `meta["score"]`). Results under it
  are left out before the judge sees them, and the model is told how
  many were, so a search whose best hit is weak costs no judge call.
  Findings with no score always pass.
- The judge asks again about the findings a reply left undecided, on
  their own and under the same labels (`FindingsJudge(retries=…)`,
  default 1), and `batch_size` judges at most that many findings per
  model call. `parse_judgements` reads the complete decisions out of a
  reply cut off mid-JSON, as a model's output limit does (qwen3 judging
  eight findings), instead of reading none and keeping everything
  unjudged.

### Changed

- `talkpipe_agents.findings` is a package: `finding`, `session`,
  `judge`, `hook` and `finding_tools` modules, one per part of the
  loop. Every name is still importable from `talkpipe_agents.findings`.

## 0.3.0 (2026-10-30)

### Changed

- The findings judge now keeps by default and ranks what it keeps.
  Its prompt no longer requires a finding to "add something not
  already known", a gate smaller models read as "keep only the first
  chunk on each topic": a finding is ignored only when it is off the
  question or repeats a kept finding nearly word for word, and never
  because another finding in the same call covers similar ground. The
  judge also grades each finding's relevance from 1 to 5 (`score` in
  its JSON, optional, so replies without it read as before), and the
  session ranks kept findings by that grade. At `max_kept` a finding
  graded above the weakest kept one displaces it, so the kept list is
  the best N findings rather than the first N: the displaced finding
  is ignored as `displaced by <id>`, the trace and the tool reply say
  so, and `FindingsOutcome.findings` (and `FindingsSession.kept`)
  lists kept findings best first, ties in keep order. Findings kept
  without a grade (by hand, or by a judge whose reply gave none) rank
  as the default grade, 3, so runs without grades behave as before.
  `judgeFindings` adds `score` to each judgement it sets;
  `ScriptedJudge`'s callable rule may return `(keep, reason, score)`.

### Security

- Dependency floors and the lock moved past published advisories:
  `mcp>=1.30.0,!=2.0.*,!=2.1.*` (strands-agents caps mcp below 2.2,
  the first patched 2.x, so installs now resolve to the patched 1.30
  line), `dnspython>=2.9.0`, `opentelemetry-api>=1.45.1`, and the
  scanner-only `authlib` pin to `>=1.9.1`. The lock also takes nltk
  3.10.4 (via safety) and, through a lock-only uv override, filelock
  4.2.4: litellm and safety still cap filelock below 4.0, and every
  3.x release is affected, so pip installs keep filelock 3.x until
  they lift that cap. nltk GHSA-8mgp-746c-j5xp has no fixed release
  yet; nltk reaches only the safety scanner, never the package.
- Upgrading **downgrades mcp** in an environment that has mcp 2.0 or
  2.1: the new floor excludes both, and strands-agents does not yet
  allow 2.2, so pip installs mcp 1.30.0. talkpipe-agents does not use
  mcp itself and strands-agents accepts 1.x, but other code in the
  same environment that needs mcp 2.x will break. Such code needs an
  environment of its own (or talkpipe-agents 0.2.0) until a
  strands-agents release allows mcp 2.2.

## 0.2.0 (2026-10-29)

### Added

- The findings loop, for agents that gather information before
  answering. A *finding tool* (`@finding_tool` in Python, or the
  `findingTool` chatterlang segment, which turns a script into one)
  returns findings: `Finding` objects, strings, dicts or search
  results. With `llmAgent[judge=True]`, each item gets a
  `FindingsSession` for its question. The agent's own model judges
  every finding tool call's results in one batched call before the
  agent sees them, against the question, the call's `looking_for`
  and what is already known. Relevant findings are kept and the rest
  ignored. The agent then reads the kept findings in full, the
  ignored ones with reasons, and a turn countdown. It stops by
  calling `enough_information`, which is refused while nothing is
  kept, and answers from what it kept. The run's `FindingsOutcome`
  (kept findings, how the run ended, the trace) is `last_outcome`,
  or set on the item with `findings_as`. `findings=True` runs the
  session without a judge, and the agent decides with `keep_finding`
  and `ignore_finding`. `max_kept` caps how many findings a run
  keeps, and `question_field` sets the question findings are judged
  against. The parts also work on their own: `FindingsSession`, the
  `FindingsJudge` (also the `judgeFindings` segment), the
  `JudgeFindings` Strands hook, and a lenient `parse_judgements` that
  reads JSON, fenced JSON or prose decisions.
  `talkpipe_agents.testing.ScriptedJudge` decides by label, so the
  whole loop can be tested offline. A judge keeps every finding when
  its model call fails or its reply holds no decisions (the error
  quotes the start of that reply), but raises when its model cannot be
  built at all (no model configured, an unknown source, a missing
  provider extra), since every judgement would fail the same way. The
  agent is shown each finding's source next to its label when the two
  differ, so it has the source to cite.
- `hooks` on `llmAgent`: more Strands hook providers to install on
  every agent it builds.

### Fixed

- `llmAgent` with `set_as` (or, with the findings loop on,
  `findings_as`) given a plain string item now stops before the model
  runs, with an error saying the items must be dicts and how to make
  them in chatterlang. It used to run the agent and then fail with
  `'str' object has no attribute ...`.
- Ollama models that reason between tool calls no longer forget their
  plan every turn. Strands' Ollama provider discarded the model's
  `thinking`, so a model such as minimax-m3.1-flash that decides in its
  reasoning which results to keep searched again on its next turn,
  often until it hit the turn limit. The `ollama` source now stores
  the reasoning on the assistant message and sends it back as that
  message's `thinking`. It also sends a turn's text and all its tool
  calls as one assistant message instead of one message per call, and
  names each tool result with `tool_name`, as Ollama's chat API expects.
  Models that do not think are unaffected by the replay, but the
  message threading changes for every model. `model_params='{"replay_thinking": false}'`
  turns the replay off for a model that reacts badly to it.
- `list_files` and `search_files` now tell the model that their
  `directory` defaults to `"."`, the current directory. Their
  descriptions mentioned only that `"~"` is expanded, and gpt-oss
  took that as a hint and listed or searched the home directory when
  asked about the current one.
- An `llmAgent` item that its turn or token limit cuts off before any
  answer no longer passes unnoticed. The segment still yields the
  empty text, but now also logs a warning naming the limit, unless a
  `progress=` callable was given (the host already shows the limit
  line then). Without logging configured, a capped item used to show
  up only as a blank line.

### Documentation

- The examples use `gpt-oss` on Ollama instead of `llama3.2` and
  `qwen3`. The findings loop example asks about "my notes" so the
  agent searches them first, and the `search_files` example asks
  about the car registration, a phrase the file contains.
- The findings loop page's examples run as written: the complete
  example keeps its agent run under a `__main__` guard, so the opening
  chatterlang script (via `--load-module`) and the offline test (which
  now imports it) can use its `search_notes`; the `judgeFindings`
  snippet names its model. The page also shows a dict item with
  `findings_as`, a bare Strands agent with `JudgeFindings` and the
  `FINDINGS_PROTOCOL` system prompt it needs, which of `judge` and
  `findings` wins when both are set, that `findings=True` spends a
  turn per decision, and that the loop and `hooks` are `llmAgent`-only.
- Smaller corrections: the unquoted-tool-name error quoted in Getting
  started is the current one; the tools page shows the progress lines
  with their timestamp, says `INPUT FROM prompt` reads piped input
  too, and names the findings loop's three registered session tools;
  the providers page explains the `reasoningContent` warning the
  OpenAI and LiteLLM sources log for reasoning models.
- The findings loop page's RAG example now puts the kept findings in
  the `_background` field, the one `AppendRAGSources` reads, so the
  answer gets its `Sources:` list; it used a field `AppendRAGSources`
  never looks at, and the sources were silently left off. The example
  also says it continues the complete example's `__main__` block. The
  page explains the empty source the complete example prints for its
  calculation (a plain-string finding has none), says that
  `findingTool` items and `judgeFindings`' findings field take the
  same shapes a finding tool may return, so a script can label and
  source its findings, and that the loop has nothing to judge when no
  finding tool is among the tools.
- The custom provider example on the providers page passes the
  script's `model_params` (`params=`) on to its model. It used to
  drop them silently.

## 0.1.1 (2026-10-23)

### Fixed

- A tool call the model server could not parse no longer ends the agent
  run. Ollama rejects a turn whose tool-call JSON is malformed (gpt-oss
  sometimes stops mid-object) with `error parsing tool call`; `llmAgent`
  and `AgentChat` now retry that model call with Strands' throttling
  backoff, as they already did for throttling. Other model errors still
  raise at once.

## 0.1.0 (2026-10-21)

### Added

- `skills` on `llmAgent` and `AgentChat`: an agent skills folder (or a
  single skill directory, a `SKILL.md` path, or an `https://` URL, singly
  or as a list), handed to Strands' `AgentSkills` plugin. The skills are
  listed in the system prompt and the agent gets a `skills` tool that
  loads one's full instructions on demand. A path that does not exist
  fails at compile time, like an unknown tool name.
- OpenAI agent model sources named for the API they call:
  `openai_responses` (OpenAI's Responses API, `/v1/responses`, through
  Strands' `OpenAIResponsesModel`; needs `openai>=2.0`) and `openai_chat`
  (Chat Completions, `/v1/chat/completions`, through Strands'
  `OpenAIModel`, for servers that imitate OpenAI's API: vLLM, LM Studio,
  gateways, …). Both come with the `openai` extra.
- `model_params` on `llmAgent` and `AgentChat` (`params=` on
  `build_agent_model`): provider request parameters passed through to the
  model, such as `{"reasoning_effort": "none"}` or `{"reasoning":
  {"effort": "low"}}`. chatterlang has no dict literal, so scripts write
  it as JSON text; malformed JSON fails when the script compiles. The
  Ollama source takes them as its `options`.
- `talkpipe_agents.testing`: the scripted Strands `Model` the package's
  own tests use is now public, so applications can test their agent
  steps offline without copying it. `ScriptedModel` replays turns built
  with `.call(tool, **args)` and `.say(text)` through the real agent
  loop and records `calls`/`prompts`; `scripted_source()` registers one
  as agent model source `"scripted"` for a block (or under any other
  source name, so a script that says `source="ollama"` can be tested as
  written). A `scripted_model` pytest fixture doing the same per test is
  installed as a pytest plugin (`pytest11` entry point) with the package;
  `pytest -p no:talkpipe_agents` turns it off.
- `ScriptedModel.tool_results` records what each scripted tool call came
  back with (`ToolResult(name, status, text)`), so a test can assert the
  real tool ran; `remaining` is the script not yet played. Two mistakes
  that the following scripted answer would otherwise mask are surfaced: a
  scripted call to a tool the agent does not have fails the turn with a
  message naming the tools it has, and a call the agent reports as an
  error (wrong argument names, a tool that raised) is emitted as a
  `ScriptedToolErrorWarning`. Running out of script now says which tool
  had just returned.
- A "Getting started" walkthrough in the README for application
  developers: registering your own tool, choosing a model (including
  `TALKPIPE_OLLAMA_SERVER_URL` for a non-local Ollama), running a script
  with `chatterlang_script --load-module`, composing `LLMAgent` in a
  Python pipeline, seeing progress lines, and testing offline with a
  scripted model.
- A "Model providers" section in the README: the built-in agent model
  sources (`ollama`, `openai`, `anthropic`, `litellm`) with the pip
  extra, credentials, and model naming each needs, how the configured
  defaults select one, why talkpipe's `eliza` is not an agent source, and
  how to register any other Strands provider. The Getting started
  walkthrough and the `llmAgent`/`AgentChat` parameter documentation now
  list every source instead of naming only Ollama.
- A "First run" section at the top of the README: one command that runs a
  tool-using agent with a shipped tool, no registration and no API key,
  plus what to do when nothing is listening on the Ollama endpoint.
- `register_agent_tool` works as a decorator with arguments
  (`@register_agent_tool(name="...")`), not only bare.
- `UnknownAgentToolError`, raised for a tool string that neither the
  registry nor Strands' loader can resolve. It is still a `ValueError`
  for Python callers and now also a chatterlang `CompileError`, so
  `chatterlang_script` reports a misspelled tool name as a one-line
  compile error instead of a traceback.
- The notepad tools (`save_note`, `read_notes`, `summarize_notes`,
  `update_note`, `delete_note`, `clear_notes`) are exported from the
  package top level alongside the other common tools.
- Parameter documentation on `AgentChat`, and docstrings for
  `agent_tool_names` and `agent_model_sources`.
- CI publishes releases. A pushed `vX.Y.Z` tag uploads the sdist and
  wheel to the hosting server's PyPI package registry (`publish-registry`;
  switch it off with the `PUBLISH_REGISTRY=false` Actions variable), and a
  published GitHub release uploads them to PyPI (`publish-package`, with
  the `PYPI_API_TOKEN` secret; version tags only). A `package` job builds
  the distributions on every run, `twine check`s them, installs the wheel
  into a clean environment, and checks that importing talkpipe registers
  `llmAgent` and `scriptTool` and that every entry point resolves, so a
  broken wheel fails the build before release time. RELEASING.md
  describes both publish paths, says which refs to push to GitHub at
  release time (nothing mirrors between the hosts), and has a one-time
  GitHub setup section: an empty repository, `stable` as its default
  branch, the `PYPI_API_TOKEN` secret (account-wide for the first upload,
  since PyPI cannot scope a token to a project that does not exist yet) and
  the optional `SAFETY_API_KEY`.
- Release metadata, matching talkpipe's: the package is licensed under the
  Apache License 2.0 (LICENSE and COPYRIGHT files, shipped in the
  distributions; the earlier `pyproject.toml` said MIT with no license
  file), and `pyproject.toml` now carries authors, keywords, classifiers,
  and the project URLs (homepage, repository, documentation, changelog, bug
  tracker).
- The GitHub-side files the other suite repositories carry: a Dependabot
  configuration (pip and GitHub Actions, weekly, against `main`), a
  security policy, and a release-checklist issue template.

### Fixed

- A tool that raises a Strands interrupt (human input required, as
  `handoff_to_user` does) no longer leaks the raw interrupt list
  (`[{'id': …, 'name': 'strands:handoff-to-user', …}]`) downstream as the
  answer. `llmAgent` yields whatever answer text there was, reports
  `agent: paused for human input by <tool> (<reason>)` on the progress
  channel, and skips the empty-reply retry; `AgentChat.ask` returns a
  visible notice naming the tool and reason. `last_result.stop_reason` is
  `"interrupt"` and `last_result.interrupts` holds the request for a host
  that resumes it.
- The error for a Strands tool path that does not resolve
  (`tools=["strands.vended_tools:no_such"]`) now includes the loader's own
  reason (`Tool no_such not found in module strands.vended_tools`) instead
  of only listing the registered names and suggesting a path.
- The sdist no longer ships the README's 6.5 MB illustration or `uv.lock`
  (it was 7 MB for a 40 KB package).
- The common tools accept `null` for their optional arguments. Models
  (llama3.2 among them) send `null` for optional parameters they leave
  unset, and Strands validates arguments against the type hints, so
  `fetch_url`, `read_file`, `list_files`, `current_time`, `regex_extract`
  and `search_files` rejected such calls before running — the agent's
  first web or file task failed for a schema reason and the model talked
  around it. `None` now means the parameter's default.
- `llmAgent` with a `field=` that the item does not have raises
  `field='…' not found on the item` instead of prompting the model with
  the text `None` and letting a made-up answer flow downstream.
- `AgentChat` is usable again after a tool's interrupt. The next `ask()`
  resumes the paused agent with that message as the human's answer
  (which is what `handoff_to_user` and the like are waiting for) instead
  of raising Strands' `must resume from interrupt with list of
  interruptResponse's` on every later message; the notice returned for
  the interrupt says so.
- A refused connection from the `openai`, `openai_responses` and
  `openai_chat` sources names the endpoint the client tried
  (`client_args`' `base_url`, else `OPENAI_BASE_URL`, else OpenAI) and
  the variable that moves it, instead of the bare `Connection error.`.
- An Ollama model that cannot call tools (`… does not support tools
  (status code: 400)`) is told apart from other errors: the message now
  says the agent needs a tool-calling model and how to pull one.
- `max_turns`, `max_output_tokens` and `max_total_tokens` are validated
  where they are read, so a value that is not a positive integer (a
  string from a script, `0`, a negative) fails when the script compiles
  with the parameter's own name — `max_turns must be a positive integer
  or None, got 'four'` — rather than at run time as Strands'
  `limits['turns'] must be a positive int`. `0` used to mean no cap
  silently; `None` is the documented way to say that.
- A `tools=` entry that is neither a string, a callable, a tool object,
  a module nor a Strands tool dict (a stray number, `None`) raises
  `TypeError` at construction instead of being dropped by Strands at run
  time with a log line, which left the agent with fewer tools than
  written.
- `AgentChat.ask()` given something other than a string raises
  `TypeError` naming the argument, not `'int' object has no attribute
  'strip'`.
- `PackageNotFoundError` and `version` from `importlib.metadata` no
  longer leak into the `talkpipe_agents` namespace.

### Changed

- The tools documentation is now `docs/tools-and-skills.md`, "Tools and
  skills". Its opening paragraph, which had grown to cover the tool
  model, name resolution, module-wide grants, interrupts, factories and
  the two shipped tools in one block, is split into short sections with
  one topic each, and the common-tools bounds, script-tool behaviour and
  skills caveats are lists rather than prose. The page now opens with a
  complete, runnable example — a tool module whose "database" is a
  dictionary, the command that runs it, and the output — and the skills
  section gives a complete `SKILL.md`, says where to save it, and shows
  the run; neither needs anything set up beyond a model.
- The tools documentation's `ask_user`/`think` section and its
  common-tools section, which listed the rest of the shipped tools
  further down the page, are merged into one "Shipped tools" section:
  the overview table now names all sixteen tools, and each tool comes
  with a complete script that runs as shown with the README's model,
  nothing extra to install or register. The test suite runs every one
  of those scripts as written against the scripted model, making the
  call the docs describe, and checks the reply the docs quote.
- **Breaking:** agent model source `openai` is now an alias of
  `openai_responses` instead of Chat Completions. OpenAI's reasoning
  models reject function tools on Chat Completions (`Function tools with
  reasoning_effort are not supported … in /v1/chat/completions`), so the
  old `openai` source could not run them as agents. Scripts that point
  `openai` at another server through `OPENAI_BASE_URL` should use
  `source="openai_chat"`; few such servers implement the Responses API.
- Tool calls that come back as errors are reported on the progress channel
  (`agent ← fetch_url: error: …`, next to the existing `agent → …` line),
  so a bad answer caused by a failed tool is visible in the log or UI
  rather than only in the model's prose.
- Ollama errors say where the client looked. A refused connection reads
  `All connection attempts failed (nothing is listening at
  http://localhost:11434: start Ollama there, or set
  TALKPIPE_OLLAMA_SERVER_URL to the server to use)`, and a 404 for a model
  names the server that lacks it and the `ollama pull` command; the
  exception types are unchanged.
- Registering (or passing in `tools=[...]`) a plain function with no
  docstring logs a warning: the docstring is the model's only description
  of the tool.
- `AgentChat.ask` has a docstring, and `llmAgent`'s `progress` parameter is
  described in the chatterlang component reference like the others.
- Documentation: the examples write a single prompt as `INPUT FROM "…"`
  rather than `INPUT FROM echo[data="…"]`, and say why: `echo` splits
  its data on commas unless `delimiter=` says otherwise, so a question
  with a comma in it became several prompts (the README's claim that the
  two forms are equivalent was wrong in exactly that case). The README
  shows `echo[data="first|second", delimiter="|"]` as the way to feed
  several items, which `multi_turn` and the notepad need. testing.md
  shows `ScriptedModel` + `scripted_source` outside pytest and says
  where the example test file lives; tools.md and model-providers.md
  name `agent_tool_names()` / `agent_model_sources()`; the providers
  page notes that current Ollama serves both OpenAI APIs on its `/v1`.
  `help(LLMAgent)` now describes `last_result`, and `AgentChat.messages`
  / `tool_names` have docstrings.
- Documentation: naming a whole module in `tools=` grants every tool in it
  (`strands.vended_tools` includes `shell` and `python_repl`), and what an
  interrupting tool does to an item; LiteLLM reads its own provider
  variables (`OLLAMA_API_BASE` for `ollama_chat/…` — `TALKPIPE_OLLAMA_SERVER_URL`
  is for the `ollama` source only); an answer that explains the task as
  code with no `agent → …` line means the model described the tool call
  instead of making it; and why the scripts-as-tools example uses `qwen3`.
- The README notes under the pip install where the from-source install is
  described, explains that `INPUT FROM "…"` is shorthand for `echo` (the
  prose described the hello world as using `echo`, which it does not
  show), and names the hinted Ollama errors. Getting started says tool
  names in a script are quoted strings; the "test a script as written"
  example in the testing page is complete and runnable rather than ending
  in `...`.
- The README is reorganized for a first-time reader. It opens with the
  "Why" — the agent as agent-oriented engineering has long defined it
  (an object with an attitude: a component that is handed a goal and
  chooses its own actions, so it acts probabilistically), agents as an
  engineering design pattern that can be the foundation of an
  application or one bounded step in a larger workflow, and why this
  package is built for the second placement —
  then a `pip install talkpipe-agents` hello world, then "Agents as a
  segment". The technical material moved to pages under `docs/`:
  `getting-started.md` (your tools, in your pipeline), `testing.md`
  (the scripted model), `model-providers.md`, `tools.md` (the registry,
  the common tools, scripts as tools), and `design.md` (structure,
  reply hygiene, where Strands fits, results, provenance). Installing
  from a clone and the provider extras from a checkout are described
  under "Development".
- The file and web tools in the common suite are talkpipe segments
  compiled into callables (`as_function`) instead of code of their own.
  `read_file` is `readFile`: it now understands every format talkpipe has
  an extractor for (text, markdown, HTML reduced to readable text, Word
  `.docx`, PDF with the `pypdf` extra, CSV, JSON and JSONL) and reads any
  other extension as plain text; a file that cannot be read raises
  rather than returning garbled text. `list_files` is `listFiles`.
  `search_files` lists with `listFiles` and reads each file as
  `read_file` does, so Word, PDF and CSV documents are searched by their
  text and its line numbers match `read_file`'s output; files that
  cannot be read are skipped as before. `fetch_url` is `downloadURL |
  htmlToText`: it respects robots.txt, sends browser-like headers (the
  User-Agent follows talkpipe's `user_agent` config key), retries
  transient failures, and reduces HTML to its readable main content
  while leaving plain text, JSON and markdown untouched; the private
  HTML text extractor is gone.
- The `dev` extra moves ruff to the 0.17 series (`>=0.17.0,<0.18`), with
  the ruff-pre-commit hook on v0.17.0 to match. The code needed no changes
  for the new release's rules or formatting.
- Requires talkpipe 1.1.0 or later. `build_agent_model` (and so
  `llmAgent` / `AgentChat`) fills in a missing `source` / `model` with
  talkpipe's own `resolve_source_and_model` instead of a copy of that
  logic, so the fallback cannot drift from `llmPrompt`'s. When neither
  the arguments nor the configuration supply a value, the error is now
  talkpipe's "Model name and source must be provided..." message rather
  than this package's own wording.
- `tools=[...]` on `llmAgent` and `AgentChat` wraps a plain function as
  a Strands tool, the same as `register_agent_tool` does. Previously a
  bare function passed directly was dropped by the agent with only a
  log line, leaving it tool-less.
- `tools="name"` (a single string) is taken as one tool, instead of
  being iterated into `unknown agent tool 'n'`.
- Re-registering a tool name logs a warning that the previous tool was
  replaced (registration remains last-wins so an application can
  deliberately override a shipped tool).
- An unknown bare tool name now asks whether the module that registers
  it was imported (`chatterlang_script --load-module`), and no longer
  chains Strands' attempt to import a module of that name; path-like
  tool strings keep the loader's error as the cause.
- The missing source/model error (talkpipe's "Model name and source must
  be provided...") goes on to name the fix: pass `source=` and `model=` to
  the agent, or set `TALKPIPE_DEFAULT_MODEL_SOURCE` /
  `TALKPIPE_DEFAULT_MODEL_NAME` (or the `~/.talkpipe.toml` keys) before
  the process starts — talkpipe reads its configuration once per process,
  a trap for tests that patch the environment.
- Documentation: Tools and Getting started say how to bind `ask_user` to
  your own prompt (`make_ask_user(my_prompt)`, passed in `tools=[...]` or
  registered so scripts get it) — Getting started had presented
  `make_ask_user` as a factory that registers, which it does not — and
  Getting started shows an `AgentChat` loop with the attributes a chat UI
  uses (`messages`, `tool_names`, a new instance to start over). Tools
  gives the import for `make_script_tool` and notes that the
  `INPUT FROM prompt` example needs an interactive terminal.
- When a turn or token limit ends an `AgentChat.ask()` before any
  answer text, the reply names the exhausted limit and its value rather
  than reporting that the model produced no answer.
- Raw tool-call syntax scrubbing now also recognizes a bare JSON
  tool-call object written as prose (`{"name": ..., "parameters":
  {...}}`, and the OpenAI-style `{"type": "function", ...}` envelope),
  as the llama family emits when it means to call a tool but bypasses
  the provider's tool-call channel. Such a reply is scrubbed from the
  answer and the stored conversation, and the existing plain-prose retry
  produces a real answer instead of the JSON flowing down the pipeline.
  Data that merely looks JSON-ish (`{"name": "Ada", "age": 3}`) is left
  alone.
- The missing-provider-extra error names this package's extra
  (`pip install 'talkpipe-agents[openai]'`, and the checkout form) rather
  than the underlying `strands-agents` one, which installs the provider
  without recording it in the application's own dependencies.
- `unknown agent model source 'eliza'` now says why: talkpipe's scripted
  responder cannot call tools, so it is a `llmPrompt` source only — pass
  `source=`, or use the `scripted` source in tests. A configured
  `default_model_source = "eliza"` is a common way to reach this error.
- The README's install block gives the PyPI install and the checkout
  install, states the Python floor, and says that the source install needs
  a git clone: the version comes from git tags, so building a directory
  without `.git` fails.
- The README's Python quickstart is two runnable snippets — compose
  `LLMAgent` into a pipeline, or compile the equivalent chatterlang
  script — replacing one that referenced an undefined `script` variable.
- The README documents that `register_agent_tool(name=...)` aliases the
  registry only (the model, progress lines and scripted tests see the
  tool's own name, which `@strands.tool(name=...)` changes), gives the
  checkout form of the provider extras, notes that the
  `register_agent_model` example needs the provider package of the
  Strands model class it imports, says a multi-statement script (the
  `scriptTool` example) is run from a file with `--script path`, notes
  that the offline fixture needs pytest and that the scripted model
  reports no token usage, and points at talkpipe's component reference
  for every `llmAgent` parameter. `AgentChat` and reply hygiene have
  their own headings instead of trailing the scripts-as-tools section.
- Public docstrings no longer cite issue numbers from the host
  application the layer was extracted from.
