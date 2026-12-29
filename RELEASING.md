# Releasing talkpipe-agents

There is no version string to bump. The package version is derived from the
git tag by `setuptools_scm`, so a release is a tag plus a published release
that triggers the publish jobs in CI.

## Who does what

A release has two halves. **Preparation** is everything that can be checked
before a tag exists, and an agent can do all of it. **Publication** is the
tag, the pushes and the GitHub release, and a person does it. In a regular
release the agent never creates or pushes a tag, never pushes to `stable`,
never pushes to GitHub and never publishes a release. The one exception is
the [security hotfix](#security-hotfix-releases).

A release is driven by a release issue, opened from the *Release Checklist*
template. Assigning it to the agent starts the preparation; the agent's
report on the issue hands the publication over. A person may of course do
the preparation too: the steps are the same.

## Tag conventions

Tags are PEP 440 versions with a `v` prefix. The kind of release decides
where it may be tagged:

| Kind              | Tag         | Example    | Tagged on                      | `stable`          |
|-------------------|-------------|------------|--------------------------------|-------------------|
| Alpha             | `vX.Y.ZaN`  | `v0.5.0a1` | `main` or a feature branch     | does not move     |
| Beta              | `vX.Y.ZbN`  | `v0.5.0b1` | `main` only                    | does not move     |
| Release candidate | `vX.Y.ZrcN` | `v0.5.0rc1`| `main` only                    | does not move     |
| Final             | `vX.Y.Z`    | `v0.5.0`   | `main`, then `stable` advanced | moves to the tag  |

- An alpha of work that has not reached `main` yet, such as a long-running
  feature branch, is tagged on that branch, with the next minor version.
  Everything below applies with that branch in place of `main`.
- A beta or a release candidate says the work is on `main`. Work that is
  still on a branch can only be an alpha.
- A final release and `stable` always agree: `stable`, the repository's
  default branch, is advanced to the tag in the same sitting, and a final
  tag that `stable` does not point at is an unfinished release.

## Preparation (agent)

The work happens on a topic branch `chore/release-X.Y.Z` off the release
branch (the branch named in the release issue), with a merge request back
into it. A step that fails stops the release: report it on the issue rather
than working around it. A fix to the code goes through a merge request of
its own, and the preparation starts again afterwards.

1. **Check the request.** The version is a valid tag of the stated kind and
   higher than the last tag on that line, and the kind is allowed on the
   release branch (table above). The release branch is up to date, its
   working tree is clean, and its latest CI run is green. A feature branch
   only gets push runs when it is listed under `on.push.branches` in the
   workflow; when it is not, say so on the issue and carry on with the
   checks below. Whether to add the branch to the workflow is the person's
   choice, not the agent's.
2. **TalkPipe floor.** The `talkpipe>=…` floors in `pyproject.toml` (the
   dependency and the `composer` extra) name the lowest TalkPipe release
   this version works with, and that release is on PyPI. A release that
   needs a newer one raises the floors and re-locks (`uv lock`) in a merge
   request of its own first. A pre-release floor (`talkpipe>=1.5.0a6`) is
   allowed in a pre-release only.
3. **Changelog.** Rename the `## Unreleased` section in `CHANGELOG.md` to
   `## X.Y.Z (YYYY-MM-DD)` and add a fresh empty `## Unreleased` above it.
   This is the only change in the merge request, unless a later step turns
   up an error in the documentation.
4. **Tests and the code-quality gate.** `pytest`, then
   `TALKPIPE_CHECK_SIGNATURES=1 pytest`, `ruff check .`,
   `ruff format --check .` and `mypy`.
5. **Security.** `bandit` and `safety`, run the way the `security-scan` job
   runs them: the scanners in an environment of their own, scanning the
   packages of a second one that holds the package with no extras. (In
   the development environment `safety` stops with a `TypeError` about
   an `httpx.Timeout` before it scans anything, because that environment
   also holds `httpx2`.) Without a `SAFETY_API_KEY`:

   ```bash
   python -m venv /tmp/scan-tools && /tmp/scan-tools/bin/pip install bandit safety
   python -m venv /tmp/scanned && /tmp/scanned/bin/pip install .
   /tmp/scan-tools/bin/bandit -c pyproject.toml -r src/
   /tmp/scanned/bin/python -m pip freeze --exclude-editable > /tmp/installed.txt
   (cd /tmp && scan-tools/bin/safety check --stdin < installed.txt)
   ```

   `safety check` is run from outside the checkout because it refuses
   the checkout's `.safety-policy.yml`; with a key, the job runs
   `safety scan` in the checkout instead.
6. **Build.** `build` and `twine` are not in the `dev` extra; install
   them first (`pip install build twine`). The tag does not exist yet, so
   give the build the version:

   ```bash
   SETUPTOOLS_SCM_PRETEND_VERSION=X.Y.Z python -m build
   twine check dist/*
   ```

7. **Fresh install.** Install the built wheel with its `composer` extra in
   a new environment, resolved from PyPI the way a user's install is. Check
   that `talkpipe_agents.__version__` is `X.Y.Z` and that importing
   `talkpipe` alone registers `llmAgent` and `scriptTool` (the check the
   `package` job runs). Steps 8 and 9 run in this environment, against the
   wheel and not the checkout.
8. **Run an agent step with a model.** The README's first example, through
   `chatterlang_script`, with a model that can call tools:

   ```bash
   chatterlang_script --logger_levels talkpipe_agents:INFO --script '
     INPUT FROM "What is 17 * 23 + 5?"
     | llmAgent[source="ollama", model="gpt-oss", tools=["calculator"]]
     | print'
   ```

   It exits 0, the log shows the `calculator` call, and the answer is 396.
   A run that answers 396 with no `agent → calculator(...)` line did the
   sum without the tool, which a model does now and then: run it again.
9. **Documentation examples.** Every example on `docs/examples.md`, as
   written, against a real model: the ChatterLang and Python examples are
   run, and each Agent pane example is typed into an offscreen Composer and
   the workflow it builds is run. Once with default models configured and
   once, for the pane, with none:

   ```bash
   export TALKPIPE_DEFAULT_MODEL_SOURCE=ollama TALKPIPE_DEFAULT_MODEL_NAME=<a model that calls tools>
   export TALKPIPE_DEFAULT_EMBEDDING_MODEL_SOURCE=ollama TALKPIPE_DEFAULT_EMBEDDING_MODEL_NAME=<an embedding model>
   QT_QPA_PLATFORM=offscreen python docs/examples/check_examples.py --repeat 5
   QT_QPA_PLATFORM=offscreen python docs/examples/check_examples.py --only pane --no-defaults --repeat 5
   ```

   Use the large model that `docs/examples.md` names under "The model":
   a small one does not meet the bar for the pane, and that is
   documented there, not a finding. When the figures in that table are
   to be renewed, run both sizes and use `--repeat 20` for the large one.
   Run one check at a time: each pane example clears `/tmp/notes_index`
   when it starts, so a second check running beside the first makes its
   search example fail.

   Both exit 0 (every example passed at least 95% of its runs). Read each
   failure the script prints: a workflow that is built wrongly is a
   finding, a right workflow whose model answered badly is noted in the
   report. Name the model in the report. The offline
   `tests/test_examples_doc.py` only proves the page and the script agree;
   it does not replace this step.
10. **Report.** Push the merge request and post one comment on the release
    issue: the result of each step with its evidence (commands, counts, the
    pass count of each example), anything that could not be run and why,
    the merge request link, and the publication commands below with the
    version and branch filled in.

## Publication (person)

1. **Review** the report and the merge request, and merge it. A pre-release
   whose headline is the Agent pane gets a hand-built check as well as the
   script: start `chatterlang_composer`, open the **Agent** tab, ask for
   one of the workflows on `docs/examples.md` and press **Run**.
2. **Wait for CI** on the merge commit to pass.
3. **Push to GitHub and resolve any CI/CD issues.** Push the release
   branch and wait for CI there; it runs jobs the self-hosted server skips
   (CodeQL). Nothing copies commits between the two hosts (`github` here is
   a remote for `https://github.com/sandialabs/talkpipe-agents`; see
   [GitHub setup](#github-setup-once) for the first push). A fix goes
   through a merge request like any other change, and steps 2 and 3 repeat
   on the new commit, so the tag lands on a commit that passes on both
   hosts.

   ```bash
   git push github main
   ```

4. **Tag** the merge commit on the release branch and push the tag:

   ```bash
   git checkout main && git pull
   git tag -a vX.Y.Z -m "vX.Y.Z"
   git push origin vX.Y.Z
   ```

   The tag push runs the gate on the self-hosted server and then
   `publish-registry`, which uploads the sdist and wheel to the server's
   PyPI package registry (`<server>/api/packages/<owner>/pypi`), from where
   `pip install talkpipe-agents==X.Y.Z --index-url <server>/api/packages/<owner>/pypi/simple`
   fetches them on the same network. It authenticates with the
   `PUBLISH_TOKEN` Actions secret (an access token with package write;
   inherited from the owner) and fails loudly when the secret is missing
   or the built version is not the tag's. To turn this off once consumers
   install from PyPI, set the repository Actions variable
   `PUBLISH_REGISTRY` to `false`; the job is then skipped and nothing
   else changes.
5. **Advance `stable`**, for a final release only:

   ```bash
   git push origin vX.Y.Z^{commit}:stable
   ```

6. **Push the tag to GitHub** and, for a final release, `stable`:

   ```bash
   git push github vX.Y.Z
   git push github vX.Y.Z^{commit}:stable   # final releases only
   ```

7. **Publish a release** for the tag on
   [GitHub](https://github.com/sandialabs/talkpipe-agents) (*Releases →
   Draft a new release*), marking alphas, betas and release candidates as
   pre-releases. The `release: published` trigger runs `publish-package`,
   which runs only after the full gate (tests, lint, package build and
   smoke test, security scan) has passed, builds the sdist and wheel,
   `twine check`s them, and uploads to PyPI with the `PYPI_API_TOKEN`
   repository secret. Watch the run finish.
   **Only the GitHub release publishes to PyPI.** A release created on the
   self-hosted server is a record only. `publish-package` also ignores any
   tag that does not start with `v`, so a stray publish cannot upload to
   PyPI.
8. **Verify** with a fresh install. The package has no commands of its
   own, so install it alongside talkpipe, adding `--prerelease allow` for
   an alpha, beta or release candidate:

   ```bash
   uv tool install "talkpipe[all]" --with "talkpipe-agents==X.Y.Z"
   uv tool list --show-with
   ```

   The list should show `talkpipe-agents==X.Y.Z` beside talkpipe, and
   `talkpipe_plugins --list` should show `agents` as loaded.
9. **Close** the release issue.

Nothing is bumped afterwards; the next commit on `main` reports itself as
`X.Y.(Z+1).devN` automatically.

## Security hotfix releases

Everything above describes a **regular release**: it is cut from `main`
(or, for an alpha, a feature branch) and **a person reviews it**. An agent
prepares it, but a person reads the result and does the tagging, pushing
and publishing. That holds for every release except the one kind described
here.

A **security hotfix** may be carried out by an agent from start to finish,
tagging, pushing and publishing included, without review, and only when all
of this is true:

- its purpose is to clear the security advisories GitHub reports against
  `stable` (Dependabot alerts);
- every one of them is cleared by raising a dependency's lower bound in
  `pyproject.toml` and re-locking `uv.lock`, with no change under `src/`;
- beyond the floors it contains at most corrections to documentation and
  to code snippets, examples or tutorials that the upgrade made inaccurate.

Anything else is not a hotfix: a change to the source, a new feature, an
advisory with no patched version, a code-scanning or container-scan finding,
a floor that another dependency's cap forbids. That work goes through
`main` as a regular release, with human review. This autonomous procedure
never applies to a regular release.

A hotfix differs from the steps above in these points and no others:

1. **Branch.** It branches off `stable`, not `main`, as
   `chore/security-floors-YYYYMMDD`: the last release plus the floors, and
   nothing from development.
2. **Version.** The next PATCH after the release `stable` points at.
3. **Checks.** Every preparation step above still applies, on that branch.
   Two more: every version the lock moves to must have been on PyPI for at
   least three days, and the suite packages that depend on this one (see
   *Downstream*) must still install together with it, in their released
   versions.
4. **CI.** The branch's final commit must pass on Gitea **and** on GitHub
   before `stable` moves. A merge request into `stable` starts no run; the
   evidence is the push run of the `chore/**` branch.
5. **Merge, tag, publish.** Only then is `stable` advanced, to the same
   commit on both hosts. The tag goes on that commit on `stable` rather than
   on `main`, and the GitHub release is published as in publication step 7.
6. **Afterwards**, as part of the same hotfix, the agent merges `stable`
   back into `main` through a merge request on Gitea, so `main` carries
   the tag and the floors. When CI passes on the merged `main` there, it
   pushes `main` to GitHub and checks CI there as well. It stops for a
   person if the merge conflicts anywhere other than the changelog, the
   lock file or a dependency floor, if GitHub's `main` holds commits that
   Gitea's does not, or if CI fails.

The agent stops and hands the release to a person as soon as one of the
conditions fails, CI fails for a reason that is not an infrastructure fault,
or the testing turns up anything beyond the corrections named above.

## Downstream

`talkpipe_vault` uses this package for its agent search and pins a floor
on it. When a release adds API it relies on, or when the major version
changes, raise its floor in a follow-up merge request there.

## GitHub setup, once

The public repository is `https://github.com/sandialabs/talkpipe-agents`.
To set it up:

1. **Create the repository empty** — no README, license or `.gitignore`
   seeded, so the first push is a fast-forward.
2. **Push the history** from a clone of the self-hosted repository, then
   make `stable` the default branch (*Settings → General → Default branch*).
   GitHub defaults to `main` otherwise, and visitors would land on
   unreleased work:

   ```bash
   git remote add github git@github.com:sandialabs/talkpipe-agents.git
   git push github main stable --tags
   ```

3. **Secrets** (*Settings → Secrets and variables → Actions*):
   - `PYPI_API_TOKEN` — the token `publish-package` uploads with. The
     project does not exist on PyPI until the first upload, and PyPI only
     scopes tokens to existing projects, so this first token is
     account-wide; replace it with one scoped to `talkpipe-agents` once the
     first release is up.
   - `SAFETY_API_KEY` — optional. Present, `security-scan` uses Safety's
     commercial database gated by `.safety-policy.yml`; absent, it falls back
     to the free `safety check` database and still fails on a known
     vulnerability.
4. **Code scanning**: `codeql-analysis` runs from the workflow (*advanced
   setup*). Leave CodeQL's *default setup* off — GitHub rejects workflow
   uploads while it is on.

Nothing in the workflow refers to the self-hosted server by name; the jobs
that need github.com (`codeql-analysis`, `publish-package`, the Codecov and
artifact uploads) are gated on `github.server_url` and the jobs that need
the self-hosted server (`publish-registry`) on its opposite, so the same
file runs on both hosts.
