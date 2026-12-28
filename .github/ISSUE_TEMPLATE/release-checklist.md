---
name: Release Checklist
about: Prepare a release (agent) and publish it (person)
title: Release vX.Y.Z
labels: ''
assignees: ''

---

- **Version:** vX.Y.Z
- **Kind:** alpha | beta | release candidate | final
- **Release branch:** main

An alpha may be tagged on `main` or a feature branch; a beta or a release
candidate on `main` only; a final release on `main`, with `stable` advanced
to it. The steps are described in RELEASING.md.

## Preparation (agent)

Assign this issue to the agent. It works through these and reports here. It
does not tag, push tags, move `stable` or publish.

- [ ] Version, kind and branch agree; the branch is up to date and CI is green
- [ ] The `talkpipe>=…` floors name a TalkPipe release that is on PyPI and that this release works with
- [ ] CHANGELOG: `Unreleased` renamed to the version, merge request opened
- [ ] Unit tests, the signature check, ruff and mypy pass
- [ ] bandit and safety pass (the scanners in an environment of their own, as RELEASING.md step 5 shows)
- [ ] sdist and wheel build with the release version and pass `twine check`
        - pip install build twine
        - SETUPTOOLS_SCM_PRETEND_VERSION=X.Y.Z python -m build
        - twine check dist/*
- [ ] Wheel installs with `[composer]` in a new environment, reports the version, and importing talkpipe registers `llmAgent` and `scriptTool`
- [ ] In that environment, `chatterlang_script` runs an `llmAgent[...]` step that calls a tool, against a real model
- [ ] In that environment, every example on docs/examples.md passes with a real model, with default models configured and, for the Agent pane, with none
        - QT_QPA_PLATFORM=offscreen python docs/examples/check_examples.py --repeat 5
        - QT_QPA_PLATFORM=offscreen python docs/examples/check_examples.py --only pane --no-defaults --repeat 5
- [ ] Report posted here, with the publication commands filled in

## Publication (person)

- [ ] Report and merge request reviewed; merge request merged
- [ ] CI green on the merge commit
- [ ] Push to GitHub and resolve any CI/CD issues
- [ ] Tag created and pushed; `publish-registry` finished
- [ ] Final release only: `stable` advanced to the tag
- [ ] Tag (and `stable`) pushed to GitHub
- [ ] Release created on GitHub (marked as a pre-release unless final); `publish-package` finished
- [ ] `uv tool install "talkpipe[all]" --with "talkpipe-agents==X.Y.Z" [--prerelease allow]` installs the version
