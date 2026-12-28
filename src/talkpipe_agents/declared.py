"""What the segments declare to talkpipe's tools: categories, types and
checks.

talkpipe 1.5 lets a segment declare what it is for (the category the
Composer lists it under, with a title and words to find it by), the types
it takes and emits (so the
ChatterLang compiler and the Composer can tell where it fits), mark the
parameters the configuration fills in, and declare a *check* that finds
out whether the outside service it needs can be used. This package
still supports older talkpipe releases, which have none of that: there
the declarations below do nothing, and the segments work as before.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar

from talkpipe.util.constants import TALKPIPE_MODEL_NAME, TALKPIPE_SOURCE

from .models import build_agent_model

_C = TypeVar("_C")

try:
    from talkpipe.pipe.check import CheckFailed, declare_check
    from talkpipe.pipe.signature import ConfiguredBy
except ImportError:  # talkpipe before 1.5: nothing to declare to

    class CheckFailed(Exception):  # type: ignore[no-redef]  # same role
        """Stands in for talkpipe's, which older releases lack."""

    def declare_check(  # type: ignore[misc]  # same signature, no effect
        run: Callable[[dict[str, Any]], str | None], *, depends_on: Any = None
    ) -> Callable[[_C], _C]:
        return lambda component: component

    class ConfiguredBy:  # type: ignore[no-redef]  # inert marker
        def __init__(self, key: str, default: Any = None) -> None:
            self.key, self.default = key, default


def declare_category(
    category: str, *, title: str = "", words: str = ""
) -> Callable[[_C], _C]:
    """What a segment is for: its category, the title a list for people
    gives it and more words to find it by (talkpipe 1.5.0b1 and later).

    Set as the ``__category__`` attribute, which talkpipe's
    ``declare_category`` also sets and which older releases ignore, so
    this works on every talkpipe this package supports.
    """

    def apply(component: _C) -> _C:
        component.__category__ = {  # type: ignore[attr-defined]  # any class
            "category": category,
            "title": title,
            "words": words,
        }
        return component

    return apply


#: The markers for ``model`` and ``source``: like ``llmPrompt``'s, they fall
#: back to talkpipe's configured defaults.
MODEL_CONFIGURED = ConfiguredBy(TALKPIPE_MODEL_NAME)
SOURCE_CONFIGURED = ConfiguredBy(TALKPIPE_SOURCE)

#: What the model is asked when it is tested: one short reply.
CHECK_PROMPT = "Reply with the single word OK."


def check_agent_model(params: dict[str, Any]) -> str:
    """The check of ``llmAgent`` and ``judgeFindings``: build the agent
    model their parameters name (``source``, ``model``, ``model_params``,
    or the configured defaults) and have it answer one short prompt.

    That sends the provider one very small request. A model that cannot be
    built (no model configured, an unknown source, a missing extra) or does
    not answer raises, with the reason.
    """
    if params.get("generate") is not None:
        return "judges with the generate function it was given"
    from talkpipe.llm.config import resolve_source_and_model

    try:
        source, model = resolve_source_and_model(
            params.get("source"), params.get("model")
        )
        built = build_agent_model(
            source,
            model,
            temperature=params.get("temperature"),
            params=params.get("model_params"),
        )
    except (ValueError, ImportError) as e:
        raise CheckFailed(str(e)) from None
    from strands import Agent

    try:
        Agent(model=built, callback_handler=None)(CHECK_PROMPT)
    except Exception as e:
        # the provider's own error says what is wrong (no server, no model)
        raise CheckFailed(
            f"model '{model}' did not answer via {source}: {type(e).__name__}: {e}"
        ) from None
    return f"model '{model}' answered via {source}"
