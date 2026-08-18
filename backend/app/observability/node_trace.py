"""Per-node timing and state-delta capture, applied at graph wiring time.

`traced_node` opens an OTel span and records nothing, so with the default
`OTEL_EXPORTER=none` there is no answer to "which nodes ran, in what
order, for how long" -- which is most of what you want when a turn
misbehaves. This wraps each node as it is registered in `build_graph()`
and records that into the active TurnCollector instead.

**This does not put observability into graph state**, and it must not
start to: the wrapper reads the node's *return value* in the wiring layer
and writes to the ContextVar collector. `ConversationState` gains no
field and the Redis checkpoint gains no bytes.

Wrapping at registration rather than decorating each node is deliberate:

  - the recorded name is the same literal passed to `add_node`, so it
    can't drift from the graph's own node names the way `traced_node`'s
    separate `span_name` already has (`intent_router` is spanned as
    `"route"`);
  - `tool_executor` is a prebuilt `ToolNode` *instance*, not a function,
    so there is nothing there to decorate;
  - a node's returned partial update already *is* the state delta, so
    there is no before/after diffing to do.
"""

import inspect
import time
from typing import Any, Callable, Optional

from langchain_core.runnables import RunnableConfig

from app.observability.state_delta import summarize_update
from app.observability.turn_context import get_collector, record_node


def observed_node(name: str, node: Any) -> Callable:
    """Wrap a graph node so its duration and state delta are recorded."""

    # `config` must be annotated as a real RunnableConfig (not Any) or
    # LangGraph warns at add_node time -- which is also why this module
    # skips `from __future__ import annotations`: LangGraph inspects the
    # resolved annotation, and a stringized one never matches. It has to
    # be *accepted* here so it can be forwarded to Runnable nodes below.
    async def run(state: Any, config: Optional[RunnableConfig] = None) -> Any:
        collector = get_collector()
        started = time.perf_counter()
        at_ms = (started - collector.started_at) * 1000 if collector else 0.0
        result: Any = None
        try:
            if hasattr(node, "ainvoke"):
                # ToolNode and any other Runnable. Forwarding `config` is
                # load-bearing -- dropping it severs callback/config
                # propagation into the tools.
                result = await node.ainvoke(state, config)
            else:
                result = node(state)
                if inspect.isawaitable(result):
                    result = await result
            return result
        finally:
            record_node(
                name,
                at_ms,
                (time.perf_counter() - started) * 1000,
                summarize_update(result),
            )

    return run
