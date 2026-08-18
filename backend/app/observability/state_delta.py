"""Summarize the partial state update a graph node returns.

A LangGraph node returns only the keys it changed, so the returned dict
*is* the turn's state transition -- there is no before/after snapshot to
diff. This module turns that dict into something small and JSON-safe
enough to store next to the turn trace.

Two rules drive everything here:

  - **`messages` is never dumped wholesale.** It holds LangChain message
    objects carrying the full prompt and the full response; serializing
    them would put the whole conversation in the trace store twice over
    and would not survive `json.dumps` without a `default=` fallback.
    Each message collapses to its type, a character count, and any tool
    names it called. The agent's actual reply reaches the trace once,
    through `record_response_text`.
  - **Nothing may raise.** This runs in the `finally` of every node
    execution, so a summarizer that throws would take down a turn to
    record a debugging detail. Unknown objects degrade to their type
    name rather than being coerced.

Messages are duck-typed rather than imported: keeping this module free of
any `app.agent` / langchain import is what lets the trace viewer read a
record without loading LangChain.
"""

from __future__ import annotations

_MAX_STR = 200  # chars kept per string value
_MAX_ITEMS = 12  # dict/list entries kept per container
_MAX_DEPTH = 3
_MAX_MESSAGES = 8


def _message_text_len(content: object) -> int:
    """Character count of a message's content, whatever shape it takes.

    Anthropic returns a list of content blocks; everything else is a
    plain string. Neither is worth storing -- only its size.
    """
    if isinstance(content, str):
        return len(content)
    if isinstance(content, list):
        total = 0
        for block in content:
            if isinstance(block, dict):
                total += len(block.get("text") or "")
            elif isinstance(block, str):
                total += len(block)
        return total
    return 0


def _summarize_message(message: object) -> dict:
    summary: dict = {
        "type": getattr(message, "type", None) or type(message).__name__,
        "chars": _message_text_len(getattr(message, "content", None)),
    }
    tool_calls = getattr(message, "tool_calls", None)
    if tool_calls:
        names = []
        for call in tool_calls:
            if isinstance(call, dict):
                names.append(call.get("name"))
            else:
                names.append(getattr(call, "name", None))
        summary["tools"] = [n for n in names if n]
    return summary


def _summarize_value(value: object, depth: int = 0) -> object:
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return value if len(value) <= _MAX_STR else value[:_MAX_STR] + "…"
    if depth >= _MAX_DEPTH:
        return type(value).__name__
    if isinstance(value, dict):
        out = {}
        for key, item in list(value.items())[:_MAX_ITEMS]:
            out[str(key)] = _summarize_value(item, depth + 1)
        if len(value) > _MAX_ITEMS:
            out["…"] = f"+{len(value) - _MAX_ITEMS} more"
        return out
    if isinstance(value, (list, tuple, set)):
        items = list(value)
        out_list = [_summarize_value(item, depth + 1) for item in items[:_MAX_ITEMS]]
        if len(items) > _MAX_ITEMS:
            out_list.append(f"…+{len(items) - _MAX_ITEMS} more")
        return out_list
    return type(value).__name__


def summarize_update(update: object) -> dict:
    """`{field: summary}` for one node's returned partial state.

    Returns `{}` for anything that isn't a dict -- a node that returned
    None, or a Command object, still gets a timeline entry, just with no
    delta attached.
    """
    if not isinstance(update, dict):
        return {}

    summary: dict = {}
    for key, value in update.items():
        if key == "messages":
            messages = value if isinstance(value, list) else [value]
            summary["messages"] = {
                "appended": len(messages),
                "items": [_summarize_message(m) for m in messages[:_MAX_MESSAGES]],
            }
            continue
        try:
            summary[str(key)] = _summarize_value(value)
        except Exception:  # never break a turn to record a detail
            summary[str(key)] = type(value).__name__
    return summary
