"""Preserve find's literal semicolon through OpenHands v0.25 shell escaping."""
import copy
import sys
from functools import wraps


def quote_find_terminators(command):
    if r"\;" not in command or "find" not in command:
        return command
    import bashlex

    try:
        nodes = bashlex.parse(command)
    except (ValueError, NotImplementedError, RecursionError, bashlex.errors.ParsingError):
        return command
    edits = []
    while nodes:
        node = nodes.pop()
        if node.kind in ("list", "pipeline"):
            nodes.extend(node.parts)
        elif node.kind == "command":
            words = [part for part in node.parts if part.kind == "word"]
            if not words or words[0].word not in ("find", "/usr/bin/find", "/bin/find"):
                continue
            pending = False
            for part in words[1:]:
                if not pending:
                    pending = part.word in ("-exec", "-execdir", "-ok", "-okdir")
                elif part.word in (";", "+"):
                    if command[slice(*part.pos)] == r"\;":
                        edits.append(part.pos)
                    pending = False
    for start, end in sorted(edits, reverse=True):
        command = command[:start] + "';'" + command[end:]
    return command


def install(runtime_cls, cmd_cls):
    original = runtime_cls.send_action_for_execution
    if getattr(original, "_swe_find_fix", False):
        return

    @wraps(original)
    def send(runtime, action):
        if isinstance(action, cmd_cls) and not action.is_input:
            command = quote_find_terminators(action.command)
            if command != action.command:
                # Preserve sampled text and OpenHands action history.
                action = copy.copy(action)
                action.command = command
                print("SWE_FIND_TERMINATOR_FIXED", file=sys.stderr, flush=True)
        return original(runtime, action)

    send._swe_find_fix = True
    runtime_cls.send_action_for_execution = send
