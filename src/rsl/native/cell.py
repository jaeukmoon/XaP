"""Run one short router-written program that calls skills, without giving it the Python runtime.

The program sees only the listed skills, a few plain builtins and the modules math, json and re.
It is checked before anything moves, then executed with a skill-call budget and a line budget.
"""
import ast
import builtins
import inspect
import json
import math
import re
import sys
import traceback

from .robot import EpisodeEnded

MODULES = {"math": math, "json": json, "re": re}
SAFE_BUILTINS = {name: getattr(builtins, name) for name in (
    "abs", "min", "max", "range", "len", "round", "float", "int", "str", "bool", "list", "dict", "tuple", "set",
    "enumerate", "zip", "sum", "sorted", "reversed", "isinstance", "any", "all", "Exception", "ValueError",
    "KeyError", "TypeError", "IndexError", "ZeroDivisionError")}
# One sub-goal per router turn: a small model picks the next step well, and plans a whole task badly.
MAX_CHARS, MAX_SKILL_CALLS, MAX_LINES = 2000, 4, 20000
HELP = """A step is one ```python code block: a short program that calls the tools above.
- At most {calls} tool calls and about 10 lines. Its tool results, print(...) output and any error come
  back to you with a new image before the next step.
- Every tool returns a dict {{"ok": bool, "measured": dict, "why": str}}; result["x"] also reads measured["x"].
- Keep each result in a variable. Calling a tool again repeats its motion.
- stop(why) ends the program early; the robot stays as it is.
- Available without import: math, json, re. No other imports, no while loops."""


class Result(dict):
    """A skill result that also answers result["x"] from its measured values."""

    def __missing__(self, key):
        measured = dict.get(self, "measured")
        if isinstance(measured, dict) and key in measured:
            return measured[key]
        raise KeyError(key)


class Group:
    """Skills that share a module prefix, called as prefix.name(...)."""


class Stop(Exception):
    pass


class Budget(Exception):
    pass


class StepLimit(Exception):
    """The program reached the tool calls allowed in one reply; what ran stands, the rest waits a turn."""


def check(code, functions):
    """Static problems that must be fixed before anything moves. Returns the syntax tree."""
    if not isinstance(code, str) or not code.strip() or len(code) > MAX_CHARS:
        raise ValueError(f"send a program of at most {MAX_CHARS} characters")
    tree = ast.parse(code)
    taken = {name.split(".")[0] for name in functions} | {"stop", *MODULES}
    for node in ast.walk(tree):
        line = getattr(node, "lineno", "?")
        if isinstance(node, ast.ImportFrom) or (isinstance(node, ast.Import) and any(
                alias.name not in MODULES or alias.asname for alias in node.names)):
            raise ValueError(f"line {line}: only math, json and re exist, and they need no import")
        elif isinstance(node, (ast.While, ast.ClassDef, ast.Global, ast.Nonlocal, ast.AsyncFunctionDef,
                               ast.Await, ast.Yield, ast.YieldFrom)):
            raise ValueError(f"line {line}: {type(node).__name__.lower()} is not available; "
                             f"use for ... in range(...) and plain functions")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise ValueError(f"line {line}: names starting with an underscore are not available")
        elif isinstance(node, ast.Name) and node.id.startswith("__") and node.id != "__name__":
            raise ValueError(f"line {line}: {node.id} is not available")
        elif isinstance(node, (ast.Name, ast.arg, ast.FunctionDef)):
            name = node.id if isinstance(node, ast.Name) else node.arg if isinstance(node, ast.arg) else node.name
            stored = not isinstance(node, ast.Name) or isinstance(node.ctx, ast.Store)
            if stored and name in taken:
                raise ValueError(f"line {line}: {name} is a tool name; store your value under another name")
    return tree


def run_program(robot, code, functions, max_skill_calls=MAX_SKILL_CALLS):
    """Execute a checked program. Returns a skill-style result that lists what ran and what was printed.

    Raises SyntaxError or ValueError before anything moves. A program cannot end the episode: the runtime
    keeps the plan and decides when it is finished. When the simulator ends the episode mid-program, the
    result still lists what ran.
    """
    tree = check(code, functions)
    printed, history = [], []

    def bind(name):
        function = functions[name]
        signature = inspect.signature(function)

        def call(*args, **kwargs):
            if len(history) >= max_skill_calls:
                raise StepLimit
            try:
                bound = signature.bind(robot, *args, **kwargs)
            except TypeError as error:
                raise TypeError(f"{name}: {error}; expected {name}{_without_robot(signature)}") from None
            arguments = dict(list(bound.arguments.items())[1:])
            try:
                result = function(robot, **arguments)
            except EpisodeEnded:
                history.append({"skill": name, "args": arguments, "ok": None, "measured": {},
                                "why": "the episode ended during this call"})
                raise
            if not (isinstance(result, dict) and {"ok", "measured", "why"} <= set(result)):
                result = {"ok": False, "measured": {}, "why": f"skill {name} broke the return contract"}
            history.append({"skill": name, "args": arguments, "ok": result["ok"], "measured": result["measured"],
                            "why": result["why"]})
            return Result(result)
        return call

    def stop(*why):
        if why:
            printed.append("stopped: " + " ".join(map(str, why)))
        raise Stop

    namespace = {"__name__": "__main__", **MODULES, "stop": stop,
                 "__builtins__": {**SAFE_BUILTINS, "exit": stop, "quit": stop,
                                  "__import__": lambda name, *_, **__: MODULES[name],
                                  "print": lambda *values, **_: printed.append(" ".join(map(str, values))[:300])}}
    for name in functions:
        prefix, _, attribute = name.partition(".")
        if attribute:
            setattr(namespace.setdefault(prefix, Group()), attribute, bind(name))
        else:
            namespace[name] = bind(name)

    lines = 0

    def count(frame, event, _):
        nonlocal lines
        if frame.f_code.co_filename != "<program>":
            return None
        if event == "line":
            lines += 1
            if lines > MAX_LINES:
                raise Budget("the program ran too long")
        return count

    error = ended = None
    limited = False
    previous = sys.gettrace()
    sys.settrace(count)
    try:
        exec(compile(tree, "<program>", "exec"), namespace)
    except Stop:
        pass
    except StepLimit:
        limited = True
    except EpisodeEnded as end:
        ended = str(end)  # keep what ran: the record of the last program is what a reviewer reads
    except Exception as failure:
        frames = [f for f in traceback.extract_tb(failure.__traceback__) if f.filename == "<program>"]
        where = f" on line {frames[-1].lineno}" if frames else ""
        error = f"{type(failure).__name__}{where}: {failure}"
    finally:
        sys.settrace(previous)
    measured = {"calls": history, "printed": printed[-12:]}
    if ended:
        return {"ok": ended == "success", "measured": measured, "why": f"episode ended: {ended}"}
    if error:
        ran = ", ".join(call["skill"] for call in history) or "nothing"
        return {"ok": False, "measured": measured,
                "why": f"your program stopped: {error}. Already executed: {ran}. Send a corrected program for "
                       f"what is still left."}
    if not history:
        return {"ok": True, "measured": measured, "why": "the program ran without calling a tool"}
    why = history[-1]["why"]
    if limited:
        why += f" (the program stopped after {max_skill_calls} tool calls: one step per reply, continue in the next)"
    return {"ok": bool(history[-1]["ok"]), "measured": measured, "why": why}


def _without_robot(signature):
    return str(signature.replace(parameters=list(signature.parameters.values())[1:]))
