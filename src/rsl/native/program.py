"""Run one episode: each turn the router writes a short program of skill calls, the skills move the robot.

This is the "router adapter" in our own runtime: the small model sees only the shared harness,
the task note, the tool list and the latest result + image, and answers with one Python code block.
Scripted routers and tests may still pass a single call as {"tool": name, "args": {...}}.
"""
import base64
from functools import wraps
import importlib.util
import inspect
import json
from pathlib import Path
import re
import time
import urllib.request

import numpy as np

from .images import png_bytes
from .cell import HELP, Finish, run_program
from .robot import EpisodeEnded

BUILTINS = {"done": "Finish: the goal is confirmed. args: {\"answer\": str}",
            "give_up": "Stop: no available skill can do the next step. args: {\"reason\": str}"}


# ---- loading the library snapshot ------------------------------------------------------------
def require_observation_protocol(workspace):
    from ..library import version
    declaration = Path(workspace) / "harness" / "OBSERVATIONS.md"
    if declaration.is_file():
        text = declaration.read_text(encoding="utf-8")
        if "fixed camera intrinsics and mounting transforms" in text:
            return "rgb_proprio_fixed_camera_calibration"
        if "Never provide depth" in text and "camera intrinsics or extrinsics" in text:
            return "amp1_robodojo_rgb_proprio_no_calibration"
        raise ValueError("Unrecognized observation protocol in OBSERVATIONS.md")
    # These frozen pre-declaration snapshots were audited together for pickup transfer.
    if version(workspace) in {"5d38876358de", "fa220f061653"}:
        return "rgb_proprio_fixed_camera_calibration_and_table_plane"
    raise ValueError("The library needs an observation protocol declaration.")


def load_skills(workspace):
    """Import every skill module; skill modules may import each other by file name."""
    import sys
    require_observation_protocol(workspace)
    skills_dir = str((Path(workspace) / "skills").resolve())
    if skills_dir in sys.path:
        sys.path.remove(skills_dir)
    sys.path.insert(0, skills_dir)
    # Skills import siblings by bare name. A new snapshot must resolve its own siblings.
    for stem, mod in list(sys.modules.items()):
        source = getattr(mod, "__file__", None)
        if source and Path(source).parent.name == "skills" and Path(source).stem == stem:
            del sys.modules[stem]
    skills = {}
    for path in sorted((Path(workspace) / "skills").glob("*.py")):
        spec = importlib.util.spec_from_file_location(f"rsl_skill_{path.stem}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for name, fn in vars(module).items():
            if inspect.isfunction(fn) and fn.__module__ == module.__name__ and not name.startswith("_"):
                params = list(inspect.signature(fn).parameters)
                if params and params[0] == "robot":
                    skills[f"{path.stem}.{name}"] = fn
    return skills


def tool_table(workspace, task, skills):
    """Task profile tools if the task has one, otherwise every shared skill."""
    profile_path = Path(workspace) / "tasks" / task / "router.json"
    note = ""
    if profile_path.is_file():
        profile = json.loads(profile_path.read_text(encoding="utf-8"))
        note = profile["note"]
        tools = {name: spec["skill"] for name, spec in profile["tools"].items()}
    else:
        tools = {name: name for name in skills}
    missing = [skill for skill in tools.values() if skill not in skills]
    if missing:
        raise ValueError(f"Profile for {task} names unknown skills: {missing}")
    return note, tools


def describe(name, fn):
    params = [p for p in inspect.signature(fn).parameters.values() if p.name != "robot"]
    args = ", ".join(p.name if p.default is inspect._empty else f"{p.name}={p.default!r}" for p in params)
    doc = (inspect.getdoc(fn) or "").splitlines()
    return f"- {name}({args}): {doc[0] if doc else ''}"


# ---- routers --------------------------------------------------------------------------------
class ScriptedRouter:
    """Fixed sequence of calls, for smoke tests and debugging skills."""

    def __init__(self, calls):
        self.calls = list(calls)

    def decide(self, system, turn, image_png):
        return self.calls.pop(0) if self.calls else {"tool": "give_up", "args": {"reason": "script finished"}}


class ChatRouter:
    """A small model behind an OpenAI-compatible /chat/completions endpoint (llama.cpp, vLLM, sglang)."""

    def __init__(self, base_url, model, api_key=None, temperature=0.0, max_tokens=1200, timeout_s=120, retries=2,
                 extra_body=None, memory_turns=0):
        self.base_url, self.model, self.api_key = base_url.rstrip("/"), model, api_key
        self.temperature, self.max_tokens, self.timeout_s, self.retries = temperature, max_tokens, timeout_s, retries
        self.extra_body = dict(extra_body or {})  # e.g. {"chat_template_kwargs": {"enable_thinking": false}}
        # One router serves one episode. It can show the model its own last few turns, as text without images.
        self.memory_turns, self.past, self.last_reply = memory_turns, [], ""
        self.requests = 0
        self.request_seconds = 0.0
        self.reported_usage = 0
        self.input_tokens = self.output_tokens = 0

    def request_stats(self):
        return {"model": self.model, "requests": self.requests, "http_s": self.request_seconds,
                "requests_with_token_usage": self.reported_usage,
                "input_tokens_reported": self.input_tokens if self.reported_usage else None,
                "output_tokens_reported": self.output_tokens if self.reported_usage else None}

    def _post(self, messages):
        body = json.dumps({"model": self.model, "messages": messages, "temperature": self.temperature,
                           "max_tokens": self.max_tokens, **self.extra_body}).encode()
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(self.base_url + "/chat/completions", body, headers)
        self.requests += 1
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                answer = json.loads(response.read())
        finally:
            self.request_seconds += time.perf_counter() - started
        usage = answer.get("usage") or {}
        if isinstance(usage.get("prompt_tokens"), int) and isinstance(usage.get("completion_tokens"), int):
            self.reported_usage += 1
            self.input_tokens += usage["prompt_tokens"]
            self.output_tokens += usage["completion_tokens"]
        return answer["choices"][0]["message"]["content"] or ""

    def decide(self, system, turn, image_png):
        content = [{"type": "text", "text": turn}]
        if image_png is not None:
            content.append({"type": "image_url", "image_url": {
                "url": "data:image/png;base64," + base64.b64encode(image_png).decode()}})
        messages = [{"role": "system", "content": system}]
        for earlier_turn, earlier_reply in self.past[len(self.past) - self.memory_turns:]:
            messages += [{"role": "user", "content": earlier_turn}, {"role": "assistant", "content": earlier_reply}]
        messages.append({"role": "user", "content": content})
        for _ in range(self.retries + 1):
            reply = self.last_reply = self._post(messages)
            call = parse_call(reply)
            if call is not None:
                self.past.append((turn, reply))
                return call
            messages += [{"role": "assistant", "content": reply},
                         {"role": "user", "content": "Reply with exactly one ```python code block."}]
        return {"tool": "give_up", "args": {"reason": "router produced no program"}}


class VisionClient:
    """Lets perception skills ask a VLM about one image: robot.vlm(prompt, png) -> text."""

    def __init__(self, base_url, model, api_key=None, max_tokens=200, timeout_s=120, extra_body=None):
        self.chat = ChatRouter(base_url, model, api_key=api_key, max_tokens=max_tokens, timeout_s=timeout_s,
                               extra_body=extra_body)

    def __call__(self, prompt, png):
        content = [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}},
                   {"type": "text", "text": prompt}]
        return self.chat._post([{"role": "user", "content": content}])


def parse_call(text):
    """One fenced Python program, or a single JSON tool call."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text, flags=re.S)
    if blocks:
        return {"tool": "run_program", "args": {"code": blocks[0]}} if len(blocks) == 1 else None
    for match in re.finditer(r"\{", text):
        try:
            call, _ = json.JSONDecoder().raw_decode(text[match.start():])
        except ValueError:
            continue
        if isinstance(call, dict) and isinstance(call.get("tool"), str) and isinstance(call.get("args", {}), dict):
            return {"tool": call["tool"], "args": call.get("args", {})}
    return None


# ---- the episode loop -----------------------------------------------------------------------
def prompt_parts(workspace, task):
    """Skills, tool table, task note and the router's system prompt for one task."""
    skills = load_skills(workspace)
    note, tools = tool_table(workspace, task, skills)
    harness = "\n\n".join(p.read_text(encoding="utf-8") for p in sorted((Path(workspace) / "harness").glob("*.md")))
    tool_lines = [describe(name, skills[skill]) for name, skill in tools.items()]
    # A small model keeps a rule about names only when the names themselves are written out.
    taken = ", ".join(sorted({name.split(".")[0] for name in tools} | {"stop", "done", "give_up"}))
    system = (harness + "\n\n# Tools\n" + "\n".join(tool_lines) + "\n\n# How to reply\n" + HELP
              + f"\n- Never assign a value to these names: {taken}.")
    return skills, tools, note, system


def turn_text(instruction, note, remaining_steps, last):
    return (f"Task: {instruction}\nTask note: {note or '(none)'}\nRemaining control steps: {remaining_steps}\n"
            f"Last result: {last}")


def run_episode(robot, workspace, task, router, log_path, max_calls=20, camera="cam_high"):
    skills, tools, note, system = prompt_parts(workspace, task)
    executed = []

    def traced(name, fn):
        @wraps(fn)
        def call(robot, **args):
            event = {"skill": name, "args": args, "start_step": robot.step_id, "ok": None}
            executed.append(event)
            started = time.perf_counter()
            try:
                result = fn(robot, **args)
                if isinstance(result, dict):
                    event["ok"] = result.get("ok")
                return result
            except EpisodeEnded:
                event["ok"] = robot.success
                raise
            except TypeError as error:
                if error.__traceback__.tb_next is None:
                    executed.pop()
                raise
            finally:
                event.update(end_step=robot.step_id, seconds=time.perf_counter() - started)
        return call

    dispatch = {alias: traced(fn, skills[fn]) for alias, fn in tools.items()}
    last = "Nothing has run yet."
    calls, outcome, acted, failed_program, failed_why = 0, "call budget exhausted", False, None, ""
    with Path(log_path).open("w", encoding="utf-8", buffering=1) as log:
        while calls < max_calls and not robot.ended:
            turn = turn_text(robot.instruction, note, robot.remaining_steps, last)
            clock = time.perf_counter()
            call = router.decide(system, turn, png_bytes(robot.images()[camera]))
            decide_s = time.perf_counter() - clock
            calls += 1
            executed.clear()
            name, args = call["tool"], call.get("args", {})
            if name in BUILTINS:
                outcome = f"{name}: {json.dumps(args)}"
                log.write(json.dumps({"call": call, "decide_s": decide_s, "step": robot.step_id,
                                      "executed_skills": []}) + "\n")
                break
            clock, step_before = time.perf_counter(), robot.step_id
            if name == "run_program" and failed_program == (args.get("code"), robot.step_id):
                # The model sees one turn at a time, so it can send a failed program again unchanged.
                res = {"ok": False, "measured": {}, "why": "this is the same program as last turn and nothing has "
                       f"changed, so it fails the same way: {failed_why} Send a different program, or "
                       "give_up(reason) if no tool can do it."}
            elif name == "run_program":
                try:
                    res = run_program(robot, args.get("code"), dispatch)
                except (SyntaxError, ValueError) as error:
                    res = {"ok": False, "measured": {}, "why": f"nothing ran; fix your program: {error}"}
                except Finish as finish:
                    if finish.tool == "done" and not acted:
                        res = {"ok": False, "measured": {}, "why": "done() refused: no tool has run in this "
                               "episode. Send the program that does the task."}
                    else:
                        outcome = f"{finish.tool}: {json.dumps({'text': finish.text})}"
                        log.write(json.dumps({"call": call, "result": {"ok": True, "measured": {}, "why": outcome},
                                              "decide_s": decide_s, "executed_skills": executed,
                                              "skill_s": time.perf_counter() - clock, "step": robot.step_id},
                                             default=str) + "\n")
                        break
            elif name not in tools:
                res = {"ok": False, "measured": {}, "why": f"unknown tool {name}; choose one from the list"}
            else:
                try:
                    res = dispatch[name](robot, **args)
                    if not (isinstance(res, dict) and {"ok", "measured", "why"} <= set(res)):
                        res = {"ok": False, "measured": {}, "why": f"skill {name} broke the return contract"}
                except EpisodeEnded as ended:
                    res = {"ok": robot.success, "measured": {}, "why": f"episode ended: {ended}"}
                except TypeError as error:
                    res = {"ok": False, "measured": {}, "why": f"bad arguments for {name}: {error}"}
            acted = acted or bool(executed)
            repeated = res["why"].startswith("this is the same program")
            if name == "run_program" and not res["ok"] and robot.step_id == step_before and not repeated:
                failed_program, failed_why = (args.get("code"), robot.step_id), res["why"]  # nothing moved
            last = json.dumps(res, default=str)
            log.write(json.dumps({"call": call, "result": res, "decide_s": decide_s, "executed_skills": executed,
                                  "skill_s": time.perf_counter() - clock, "step": robot.step_id}, default=str) + "\n")
        if robot.ended:
            outcome = "native success" if robot.success else "native end without success"
    return {"calls": calls, "outcome": outcome, "steps": robot.step_id, "success": robot.success}
