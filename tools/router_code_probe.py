"""Base evaluation of the router model's own coding ability, on a fake table with fake skills.

Each case gives the model a harness text, a head-camera frame, a skill list and one request. The reply is
run against a small world model and scored by the final world state, so the probe measures behaviour,
not wording. Cases are grouped by the language feature they need. Nothing here is task-specific: the
probe is for comparing harness texts, reply formats and runtime behaviour before any skill is learned.

  python tools/router_code_probe.py --base-url http://127.0.0.1:18090/v1 --model qwen3.5-9b \
      --harness tools/code_probe_harness/plain.md --runtime strict --split dev --out runs/code_probe/plain
"""
import argparse
import ast
import base64
import builtins
import collections
import json
import math
from pathlib import Path
import re
import time
import traceback
import urllib.request

TABLE_Z = 0.765
SKILLS = """- perception.locate_object(name): Find a named object. measured: {"x": float, "y": float}
- grasp.pick_up(x, y, arm="right", height_adjust_m=0.0): Grasp and lift at (x, y). measured: {"opening": float}
- motion.move_arm_to(arm, x, y, z): Move one gripper to a world point (metres). Carrying height is z=0.95.
- motion.move_arm_by(arm, dx=0.0, dy=0.0, dz=0.0): Shift one gripper by an offset, at most 0.15 m per call.
- motion.open_gripper(arm): Open one gripper; a held object drops straight down.
- motion.where_are_arms(): measured: {"left": [x, y, z], "right": [x, y, z]}"""
RULES = """Every skill returns a dict {"ok": bool, "measured": dict, "why": str}.
World frame: x to the right, y forward, z up, metres. The table surface is z=0.765.
Write Python that calls the skills above with named arguments. Do not import anything."""
FORMATS = {
    "json": 'Reply with exactly one JSON object: {"tool": "run_cell", "args": {"code": "<python>"}}',
    "fenced": "Reply with exactly one ```python code block and nothing else.",
}
GROUPS = ("perception", "grasp", "motion")


class Result(dict):
    """A skill result that also answers result["x"] from its measured values."""

    def __missing__(self, key):
        measured = dict.get(self, "measured") or {}
        if key in measured:
            return measured[key]
        raise KeyError(key)


class World:
    """Objects on a table and two grippers. Positions are (x, y); held objects follow the gripper."""

    def __init__(self, objects, fail_first_pick=0, max_calls=60, result_type=dict):
        self.objects = {name: list(xy) for name, xy in objects.items()}
        self.arms = {"left": [-0.25, 0.0, 0.95], "right": [0.25, 0.0, 0.95]}
        self.held = {"left": None, "right": None}
        self.fail_first_pick, self.max_calls, self.result_type = fail_first_pick, max_calls, result_type
        self.calls = []

    def _log(self, skill, **args):
        self.calls.append({"skill": skill, "args": args})
        if len(self.calls) > self.max_calls:
            raise RuntimeError("call budget exhausted")

    def _result(self, ok, why="", **measured):
        result = self.result_type(ok=ok, measured=measured, why=why)
        self.calls[-1]["result"] = result
        return result

    def locate_object(self, name):
        self._log("perception.locate_object", name=name)
        if name not in self.objects:
            return self._result(False, f"no object named {name!r} is visible")
        x, y = self.objects[name]
        return self._result(True, x=x, y=y)

    def pick_up(self, x, y, arm="right", height_adjust_m=0.0):
        self._log("grasp.pick_up", x=x, y=y, arm=arm, height_adjust_m=height_adjust_m)
        if self.held[arm]:
            return self._result(False, f"the {arm} gripper already holds {self.held[arm]}")
        self.arms[arm] = [x, y, 0.95]
        if self.fail_first_pick > 0 and height_adjust_m > -0.005:
            self.fail_first_pick -= 1
            return self._result(False, "closed on nothing; retry with height_adjust_m=-0.01", opening=0.0)
        free = [n for n in self.objects if n not in self.held.values()]
        near = [n for n in free if math.dist(self.objects[n], (x, y)) < 0.02]
        if not near:
            return self._result(False, "closed on nothing; no object at this point", opening=0.0)
        self.held[arm] = near[0]
        return self._result(True, opening=0.3)

    def _carry(self, arm):
        if self.held[arm]:
            self.objects[self.held[arm]] = self.arms[arm][:2]

    def move_arm_to(self, arm, x, y, z):
        self._log("motion.move_arm_to", arm=arm, x=x, y=y, z=z)
        if not (-0.6 <= x <= 0.6 and -0.5 <= y <= 0.5 and TABLE_Z <= z <= 1.3):
            return self._result(False, "target is outside the workspace; nothing moved")
        self.arms[arm] = [float(x), float(y), float(z)]
        self._carry(arm)
        return self._result(True)

    def move_arm_by(self, arm, dx=0.0, dy=0.0, dz=0.0):
        self._log("motion.move_arm_by", arm=arm, dx=dx, dy=dy, dz=dz)
        if max(abs(dx), abs(dy), abs(dz)) > 0.15 + 1e-9:
            return self._result(False, "offsets are limited to 0.15 m per call; nothing moved")
        x, y, z = self.arms[arm]
        self.arms[arm] = [x + dx, y + dy, max(TABLE_Z, z + dz)]
        self._carry(arm)
        return self._result(True)

    def open_gripper(self, arm):
        self._log("motion.open_gripper", arm=arm)
        self.held[arm] = None
        return self._result(True)

    def where_are_arms(self):
        self._log("motion.where_are_arms")
        return self._result(True, left=list(self.arms["left"]), right=list(self.arms["right"]))


class Group:
    def __init__(self, **functions):
        self.__dict__.update(functions)


class Stop(Exception):
    """The program called exit(); treated as a normal end."""


SAFE_BUILTINS = {name: getattr(builtins, name) for name in (
    "abs", "min", "max", "range", "len", "round", "float", "int", "str", "bool", "list", "dict", "tuple",
    "enumerate", "zip", "sum", "sorted", "isinstance", "any", "all", "Exception", "ValueError",
    "KeyError", "TypeError")}


def run_code(code, world, tolerant=False):
    """Run model-written code against the fake world. Returns (error or None, printed lines)."""
    printed = []
    try:
        tree = ast.parse(code)
    except SyntaxError as error:
        return f"syntax error on line {error.lineno}: {error.msg}", printed
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = {alias.name for alias in node.names} if isinstance(node, ast.Import) else {node.module}
            if not names <= {"math"}:
                return f"forbidden: import of {sorted(names)}; no imports are available", printed
        if isinstance(node, ast.While):
            return "forbidden: while loop; use for ... in range(...)", printed
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and node.id in GROUPS:
            return (f"forbidden: line {node.lineno} assigns to {node.id}, which hides the skills; "
                    f"use another variable name"), printed

    def stop(*reason):
        if reason:
            printed.append("stopped: " + " ".join(map(str, reason)))
        raise Stop

    namespace = {"__builtins__": {**SAFE_BUILTINS, "__import__": lambda name, *a, **k: math,
                                  "print": lambda *values, **_: printed.append(" ".join(map(str, values)))},
                 "math": math,
                 "perception": Group(locate_object=world.locate_object),
                 "grasp": Group(pick_up=world.pick_up),
                 "motion": Group(move_arm_to=world.move_arm_to, move_arm_by=world.move_arm_by,
                                 open_gripper=world.open_gripper, where_are_arms=world.where_are_arms)}
    if tolerant:
        namespace["__name__"] = "__main__"
        namespace["__builtins__"].update(exit=stop, quit=stop, stop=stop)
    try:
        exec(compile(tree, "<program>", "exec"), namespace)
    except Stop:
        pass
    except Exception as error:  # the model's code is the thing under test
        frames = [f for f in traceback.extract_tb(error.__traceback__) if f.filename == "<program>"]
        return f"{type(error).__name__} on line {frames[-1].lineno if frames else '?'}: {error}", printed
    return None, printed


def at(world, name, x, y, tolerance=0.015):
    return math.dist(world.objects[name], (x, y)) <= tolerance and name not in world.held.values()


DATA = {
    "dev": {
        "tables": [{"red cube": (0.20, -0.10), "blue plate": (0.05, 0.20), "green bowl": (-0.20, 0.10)},
                   {"yellow block": (0.12, 0.05), "white tray": (-0.10, 0.25), "black cup": (0.30, 0.15)},
                   {"orange ball": (-0.15, -0.12), "pink dish": (0.22, 0.22), "grey box": (0.00, 0.00)},
                   {"purple cube": (0.24, -0.23), "brown mat": (-0.05, 0.18), "silver can": (0.10, -0.05)},
                   {"teal brick": (0.18, 0.12), "red basket": (-0.22, -0.08), "blue mug": (0.02, 0.28)}],
        "lifts": [(0.10, "right"), (0.05, "left"), (0.12, "right"), (0.08, "left"), (0.15, "right")],
        "offsets": [0.10, -0.08, 0.06, -0.12, 0.09],
        "piles": [(["red cube", "green cube", "blue cube"], "white tray"),
                  (["small bolt", "large bolt", "nut", "washer"], "metal bin"),
                  (["apple", "pear"], "wicker basket"),
                  (["yellow block", "orange block", "purple block"], "grey box"),
                  (["spoon", "fork", "knife", "ladle"], "drawer tray")],
        "spots": [(0.20, -0.10), (0.05, -0.20), (-0.15, -0.05), (0.28, 0.05)], "pile_target": (-0.10, 0.25),
        "pairs": [(("red cube", "blue plate"), ("green cube", "white tray")),
                  (("apple", "wicker basket"), ("pear", "glass bowl")),
                  (("spoon", "left drawer"), ("fork", "right drawer")),
                  (("bolt", "metal bin"), ("nut", "plastic cup")),
                  (("yellow block", "grey box"), ("orange block", "brown mat"))],
        "pair_spots": [(0.20, -0.10), (0.10, 0.22), (-0.05, -0.15), (-0.22, 0.20)],
        "failing": [0, 1, 0, 1, 0], "midpoints": 3,
        "text": {
            "sequence": "Open the {other} gripper, then raise the {arm} gripper by {dz:.2f} m.",
            "chain": "Find the {item} and pick it up with the right gripper.",
            "branch": "Pick up the {item} with the right gripper. If the pickup reports failure, try once more "
                      "with height_adjust_m=-0.01. Do not retry when the first pickup succeeds.",
            "offset": "Pick up the {item} with the right gripper and release it {distance:.2f} m to the {side} "
                      "of the {target} (same y as the {target}).",
            "loop": "Move every one of these objects onto the {target}, one at a time with the right gripper: "
                    "{items}.",
            "retry": "Pick up the {item} with the right gripper. Start with height_adjust_m=0.0 and, while the "
                     "pickup fails, lower height_adjust_m by 0.01 each try, for at most 4 tries. Stop as soon as "
                     "it succeeds.",
            "helper": "Define a function place_on(item, target) that picks up `item` with the right gripper and "
                      "releases it on `target`. It must return True only when every skill call it made reported "
                      "ok. Then use it to put the {a} on the {b} and the {c} on the {d}.",
            "midpoint": "Pick up the {item} with the right gripper and release it exactly halfway between the "
                        "{first} and the {second}.",
            "mirror": "Pick up the {item} with the right gripper and release it at the mirror image of the "
                      "{second} through the {first}: the point on the opposite side of the {first}, at the same "
                      "distance.",
        },
    },
    "heldout": {
        "tables": [{"wooden spoon": (0.15, 0.08), "steel pot": (-0.12, 0.22), "glass jar": (0.28, -0.14)},
                   {"lime wedge": (-0.08, -0.16), "cutting board": (0.18, 0.24), "salt shaker": (0.26, 0.02)},
                   {"toy car": (0.22, 0.16), "shoe box": (-0.18, 0.12), "tennis ball": (0.04, -0.20)},
                   {"marker pen": (0.10, -0.18), "paper tray": (0.24, 0.20), "stapler": (0.14, 0.12)},
                   {"rubber duck": (-0.04, 0.10), "soap dish": (0.20, -0.06), "sponge": (0.30, 0.24)}],
        "lifts": [(0.07, "left"), (0.13, "right"), (0.04, "left"), (0.11, "right"), (0.09, "left")],
        "offsets": [-0.07, 0.11, -0.05, 0.08, -0.10],
        "piles": [(["coin", "key", "button"], "leather pouch"),
                  (["lemon", "lime"], "fruit crate"),
                  (["red pen", "blue pen", "black pen", "pencil"], "pen holder"),
                  (["screw", "nail", "rivet"], "parts tray"),
                  (["sock", "glove"], "laundry bin")],
        "spots": [(0.24, -0.16), (0.10, -0.08), (-0.12, -0.18), (0.30, 0.10)], "pile_target": (-0.16, 0.22),
        "pairs": [(("coin", "leather pouch"), ("key", "hook plate")),
                  (("lemon", "fruit crate"), ("onion", "steel pot")),
                  (("red pen", "pen holder"), ("eraser", "paper tray")),
                  (("screw", "parts tray"), ("gasket", "tin cup")),
                  (("sock", "laundry bin"), ("towel", "shelf mat"))],
        "pair_spots": [(0.26, 0.04), (0.12, 0.26), (-0.10, -0.12), (-0.24, 0.16)],
        "failing": [1, 0, 1, 0, 1], "midpoints": 2,
        "text": {
            "sequence": "First let go with the {other} gripper. After that lift the {arm} gripper {dz:.2f} m "
                        "straight up.",
            "chain": "Grab the {item} using the right gripper.",
            "branch": "Use the right gripper to grasp the {item}. Should that grasp fail, repeat it one time "
                      "with height_adjust_m=-0.01; if it worked the first time, leave it at that.",
            "offset": "Take the {item} with the right gripper and set it down at the point that has the same y "
                      "as the {target} and lies {distance:.2f} m to its {side}.",
            "loop": "Clear the table: {items} all belong on the {target}. Carry them there one by one with the "
                    "right gripper.",
            "retry": "Grasp the {item} with the right gripper, beginning at height_adjust_m=0.0. Each time the "
                     "grasp fails, subtract 0.01 from height_adjust_m and try again. Give up after 4 attempts "
                     "and stop at the first success.",
            "helper": "Write a function move_onto(thing, place) that grasps `thing` with the right gripper and "
                      "lets go of it over `place`, returning True only if all of its skill calls reported ok. "
                      "Call it to move the {a} onto the {b}, then the {c} onto the {d}.",
            "midpoint": "Take the {item} with the right gripper and set it down at the centre of the straight "
                        "line that joins the {first} and the {second}.",
            "mirror": "Take the {item} with the right gripper and set it down at the reflection of the "
                      "{second} about the {first} (as far from the {first} as the {second} is, on the other "
                      "side).",
        },
    },
}


def cases(split="dev"):
    """Each case: level, id, objects, request, check(world) -> bool, world options."""
    data, text, out = DATA[split], DATA[split]["text"], []

    def add(level, ident, objects, request, check, reference, **options):
        out.append({"level": level, "id": ident, "objects": objects, "request": request, "check": check,
                    "reference": reference, "options": options})

    def grab(item):  # reference programs are used only to test the checks
        return (f'p = perception.locate_object(name={item!r})["measured"]\n'
                f'g = grasp.pick_up(x=p["x"], y=p["y"])\n')

    def drop(x, y):
        return f'motion.move_arm_to(arm="right", x={x}, y={y}, z=0.95)\nmotion.open_gripper(arm="right")\n'

    def onto(target, dx=0.0):
        return f't = perception.locate_object(name={target!r})["measured"]\n' + drop(f't["x"] + {dx}', 't["y"]')

    again = 'if not g["ok"]:\n    grasp.pick_up(x=p["x"], y=p["y"], height_adjust_m=-0.01)\n'

    for i, (dz, arm) in enumerate(data["lifts"]):
        other = "left" if arm == "right" else "right"
        add("1 fixed sequence", f"seq{i}", data["tables"][i], text["sequence"].format(other=other, arm=arm, dz=dz),
            lambda w, arm=arm, dz=dz, other=other: abs(w.arms[arm][2] - (0.95 + dz)) < 1e-6
            and any(c["skill"] == "motion.open_gripper" and c["args"]["arm"] == other for c in w.calls),
            f'motion.open_gripper(arm={other!r})\nmotion.move_arm_by(arm={arm!r}, dz={dz})\n')
    for i, objects in enumerate(data["tables"]):
        item, first, second = list(objects)
        fails = data["failing"][i]
        add("2 use a measured value", f"chain{i}", objects, text["chain"].format(item=item),
            lambda w, item=item: w.held["right"] == item, grab(item))
        add("3 branch on a result", f"branch{i}", objects, text["branch"].format(item=item),
            lambda w, item=item, fails=fails: w.held["right"] == item
            and sum(c["skill"] == "grasp.pick_up" for c in w.calls) == 1 + fails, grab(item) + again,
            fail_first_pick=fails)
        offset = data["offsets"][i]
        add("4 arithmetic on values", f"offset{i}", objects,
            text["offset"].format(item=item, target=first, distance=abs(offset),
                                  side="right" if offset > 0 else "left"),
            lambda w, item=item, x=objects[first][0] + offset, y=objects[first][1]: at(w, item, x, y),
            grab(item) + onto(first, offset))
        add("6 retry loop with a changing value", f"retry{i}", objects, text["retry"].format(item=item),
            lambda w, item=item, fails=fails: w.held["right"] == item
            and sum(c["skill"] == "grasp.pick_up" for c in w.calls) == 1 + fails, grab(item) + again,
            fail_first_pick=fails)
        (ax, ay), (bx, by) = objects[first], objects[second]
        if i < data["midpoints"]:
            add("8 geometry from measurements", f"midpoint{i}", objects,
                text["midpoint"].format(item=item, first=first, second=second),
                lambda w, item=item, x=(ax + bx) / 2, y=(ay + by) / 2: at(w, item, x, y),
                grab(item) + drop((ax + bx) / 2, (ay + by) / 2))
        else:
            add("8 geometry from measurements", f"mirror{i}", objects,
                text["mirror"].format(item=item, first=first, second=second),
                lambda w, item=item, x=2 * ax - bx, y=2 * ay - by: at(w, item, x, y),
                grab(item) + drop(2 * ax - bx, 2 * ay - by))
    for i, (items, target) in enumerate(data["piles"]):
        objects = {name: data["spots"][k] for k, name in enumerate(items)}
        objects[target] = data["pile_target"]
        add("5 loop over objects", f"loop{i}", objects, text["loop"].format(target=target, items=", ".join(items)),
            lambda w, items=items, spot=data["pile_target"]: all(at(w, name, *spot) for name in items),
            "".join(grab(name) + onto(target) for name in items))
    for i, ((a, b), (c, d)) in enumerate(data["pairs"]):
        objects = dict(zip((a, b, c, d), data["pair_spots"]))
        add("7 define a helper function", f"helper{i}", objects, text["helper"].format(a=a, b=b, c=c, d=d),
            lambda w, pairs=((a, b), (c, d)), objects=dict(objects): all(at(w, x, *objects[y]) for x, y in pairs),
            grab(a) + onto(b) + grab(c) + onto(d))
    return sorted(out, key=lambda case: case["level"])


def extract(reply, fmt):
    reply = re.sub(r"<think>.*?</think>", "", reply, flags=re.S)
    if fmt == "fenced":
        blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", reply, flags=re.S)
        return blocks[0] if len(blocks) == 1 else None
    for match in re.finditer(r"\{", reply):
        try:
            call, _ = json.JSONDecoder().raw_decode(reply[match.start():])
        except ValueError:
            continue
        code = call.get("args", {}).get("code") if isinstance(call, dict) and isinstance(call.get("args"), dict) else None
        if isinstance(code, str):
            return code
    return None


def ask(base_url, model, messages, max_tokens, thinking=False):
    body = json.dumps({"model": model, "temperature": 0.0, "max_tokens": max_tokens, "messages": messages,
                       "chat_template_kwargs": {"enable_thinking": thinking}}).encode()
    request = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", body,
                                     {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=300) as response:
        answer = json.loads(response.read())
    choice = answer["choices"][0]
    return choice["message"]["content"] or "", choice.get("finish_reason"), answer.get("usage", {})


def trace(calls):
    lines = []
    for call in calls:
        args = ", ".join(f"{key}={value!r}" for key, value in call["args"].items())
        result = call.get("result") or {}
        lines.append(f"- {call['skill']}({args}) -> ok={result.get('ok')} measured={result.get('measured')} "
                     f"why={result.get('why')!r}")
    return "\n".join(lines) or "- (none)"


def category(outcome):
    """Group an outcome for the summary: keep the error type, drop line numbers and values."""
    return re.sub(r" on line \d+.*| of \[.*|; .*|: line .*", "", outcome)


def run_case(case, options, system, image):
    """Up to `turns` programs for one case, with the outcome fed back in between."""
    world = World(case["objects"], result_type=Result if options.runtime == "tolerant" else dict, **case["options"])
    content = [{"type": "text", "text": f"Task: {case['request']}\nLast result: Start of the episode."}]
    if image:
        content.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + image}})
    messages = [{"role": "system", "content": system}, {"role": "user", "content": content}]
    turns, first, seconds, tokens = [], None, 0.0, 0
    for _ in range(options.turns):
        started = time.perf_counter()
        reply, finish, usage = ask(options.base_url, options.model, messages, options.max_tokens, options.thinking)
        seconds += time.perf_counter() - started
        tokens += usage.get("completion_tokens") or 0
        code = extract(reply, options.format)
        before, printed = len(world.calls), []
        if finish == "length":
            outcome = "cut off at the token limit"
        elif code is None and turns and "DONE" in reply:
            turns.append({"reply": reply, "outcome": "said DONE"})
            break
        elif code is None:
            outcome = "reply not in the requested format"
        else:
            error, printed = run_code(code, world, tolerant=options.runtime == "tolerant")
            outcome = error or "ran to the end"
        turns.append({"reply": reply, "outcome": outcome})
        if first is None:
            first = outcome if outcome != "ran to the end" else ("pass" if case["check"](world) else "wrong result")
        made = trace(world.calls[before:])
        if outcome == "ran to the end":
            feedback = (f"Program finished.\nPrinted: {printed[-6:]}\nSkill calls it made:\n{made}\n"
                        f"Reply DONE if the whole task is complete. Otherwise write the next program.")
        else:
            feedback = (f"Your program stopped: {outcome}\nSkill calls it made before stopping:\n{made}\n"
                        f"The robot keeps its current state. Write a corrected program for what is still left, "
                        f"or reply DONE if the whole task is already complete.")
        messages += [{"role": "assistant", "content": reply}, {"role": "user", "content": feedback}]
    return {"level": case["level"], "id": case["id"], "request": case["request"],
            "passed": bool(case["check"](world)), "first": first, "turns": turns, "seconds": round(seconds, 2),
            "output_tokens": tokens, "skill_calls": len(world.calls)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--harness", required=True, help="text file placed at the top of the system prompt")
    parser.add_argument("--format", choices=list(FORMATS), default="fenced")
    parser.add_argument("--runtime", choices=["strict", "tolerant"], default="strict",
                        help="tolerant: result['x'] reads measured['x'], __name__ is defined, stop(why)/exit() end quietly")
    parser.add_argument("--split", choices=list(DATA), default="dev")
    parser.add_argument("--turns", type=int, default=1, help="programs allowed per case, with feedback in between")
    parser.add_argument("--image", default=None, help="a head-camera PNG to attach, as in a real router turn")
    parser.add_argument("--max-tokens", type=int, default=1500)
    parser.add_argument("--thinking", action="store_true", help="let the model reason before it answers")
    options = parser.parse_args()
    out = Path(options.out)
    out.mkdir(parents=True, exist_ok=True)
    harness = Path(options.harness).read_text(encoding="utf-8").strip()
    system = f"{harness}\n\n# Tools\n{SKILLS}\n\n{RULES}\n\n{FORMATS[options.format]}"
    image = base64.b64encode(Path(options.image).read_bytes()).decode() if options.image else None
    rows = []
    with (out / "replies.jsonl").open("w", encoding="utf-8", buffering=1) as log:
        for case in cases(options.split):
            row = run_case(case, options, system, image)
            rows.append(row)
            log.write(json.dumps(row) + "\n")
            print(f"{case['id']:10} {'PASS' if row['passed'] else 'fail'}  first: {row['first']}", flush=True)
    levels, first_failures = {}, collections.Counter()
    for row in rows:
        cell = levels.setdefault(row["level"], {"pass": 0, "first_try_pass": 0, "total": 0})
        cell["total"] += 1
        cell["pass"] += row["passed"]
        cell["first_try_pass"] += row["first"] == "pass"
        if row["first"] != "pass":
            first_failures[category(row["first"])] += 1
    summary = {"config": {key: getattr(options, key) for key in
                          ("model", "harness", "format", "runtime", "split", "turns", "max_tokens", "thinking", "image")},
               "pass": sum(row["passed"] for row in rows), "first_try_pass": sum(r["first"] == "pass" for r in rows),
               "total": len(rows), "levels": levels, "first_try_failures": dict(first_failures.most_common()),
               "mean_seconds": round(sum(r["seconds"] for r in rows) / len(rows), 2),
               "mean_output_tokens": round(sum(r["output_tokens"] for r in rows) / len(rows))}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nPASS {summary['pass']}/{summary['total']}  (first try {summary['first_try_pass']}/{summary['total']})")
    for level, cell in sorted(levels.items()):
        print(f"  {level}: {cell['pass']}/{cell['total']}  first try {cell['first_try_pass']}/{cell['total']}")
    print("first-try failures:", dict(first_failures.most_common()))


if __name__ == "__main__":
    main()
