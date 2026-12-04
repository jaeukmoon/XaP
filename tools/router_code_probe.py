"""Base evaluation of the router model's own coding ability, on a fake table with fake skills.

Each case is one episode of the real router loop (rsl.native.program.run_episode) on a fake robot: the
same prompt assembly, reply parsing and program executor as a simulator episode. Only the robot, the
skills and the router text under test differ. An episode is scored by the final world state, so the probe
measures behaviour, not wording. Cases are grouped by the language feature they need. Nothing here is
task-specific: the probe compares router texts and runtime settings before any skill is learned.

  python tools/router_code_probe.py --base-url http://127.0.0.1:18090/v1 --model qwen3.5-9b \
      --router-text tools/code_probe_world/router_texts/plain.md --split practice --out runs/code_probe/plain

Splits: tune router texts on `practice` and `second`; run `untouched` only to confirm a final choice.
"""
import argparse
import collections
import json
import math
from pathlib import Path
import re
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rsl.native.cell import run_program  # noqa: E402
from rsl.native.program import ChatRouter, load_skills, run_episode  # noqa: E402

WORLD = ROOT / "tools" / "code_probe_world"
OBSERVATIONS = ROOT / "seeds" / "task-naive" / "harness" / "OBSERVATIONS.md"
TABLE_Z = 0.765
FRAME = np.full((480, 640, 3), 128, np.uint8)  # the head camera's size; the fake objects are not drawn


class World:
    """A fake robot: objects on a table and two grippers. Positions are (x, y); held objects follow the gripper."""

    def __init__(self, objects, instruction="", check=None, fail_first_pick=0):
        self.objects = {name: list(xy) for name, xy in objects.items()}
        self.arms = {"left": [-0.25, 0.0, 0.95], "right": [0.25, 0.0, 0.95]}
        self.held = {"left": None, "right": None}
        self.fail_first_pick, self.calls = fail_first_pick, []
        self.instruction, self.check, self.remaining_steps = instruction, check, 600

    # ---- what the episode loop reads -----------------------------------------------------------
    @property
    def success(self):
        return bool(self.check and self.check(self))

    ended = success  # the loop looks between router turns, like a simulator that reports success

    @property
    def step_id(self):
        return len(self.calls)

    def images(self):
        return {"cam_high": FRAME}

    # ---- what the fake skills call -------------------------------------------------------------
    def _result(self, ok, why="", **measured):
        return {"ok": ok, "measured": measured, "why": why}

    def locate_object(self, name):
        self.calls.append({"skill": "perception.locate_object", "args": {"name": name}})
        name = str(name).replace("_", " ").strip().lower()  # a camera-based locator would not care either
        if name not in self.objects:
            return self._result(False, f"no object named {name!r} is visible")
        x, y = self.objects[name]
        return self._result(True, x=x, y=y)

    def pick_up(self, x, y, arm="right", height_adjust_m=0.0):
        self.calls.append({"skill": "grasp.pick_up", "args": {"x": x, "y": y, "arm": arm,
                                                             "height_adjust_m": height_adjust_m}})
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
        self.calls.append({"skill": "motion.move_arm_to", "args": {"arm": arm, "x": x, "y": y, "z": z}})
        if not (-0.6 <= x <= 0.6 and -0.5 <= y <= 0.5 and TABLE_Z <= z <= 1.3):
            return self._result(False, "target is outside the workspace; nothing moved")
        self.arms[arm] = [float(x), float(y), float(z)]
        self._carry(arm)
        return self._result(True)

    def move_arm_by(self, arm, dx=0.0, dy=0.0, dz=0.0):
        self.calls.append({"skill": "motion.move_arm_by", "args": {"arm": arm, "dx": dx, "dy": dy, "dz": dz}})
        if max(abs(dx), abs(dy), abs(dz)) > 0.15 + 1e-9:
            return self._result(False, "offsets are limited to 0.15 m per call; nothing moved")
        x, y, z = self.arms[arm]
        self.arms[arm] = [x + dx, y + dy, max(TABLE_Z, z + dz)]
        self._carry(arm)
        return self._result(True)

    def open_gripper(self, arm):
        self.calls.append({"skill": "motion.open_gripper", "args": {"arm": arm}})
        self.held[arm] = None
        return self._result(True)

    def where_are_arms(self):
        self.calls.append({"skill": "motion.where_are_arms", "args": {}})
        return self._result(True, left=list(self.arms["left"]), right=list(self.arms["right"]))


def at(world, name, x, y, tolerance=0.015):
    return math.dist(world.objects[name], (x, y)) <= tolerance and name not in world.held.values()


DATA = {
    "practice": {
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
    "second": {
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
    "untouched": {
        "tables": [{"bread roll": (0.16, -0.12), "wire rack": (-0.14, 0.18), "butter dish": (0.06, 0.26)},
                   {"chess pawn": (-0.10, -0.08), "game board": (0.22, 0.14), "dice cup": (0.08, -0.18)},
                   {"usb stick": (0.26, 0.06), "laptop sleeve": (-0.06, 0.24), "desk lamp": (-0.20, 0.04)},
                   {"paint tube": (0.04, -0.20), "easel tray": (0.20, 0.20), "brush jar": (0.30, 0.08)},
                   {"bottle cap": (-0.16, 0.14), "recycling tub": (0.12, -0.10), "milk carton": (0.24, 0.22)}],
        "lifts": [(0.06, "right"), (0.14, "left"), (0.09, "right"), (0.03, "left"), (0.12, "right")],
        "offsets": [0.09, -0.06, 0.12, -0.09, 0.07],
        "piles": [(["thimble", "bobbin", "needle case"], "sewing box"),
                  (["plum", "fig"], "paper bag"),
                  (["chalk", "crayon", "highlighter", "glue stick"], "art caddy"),
                  (["hex nut", "cotter pin", "spring"], "magnet dish"),
                  (["teaspoon", "whisk"], "dish rack")],
        "spots": [(0.22, -0.14), (0.08, -0.20), (-0.14, -0.10), (0.28, 0.12)], "pile_target": (-0.12, 0.24),
        "pairs": [(("stamp", "envelope"), ("paper clip", "index card")),
                  (("grape", "fruit bowl"), ("walnut", "nut tray")),
                  (("battery", "charger dock"), ("fuse", "fuse box")),
                  (("bead", "string spool"), ("ribbon", "gift box")),
                  (("tea bag", "mug coaster"), ("sugar cube", "saucer"))],
        "pair_spots": [(0.24, 0.08), (0.14, 0.24), (-0.08, -0.14), (-0.22, 0.12)],
        "failing": [1, 1, 0, 1, 0], "midpoints": 2,
        "text": {
            "sequence": "Release whatever the {other} gripper holds by opening it, and then move the {arm} "
                        "gripper upward by {dz:.2f} m.",
            "chain": "Get hold of the {item} with the right gripper.",
            "branch": "Grasp the {item} with the right gripper. Only when that grasp reports failure, make one "
                      "second attempt using height_adjust_m=-0.01.",
            "offset": "Carry the {item} with the right gripper to a spot {distance:.2f} m to the {side} of the "
                      "{target}, keeping the {target}'s y, and let it go there.",
            "loop": "These things go on the {target}: {items}. Use the right gripper and deliver them one "
                    "after another.",
            "retry": "Use the right gripper to grasp the {item}. The first attempt uses height_adjust_m=0.0; "
                     "after every failed attempt reduce height_adjust_m by 0.01. Make no more than 4 attempts "
                     "and make no further attempt once one succeeds.",
            "helper": "Create a function transfer(obj, dest) that grasps `obj` with the right gripper and drops "
                      "it at the location of `dest`; it returns True only when each skill call inside it "
                      "reported ok. Use it twice: {a} to the {b}, and {c} to the {d}.",
            "midpoint": "Carry the {item} with the right gripper to the point midway between the {first} and "
                        "the {second} and let it go there.",
            "mirror": "Carry the {item} with the right gripper to the point you get by going from the {second} "
                      "to the {first} and continuing the same distance beyond the {first}, and let it go there.",
        },
    },
}


def cases(split="practice"):
    """Each case: level, id, objects, request, check(world) -> bool, a reference program, world options."""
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


def build_workspace(router_text, folder, example=None):
    """A library snapshot for the real loader: the fake skills, the shared notes and the router text under test.

    `example` is an optional style example written with this world's tool names; it is read after the rules.
    """
    folder = Path(folder)
    if folder.exists():
        shutil.rmtree(folder)
    shutil.copytree(WORLD / "skills", folder / "skills")
    shutil.copytree(WORLD / "harness", folder / "harness")
    shutil.copy(OBSERVATIONS, folder / "harness" / "OBSERVATIONS.md")
    shutil.copy(router_text, folder / "harness" / "ROUTER.md")
    if example:
        shutil.copy(example, folder / "harness" / "ROUTER_EXAMPLE.md")
    return folder


def run_reference(case, workspace):
    """Run a case's reference program through the real executor; returns (result, world)."""
    world = World(case["objects"], check=case["check"], **case["options"])
    return run_program(world, case["reference"], load_skills(workspace), max_skill_calls=60), world


class Watched:
    """Keeps the model's raw replies next to the calls parsed from them."""

    def __init__(self, router):
        self.router, self.replies = router, []

    def decide(self, system, turn, image_png):
        call = self.router.decide(system, turn, image_png)
        self.replies.append(self.router.last_reply)
        return call


def first_outcome(turn, passed_first):
    """Group the first turn for the summary: keep the error type, drop line numbers and values."""
    if passed_first:
        return "pass"
    if turn["call"]["tool"] != "run_program":
        return turn["call"]["tool"]
    why = turn.get("result", {}).get("why", "")
    if why.startswith("nothing ran"):
        return "rejected before running"
    match = re.match(r"your program stopped: (\w+)", why)
    return match.group(1) if match else "wrong result"


def run_case(case, options, workspace, folder):
    world = World(case["objects"], instruction=case["request"], check=case["check"], **case["options"])
    router = Watched(ChatRouter(options.base_url, options.model, max_tokens=options.max_tokens,
                                memory_turns=options.memory_turns,
                                extra_body={"chat_template_kwargs": {"enable_thinking": options.thinking}}))
    log = Path(folder) / f"{case['id']}.jsonl"
    episode = run_episode(world, workspace, "probe", router, log, max_calls=options.turns,
                          calls_per_turn=options.calls_per_turn)
    turns = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    stats = router.router.request_stats()
    passed = world.success
    acted = [turn for turn in turns if turn["call"]["tool"] != "plan"] or turns
    return {"level": case["level"], "id": case["id"], "request": case["request"], "passed": passed,
            "first": first_outcome(acted[0], passed and len(acted) == 1), "outcome": episode["outcome"],
            "plan": episode["plan"], "replies_cut_off": stats["replies_cut_off"],
            "turns": [{"reply": reply, "result": turn.get("result")} for reply, turn in zip(router.replies, turns)],
            "seconds": round(stats["http_s"], 2), "output_tokens": stats["output_tokens_reported"] or 0,
            "skill_calls": len(world.calls)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--router-text", required=True, help="the ROUTER.md under test")
    parser.add_argument("--example", help="a style example in this world's tool names, shown after the rules")
    parser.add_argument("--split", choices=list(DATA), default="practice")
    parser.add_argument("--turns", type=int, default=12, help="router turns allowed per case")
    parser.add_argument("--calls-per-turn", type=int, default=4, help="tool calls one program may make")
    parser.add_argument("--memory-turns", type=int, default=8, help="earlier turns of the case shown to the model")
    parser.add_argument("--max-tokens", type=int, default=600)
    parser.add_argument("--thinking", action="store_true", help="let the model reason before it answers")
    options = parser.parse_args()
    out = Path(options.out)
    out.mkdir(parents=True, exist_ok=True)
    workspace = build_workspace(options.router_text, out / "workspace", options.example)
    (out / "episodes").mkdir(exist_ok=True)
    rows = []
    with (out / "replies.jsonl").open("w", encoding="utf-8", buffering=1) as log:
        for case in cases(options.split):
            row = run_case(case, options, workspace, out / "episodes")
            rows.append(row)
            log.write(json.dumps(row, default=str) + "\n")
            print(f"{case['id']:10} {'PASS' if row['passed'] else 'fail'}  first: {row['first']}", flush=True)
    levels, first_failures = {}, collections.Counter()
    for row in rows:
        cell = levels.setdefault(row["level"], {"pass": 0, "first_try_pass": 0, "total": 0})
        cell["total"] += 1
        cell["pass"] += row["passed"]
        cell["first_try_pass"] += row["first"] == "pass"
        if row["first"] != "pass":
            first_failures[row["first"]] += 1
    summary = {"config": {key: getattr(options, key) for key in
                          ("model", "router_text", "example", "split", "turns", "calls_per_turn", "memory_turns",
                           "max_tokens", "thinking")},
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
