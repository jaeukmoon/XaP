"""Frontier reviewers (e.g. Opus through Claude Code, Sol through Codex) that edit a proposal copy.

A reviewer gets a copy of the current library and a review packet (train results and failed
trace locations only). It edits the copy in place. It never sees test tasks or test results.
"""
from pathlib import Path
import subprocess

from .library import MAX_HARNESS_CHARS

PROMPT = """You are improving a robot skill library that a SMALL router model uses on RoboDojo tasks.
The router first writes a numbered plan of sub-goals, without code. Then, for the one step the runtime
names, it writes a few lines of Python (at most four skill calls), sees the results and a new image, and
gets the next step when the skills of this one reported ok. The skills do the motion. A skill reaches the
robot through `robot.pose(arm)`, `robot.opening(arm)`, `robot.images()`, `robot.png(camera)`,
`robot.move_eef(arm, position, quaternion_wxyz=, gripper_closed=, tolerance_m=)`,
`robot.set_gripper(arm, closed)`, `robot.hold(steps)` and `robot.vlm(prompt, png)`.
Your working directory is a copy of the library:
  harness/*.md   shared instructions for every task (keep them short and general)
  skills/*.py    shared skills on the AMP robot API; every skill returns {{'ok': bool, 'measured': dict, 'why': str}}
                 and refuses BEFORE moving when a precondition fails, saying what to change next
  tasks/<task>/router.json   per-task tools and a short note, keys "note" and "tools"
Rules:
- Edit only files inside this directory. Do not create files outside harness/, skills/, tasks/.
- Use head and wrist RGB, measured robot state, and fixed camera intrinsics and mounting transforms. Camera calibration is an installation-time input shared across conditions. Use it to compute rays from pixels. A single RGB pixel requires an explicit plane or additional observation to infer distance. Exclude simulator depth, masks, object poses, per-scene geometry and privileged run-time camera state.
- Use only the current campaign library and practice packet. Never import earlier pilot code, logs, task recipes or cross-session memories.
- Skills touch the robot only through public `robot.*` methods: no private attributes (`robot._...`) and no socket, subprocess, msgpack, urllib or `rsl` imports. The static check rejects them.
- Only these train tasks may have a profile: {train}.
- Prefer moving reusable behaviour into shared skills and shared harness lessons over task-specific code.
- Keep the router's choices clear: a small model must use them reliably. The router sees every function
  in skills/*.py whose name has no leading underscore and whose first parameter is `robot`. The static
  check rejects more than {max_harness} characters in harness/*.md, because every turn reads all of it.
  Before adding a tool, extend or merge an existing one. Retire a tool that the traces show unused or
  confused with another: delete it, or give it a leading underscore so that only other skills can call it.
  Deleted code is not lost; every accepted library stays in the run directory.
- A skill is one sub-goal the router can name: an object and where it goes. Put wiring a small model gets
  wrong (which object's coordinates go where, heights, retries, checking the outcome) inside the skill.
- When you add or change a tool, update harness/ROUTER_EXAMPLE.md so that it uses only current tool names:
  the router copies names from that example.
- Do not write numbers you did not get from the results or traces below.
Write a short CHANGES section at the top of harness/LESSONS.md describing what you changed and why.

{packet}
"""


def write_packet(path, iteration, results_table, failures, *, practice_cases=None, replay_cases=()):
    lines = [f"# Review packet, iteration {iteration}", "", "## Train results (successes / episodes)", ""]
    lines += [f"- {task}: {wins}/{total}" for task, (wins, total) in sorted(results_table.items())]
    if practice_cases is None:
        lines += ["", "## Failed episodes (trace locations, read-only)", ""]
        lines += [f"- {r.task} layout {r.layout}: {r.trace or 'no trace recorded'}" for r in failures] or ["- none"]
    else:
        lines += ["", "Compare the cases before proposing a reusable change to the shared library.",
                  "Use the listed practice traces and allowed head/wrist RGB from those episodes only.",
                  "Replay outcomes belong to earlier library versions."]
        for heading, cases in (("Current practice", practice_cases), ("Earlier practice for replay", replay_cases)):
            if cases:
                lines += ["", f"## {heading}", ""]
            for result in cases:
                trace = Path(result.trace).resolve() if result.trace else None
                if trace and trace.is_dir():
                    trace = trace / "router.jsonl"
                outcome = "success" if result.success else "failure"
                lines.append(f"- {result.task} layout {result.layout} ({outcome}): {trace or 'no trace recorded'}")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return Path(path).read_text(encoding="utf-8")


class CommandReviewer:
    """Runs a headless coding-agent CLI in the proposal directory with the prompt on stdin."""

    def __init__(self, name, command, timeout_s=3600, instructions=""):
        self.name = name
        self.command = list(command)
        self.timeout_s = timeout_s
        self.instructions = instructions   # e.g. how this reviewer may try its skills in the simulator

    def propose(self, workdir, packet, train, **fill):
        """`fill` names this review (task, round_dir, first_layout, last_layout) for `{...}` fields in the
        instructions and the command, so one configured reviewer serves every task and round."""
        prompt = PROMPT.format(train=", ".join(train), packet=packet, max_harness=MAX_HARNESS_CHARS)
        instructions, command = self.instructions, self.command
        if fill:
            instructions, command = instructions.format(**fill), [part.format(**fill) for part in command]
        if instructions:
            prompt += "\n" + instructions.strip() + "\n"
        log = Path(workdir).parent / f"{self.name}.log"
        with log.open("w", encoding="utf-8") as stream:
            completed = subprocess.run(command, input=prompt, text=True, encoding="utf-8", cwd=workdir,
                                       stdout=stream, stderr=subprocess.STDOUT, timeout=self.timeout_s)
        return completed.returncode


class FunctionReviewer:
    """In-process reviewer for tests: `edit(workdir, packet, train)` changes files."""

    def __init__(self, name, edit):
        self.name = name
        self.edit = edit

    def propose(self, workdir, packet, train, **fill):
        self.edit(Path(workdir), packet, train)
        return 0
