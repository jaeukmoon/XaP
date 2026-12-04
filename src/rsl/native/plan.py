"""The router's plan: an ordered list of sub-goals that the runtime, not the model, keeps track of.

The model writes the list once, without code. Each later turn the runtime names the one step to do now;
the model writes the skill calls for it after seeing the last result. A step is ticked off by the result
of its own skills, never by the simulator's success check, and the model never declares the task done.
"""
import re

MAX_ITEMS = 12
TRIES = 3            # attempts at one step before the runtime moves on
REPEAT_MISSES = 2    # a REPEAT step ends after this many attempts in a row that did not succeed
HELP = """Your first reply is the PLAN and contains no code: a numbered list of steps in the order they must happen.
- One step is one sub-goal: one object and where it goes, or one thing to check. Write the names as the task does.
- Start a step with REPEAT: when it has to be done again for every remaining object of a kind; the robot
  repeats that step until it stops succeeding.
After the plan, every reply does ONLY the step the robot names, as one ```python code block.
- You may reply with a new numbered list instead of code to replace the steps that are left.
- The robot keeps the list and moves to the next step when the skills of a step report ok. You never say
  that the task is finished."""


def parse_plan(text):
    """Steps from a numbered list: [{'text', 'repeat'}], or None when the text has no numbered line."""
    items = []
    for line in text.splitlines():
        match = re.match(r"\s*\d+[.)]\s+(.+?)\s*$", line)
        if not match:
            continue
        step = match.group(1).strip("* ")
        repeat = re.match(r"(?i)repeat\b\s*[:\-]?\s*", step)
        step = step[repeat.end():] if repeat else step
        if step:
            items.append({"text": step[:160], "repeat": bool(repeat)})
    return items[:MAX_ITEMS] or None


class Checklist:
    """Which step is current, and what became of the earlier ones."""

    def __init__(self, items, open_ended=False):
        self.items = [dict(item, status="todo", rounds=0) for item in items]
        self.index, self.misses, self.open_ended = 0, 0, open_ended

    @classmethod
    def unplanned(cls, task):
        """For a router that acts without planning (fixed scripts): one step that lasts the whole episode."""
        return cls([{"text": task, "repeat": True}], open_ended=True)

    @property
    def finished(self):
        return self.index >= len(self.items)

    def replace_rest(self, items):
        """A new list from the model replaces the current step and everything after it."""
        self.items = self.items[:self.index] + [dict(item, status="todo", rounds=0) for item in items]
        self.items, self.misses = self.items[:MAX_ITEMS + self.index], 0

    def record(self, ok):
        """Tick the current step according to the result of its skills."""
        item = self.items[self.index]
        if ok:
            self.misses = 0
            item["rounds"] += 1
            if item["repeat"]:
                return
            item["status"] = "done"
        else:
            self.misses += 1
            if self.open_ended or self.misses < (REPEAT_MISSES if item["repeat"] else TRIES):
                return
            item["status"] = "done" if item["repeat"] and item["rounds"] else "failed"
        self.index, self.misses = self.index + 1, 0

    def render(self):
        marks = {"done": "done", "failed": "gave up"}
        lines = []
        for number, item in enumerate(self.items, 1):
            state = "NOW" if number - 1 == self.index else marks.get(item["status"], "later")
            rounds = f", {item['rounds']} done so far" if item["repeat"] and item["rounds"] else ""
            lines.append(f"{number}. [{state}{rounds}] {'REPEAT: ' if item['repeat'] else ''}{item['text']}")
        return "\n".join(lines)

    def now(self):
        item = self.items[self.index]
        again = f" The last attempt at this step did not succeed (attempt {self.misses + 1})." if self.misses else ""
        return f"Do step {self.index + 1} now and nothing else: {item['text']}.{again}"

    def summary(self):
        return [{key: item[key] for key in ("text", "repeat", "status", "rounds")} for item in self.items]
