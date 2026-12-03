"""Validate the frozen practice and reviewer replay schedule for the 0/12/24 comparison."""
import csv
from dataclasses import dataclass
from io import StringIO


@dataclass(frozen=True)
class PracticeBatch:
    cases: tuple
    replay_batch: int | None  # One-based source batch from the completed first phase.


def read_practice_batches(text, split):
    if len(split.train) != 24 or split.episodes["learn"] != 5:
        raise ValueError("Mixed practice requires 24 train tasks and five layouts per task")
    rows = list(csv.DictReader(StringIO(text)))
    if len(rows) != 120:
        raise ValueError("Expected 120 practice rows")
    batches = []
    observed = set()
    for index in range(24):
        batch_rows = rows[5 * index:5 * (index + 1)]
        if any(int(row["batch"]) != index + 1 for row in batch_rows):
            raise ValueError("Expected 24 ordered batches of five rows")
        cases = tuple((row["task"], int(row["layout"])) for row in batch_rows)
        tasks = {task for task, _ in cases}
        phase = split.train[:12] if index < 12 else split.train[12:]
        if len(tasks) != 5 or not tasks.issubset(phase):
            raise ValueError(f"Wrong or repeated practice task in batch {index + 1}")
        if any(layout not in range(5) or (task, layout) in observed for task, layout in cases):
            raise ValueError(f"Unexpected or duplicate practice layout in batch {index + 1}")
        observed.update(cases)
        replay_values = {row["replay_batch"] for row in batch_rows}
        if len(replay_values) != 1:
            raise ValueError("All cases in a batch must reference the same replay batch")
        value = replay_values.pop()
        replay = int(value) if value else None
        if (index < 12 and replay is not None) or (index >= 12 and replay not in range(1, 13)):
            raise ValueError("Replay must come from phase one and only enter phase two")
        batches.append(PracticeBatch(cases, replay))
    if {batch.replay_batch for batch in batches[12:]} != set(range(1, 13)):
        raise ValueError("Replay each first-phase practice batch exactly once")
    return batches
