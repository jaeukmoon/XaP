import json
from pathlib import Path

import pytest
import yaml

from rsl import cli
from rsl.backends import FakeBackend
from rsl.practice_batches import read_practice_batches
from rsl.reviewers import FunctionReviewer
from rsl.splits import load_split


ROOT = Path(__file__).resolve().parents[1]
SCHEDULE = ROOT / "splits/agentic-v2-practice-batches.csv"


def test_mixed_schedule_rejects_incomplete_duplicate_or_future_cases():
    split = load_split(ROOT / "splits/agentic-v2.yaml")
    text = SCHEDULE.read_text()
    rows = text.splitlines()
    for broken in (rows[:-1], rows[:2] + rows[1:2] + rows[3:],
                   [rows[0], rows[1].replace(rows[1].split(",")[1], split.train[12]), *rows[2:]],
                   [rows[0], rows[1] + "1", *rows[2:]]):
        with pytest.raises(ValueError):
            read_practice_batches("\n".join(broken), split)


def test_cli_mixes_practice_and_replays_only_completed_first_phase(tmp_path, monkeypatch):
    split_path = ROOT / "splits/agentic-v2.yaml"
    split = load_split(split_path)
    batches = read_practice_batches(SCHEDULE.read_text(), split)
    assert {(t, layout) for b in batches for t, layout in b.cases} == {
        (t, layout) for t in split.train for layout in range(5)}
    run = tmp_path / "run"
    checkpoint = run / "checkpoints/after_12_tasks"
    reviews = []
    encountered = set()
    backend = FakeBackend(lambda t, ws: (ws / "harness/general.md").exists())

    def review(folder, packet, allowed):
        index = len(reviews)
        batch = batches[index]
        encountered.update(t for t, _ in batch.cases)
        assert set(allowed) == encountered
        assert checkpoint.exists() == (index >= 12)
        assert "before_practice" not in packet and "train_validation" not in packet
        for task, layout in batch.cases:
            assert f"- {task} layout {layout} (" in packet
        if index < 12:
            assert "## Earlier practice" not in packet
        else:
            history = packet.split("## Earlier practice for replay\n")[1]
            source = batches[batch.replay_batch - 1]
            assert len(history.strip().splitlines()) == 5
            assert all(f"- {task} layout {layout} (" in history for task, layout in source.cases)
        if index == 0:
            (folder / "harness/general.md").write_text(split.train[-1])  # Future task must be rejected.
        if index == 1:
            (folder / "harness/general.md").write_text("Use measured clearance.")
        reviews.append(index)

    monkeypatch.setattr(cli, "_backend", lambda config: backend)
    monkeypatch.setattr(cli, "CommandReviewer", lambda *args: FunctionReviewer("fixture", review))
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(dict(split=str(split_path), seed_library=str(ROOT / "seeds/task-naive"),
                                         run_dir=str(run), iterations=24, practice_schedule=str(SCHEDULE),
                                         reviewers=[dict(name="fixture", command=[])])))
    assert cli.main(["learn", "--config", str(config)]) == 0
    assert len(reviews) == 24 and (run / "practice_schedule.csv").read_bytes() == SCHEDULE.read_bytes()
    ledger = [json.loads(line) for line in (run / "ledger.jsonl").read_text().splitlines()]
    assert sum(row["learn_episodes"] for row in ledger) == 120
    assert sum(row["replay_cases_supplied"] for row in ledger) == 60
    assert "static check failed" in ledger[0]["reason"] and ledger[1]["accepted"]
    for size in (0, 12, 24):
        record = json.loads((run / f"checkpoints/after_{size}_tasks/checkpoint.json").read_text())
        assert record["tasks_seen"] == split.train[:size]
    first_probes = [t for tasks, _, _, path in backend.calls if "before_practice" in path for t in tasks]
    assert sorted(first_probes) == sorted(split.train)
    for tasks, _, _, _ in backend.calls:
        assert set(tasks) <= set(split.train)
    for index, batch in enumerate(batches):
        path = run / f"iterations/k{index:03d}/learn_results.json"
        cases = json.loads(path.read_text())
        assert [(r["task"], r["layout"]) for r in cases] == list(batch.cases)
