import json
from pathlib import Path
import shutil

import pytest

from rsl import splits
from rsl.backends import AmpBackend, EpisodeResult, FakeBackend, parse_amp_units
from rsl.gate import compare
from rsl.library import changed_files, check, snapshot, version
from rsl.loop import ReviewerUnavailable, evaluate, learn, practice
from rsl.reviewers import FunctionReviewer

ROOT = Path(__file__).resolve().parents[1]
SPLIT = splits.explicit("t", ["make_kong", "swap_blocks"], ["cover_blocks"])


@pytest.fixture
def seed(tmp_path):
    return Path(shutil.copytree(ROOT / "library", tmp_path / "seed"))


def add_profile(library, task, note="pick then place"):
    (library / "tasks" / task).mkdir(parents=True, exist_ok=True)
    (library / "tasks" / task / "router.json").write_text(json.dumps({"note": note, "tools": {}}))


def test_seed_library_passes_static_checks():
    assert check(ROOT / "library", SPLIT.train, SPLIT.test) == []


def test_static_check_blocks_leakage_and_bad_files(seed):
    add_profile(seed, "cover_blocks")
    (seed / "skills" / "broken.py").write_text("def f(:\n")
    (seed / "harness" / "LESSONS.md").write_text("cover_blocks needs a lift first\n")
    (seed / "stray.txt").write_text("x")
    problems = " | ".join(check(seed, SPLIT.train, SPLIT.test))
    assert "outside the train split: cover_blocks" in problems
    assert "broken.py does not compile" in problems
    assert "names held-out tasks ['cover_blocks']" in problems
    assert "outside the library parts: stray.txt" in problems


def test_snapshot_keeps_only_allowed_profiles_and_versions_track_content(seed, tmp_path):
    add_profile(seed, "make_kong")
    add_profile(seed, "swap_blocks")
    copy = snapshot(seed, tmp_path / "snap", ["make_kong"])
    assert (copy / "tasks" / "make_kong").is_dir() and not (copy / "tasks" / "swap_blocks").exists()
    assert version(seed) != version(copy)
    assert changed_files(seed, copy) == ["tasks/swap_blocks/router.json"]


def results(table):
    return [EpisodeResult(t, i, i < wins) for t, (wins, n) in table.items() for i in range(n)]


def test_gate_rejects_regressions_and_accepts_gains():
    base = results({"a": (3, 5), "b": (3, 5)})
    assert compare(base, results({"a": (4, 5), "b": (3, 5)})).accepted
    assert not compare(base, results({"a": (5, 5), "b": (1, 5)})).accepted          # one task drops by 2
    assert not compare(base, results({"a": (2, 5), "b": (3, 5)})).accepted          # total falls
    assert not compare(base, results({"a": (3, 5), "b": (3, 5)}), require_gain=True).accepted


def solves_if_profiled(task, workspace):
    return (workspace / "tasks" / task / "router.json").is_file()


def test_loop_accepts_a_useful_proposal_and_rejects_leaky_or_empty_ones(seed, tmp_path):
    def good(workdir, packet, train):
        assert "make_kong: 0/" in packet
        add_profile(workdir, "make_kong")

    def leaky(workdir, packet, train):
        add_profile(workdir, "cover_blocks")

    def idle(workdir, packet, train):
        pass

    backend = FakeBackend(solves_if_profiled)
    reviewers = [FunctionReviewer("opus", good), FunctionReviewer("sol", leaky), FunctionReviewer("idle", idle)]
    final = learn(SPLIT, seed, tmp_path / "run", backend, reviewers, iterations=3)
    ledger = [json.loads(line) for line in (tmp_path / "run" / "ledger.jsonl").read_text().splitlines()]
    assert [e["accepted"] for e in ledger] == [True, False, False]
    assert "static check failed" in ledger[1]["reason"] and "changed nothing" in ledger[2]["reason"]
    assert (final / "tasks" / "make_kong" / "router.json").is_file()
    assert not (final / "tasks" / "cover_blocks").exists()
    assert ledger[1]["learn_success"] == 3                      # make_kong now solved on 3 learn episodes
    test_calls = [c for c in backend.calls if "cover_blocks" in c[0]]
    assert test_calls == []                                     # the loop never ran a test task

    summary = evaluate(SPLIT, final, tmp_path / "eval", backend)
    assert summary["corpus"] == "robodojo-seed2" and summary["per_task"]["cover_blocks"]["episodes"] == 10


def test_practice_selects_on_a_second_layout_group_and_reports_on_a_third(seed, tmp_path):
    def good(workdir, packet, train):
        add_profile(workdir, train[0])
        (workdir / ".claude" / "verify").mkdir(parents=True)   # hook records of the reviewer's own tool
        (workdir / ".claude" / "verify" / "evidence.json").write_text("{}")

    def solves_if_profiled(task, workspace):
        return (workspace / "tasks" / task / "router.json").is_file()

    backend = FakeBackend(solves_if_profiled)
    summary = practice("cover_blocks", seed, tmp_path / "run", backend, FunctionReviewer("opus", good), rounds=2,
                       episodes={"learn": 2, "gate": 3, "test": 4})
    assert summary["before"] == {"successes": 0, "score": 0, "episodes": 4}
    assert summary["after"] == {"successes": 4, "score": 0, "episodes": 4} and summary["library_changed"]
    groups = [corpus for _, corpus, _, _ in backend.calls]
    # test before, practice, base and candidate on the selection group, practice (all succeed: stop), test after
    assert groups == ["robodojo-seed2", "robodojo-seed0", "robodojo-seed1", "robodojo-seed1", "robodojo-seed0",
                      "robodojo-seed2"]
    ledger = [json.loads(line) for line in (tmp_path / "run" / "ledger.jsonl").read_text().splitlines()]
    assert [entry["accepted"] for entry in ledger] == [True]
    assert ledger[0]["changed"] == ["tasks/cover_blocks/router.json"]   # the tool's own files are no change
    assert len(list((tmp_path / "run" / "rounds" / "r1" / "proposal_opus" / "outside_library").iterdir())) == 1


def test_practice_keeps_the_seed_library_when_a_proposal_does_not_do_better(seed, tmp_path):
    def useless(workdir, packet, train):
        (workdir / "harness" / "LESSONS.md").write_text("nothing learned\n")

    backend = FakeBackend(lambda task, workspace: False)
    summary = practice("cover_blocks", seed, tmp_path / "run", backend, FunctionReviewer("opus", useless), rounds=2,
                       episodes={"learn": 2, "gate": 3, "test": 4})
    assert not summary["library_changed"] and summary["after"] == summary["before"]
    assert [corpus for _, corpus, _, _ in backend.calls].count("robodojo-seed2") == 1   # no second test run
    ledger = [json.loads(line) for line in (tmp_path / "run" / "ledger.jsonl").read_text().splitlines()]
    assert [entry["accepted"] for entry in ledger] == [False, False]


def test_practice_stops_when_the_reviewer_fails_and_resumes_without_repeating_finished_work(seed, tmp_path):
    class LimitedReviewer:
        name, calls = "opus", 0

        def propose(self, workdir, packet, train, **fill):
            self.calls += 1
            (workdir / ".claude").mkdir()
            (workdir / ".claude" / "session.jsonl").write_text("{}")
            if self.calls == 1:
                return 0   # usage limit reached: the tool wrote its own records, the library is unchanged
            add_profile(workdir, train[0])
            return 0

    backend = FakeBackend(lambda task, workspace: (workspace / "tasks" / task / "router.json").is_file())
    reviewer, sizes = LimitedReviewer(), {"learn": 2, "gate": 3, "test": 4}
    with pytest.raises(ReviewerUnavailable):
        practice("cover_blocks", seed, tmp_path / "run", backend, reviewer, rounds=2, episodes=sizes)
    assert not (tmp_path / "run" / "ledger.jsonl").exists()   # the failed review cost no round
    with pytest.raises(FileExistsError):
        practice("cover_blocks", seed, tmp_path / "run", backend, reviewer, rounds=2, episodes=sizes)
    summary = practice("cover_blocks", seed, tmp_path / "run", backend, reviewer, rounds=2, episodes=sizes, resume=True)
    assert summary["after"]["successes"] == 4 and summary["library_changed"]
    groups = [corpus for _, corpus, _, _ in backend.calls]
    assert groups.count("robodojo-seed2") == 2 and groups[:2] == ["robodojo-seed2", "robodojo-seed0"]
    assert groups[2:4] == ["robodojo-seed1", "robodojo-seed1"]   # the first practice batch was not run again
    assert len(list((tmp_path / "run" / "rounds" / "r1").glob("proposal_opus.interrupted_*"))) == 1
    again = practice("cover_blocks", seed, tmp_path / "run", backend, reviewer, rounds=2, episodes=sizes, resume=True)
    assert again == summary and len(backend.calls) == len(groups)   # a finished run is only read back


def test_gate_rejects_a_comparison_with_unequal_episode_counts():
    base = [EpisodeResult("make_kong", i, False) for i in range(3)]
    cand = [EpisodeResult("make_kong", i, True) for i in range(2)]
    assert not compare(base, cand).accepted


def test_loop_refuses_an_existing_run_directory(seed, tmp_path):
    (tmp_path / "run").mkdir()
    with pytest.raises(FileExistsError):
        learn(SPLIT, seed, tmp_path / "run", FakeBackend(lambda t, w: False), [], iterations=1)


def test_amp_command_and_unit_parsing(tmp_path):
    backend = AmpBackend(["uv", "run", "amp"], "/amp", "qwen-router", reasoning="max", extra_args=["--sandbox", "none"])
    cmd = backend.command("make_kong", "robodojo-seed0", 3, "/ws", "/out")
    assert cmd[:4] == ["uv", "run", "amp", "eval"] and cmd[cmd.index("--model") + 1] == "qwen-router"
    gate_cmd = backend.command("make_kong", "robodojo-seed0", 5, "/ws", "/out", first_layout=5)
    assert gate_cmd[gate_cmd.index("--layouts") + 1] == "5,6,7,8,9"
    assert cmd[-4:] == ["--reasoning", "max", "--sandbox", "none"]
    units = tmp_path / "cfg" / "agentic" / "units"
    units.mkdir(parents=True)
    (units / "make_kong__0001.json").write_text(json.dumps({"success": True, "turns": 4}))
    parsed = parse_amp_units(tmp_path, "make_kong")
    assert parsed[0].layout == 1 and parsed[0].success and parsed[0].turns == 4
    (units / "make_kong__0002.json").write_text(json.dumps({"turns": 4}))
    with pytest.raises(RuntimeError, match="INSUFFICIENT_DATA"):
        parse_amp_units(tmp_path, "make_kong")


def test_skills_must_use_only_the_public_robot_api(seed):
    (seed / "skills" / "direct.py").write_text("\n".join([
        "import socket",
        "from rsl.native import sim",
        "import perception",
        "",
        "def peek(robot):",
        "    perception._helper()",
        "    return robot._request('teacher_observation'), robot._rpc.request('x')",
    ]) + "\n")
    problems = " | ".join(check(seed, SPLIT.train, SPLIT.held_out))
    assert "direct.py:1 imports socket" in problems and "direct.py:2 imports rsl.native" in problems
    assert "direct.py:7 uses private attribute ._request" in problems and "._rpc" in problems
    assert "_helper" not in problems                     # module-private helpers of other skills are fine


def test_static_check_counts_router_tools_and_limits_harness_size(tmp_path):
    from rsl.library import MAX_HARNESS_CHARS, router_tools

    library = Path(shutil.copytree(ROOT / "seeds/task-naive", tmp_path / "library"))
    seed_tools = len(router_tools(library))
    assert check(library, SPLIT.train, SPLIT.test) == []
    extra = "".join(f"def tool_{i}(robot):\n    return {{'ok': True, 'measured': {{}}, 'why': ''}}\n\n\n"
                    for i in range(40))
    block = "def _block(robot):\n    return 1\n\n\ndef helper(value):\n    return value\n"
    (library / "skills" / "more.py").write_text(extra + block)
    assert check(library, SPLIT.train, SPLIT.test) == []          # the number of tools is not limited
    assert len(router_tools(library)) == seed_tools + 40           # hidden blocks and helpers are not tools
    (library / "harness" / "LESSONS.md").write_text("x" * MAX_HARNESS_CHARS)
    assert "every router turn reads all of it" in " | ".join(check(library, SPLIT.train, SPLIT.test))
