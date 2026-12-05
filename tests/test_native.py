import json
from pathlib import Path
import shutil
import zlib

import numpy as np
import pytest

from rsl.backends import eval_seed_of
from rsl.native.program import ScriptedRouter, load_skills, parse_call, png_bytes, run_episode, tool_table
from rsl.native.robot import EpisodeEnded, Robot

ROOT = Path(__file__).resolve().parents[1]


class FakeRPC:
    """Bridge stand-in: each step moves each arm up to 2 cm toward its IK target; z is capped at 1.1 m."""

    def __init__(self, success_height=None, step_limit=200):
        self.pos = np.array([[-0.2, 0.0, 0.9], [0.2, 0.0, 0.9]])
        self.quat = np.array([[1.0, 0, 0, 0], [1.0, 0, 0, 0]])
        self.opening = np.array([1.0, 1.0])
        self.step_id, self.step_limit, self.success_height = 0, step_limit, success_height
        self.target = None

    def request(self, op, episode_id=None, step_id=None, **kwargs):
        assert step_id == self.step_id, "client must send the current step id"
        if op == "teacher_observation":
            states = np.zeros(14)
            states[6], states[13] = self.opening
            return dict(instruction="lift the right hand", remaining_steps=self.step_limit - self.step_id, states=states,
                        eef_positions=self.pos.copy(), eef_quaternions_wxyz=self.quat.copy(),
                        cam_high=np.zeros((4, 6, 3), np.uint8))
        if op == "eef_joint_target":
            self.target = kwargs["targets"]
            return dict(action=[0.0] * 14, physical_steps=0)
        if op == "chunk_step":
            for i, arm in enumerate(("left", "right")):
                goal = np.minimum(np.asarray(self.target[arm]["position"]), [9, 9, 1.1])
                delta = goal - self.pos[i]
                norm = np.linalg.norm(delta)
                self.pos[i] += delta if norm <= 0.02 else delta / norm * 0.02
                self.quat[i] = np.asarray(self.target[arm]["quaternion_wxyz"], float)
                self.opening[i] = self.target[arm]["gripper_opening"]
            self.step_id += 1
            success = self.success_height is not None and self.pos[1, 2] >= self.success_height
            truncated = not success and self.step_id >= self.step_limit
            return dict(step_id=self.step_id, steps=[dict(success=success, terminated=success, truncated=truncated)])
        raise ValueError(op)


@pytest.fixture
def workspace(tmp_path):
    return Path(shutil.copytree(ROOT / "library", tmp_path / "ws"))


def test_move_eef_reaches_or_reports_unreachable():
    robot = Robot(FakeRPC(), "e1")
    res = robot.move_eef("right", [0.2, 0.0, 0.98])
    assert res["ok"] and res["measured"]["steps"] == 4 and robot.pose("left")[0][2] == pytest.approx(0.9)
    blocked = robot.move_eef("right", [0.2, 0.0, 1.3], max_steps=30)
    assert not blocked["ok"] and "stopped 0.200 m" in blocked["why"]
    assert not robot.move_eef("right", [0.2, 0.0])["ok"]                     # refused, nothing moved


def test_gripper_and_episode_end():
    robot = Robot(FakeRPC(step_limit=10), "e1")
    assert robot.set_gripper("left", closed=True, steps=3)["measured"]["opening"] == 0.0
    with pytest.raises(EpisodeEnded):
        robot.hold(20)
    assert robot.ended and not robot.success and robot.step_id == 10


def test_gripper_keeps_its_last_command_while_the_other_arm_moves():
    rpc = FakeRPC()
    robot = Robot(rpc, "e1")
    robot.set_gripper("left", closed=True, steps=2)
    rpc.opening[0] = 0.4                                   # the jaws stopped on something
    robot.obs = robot._observe()
    robot.move_eef("right", [0.2, 0.0, 0.94])
    robot.hold(2)
    assert rpc.target["left"]["gripper_closed"] is True and rpc.target["left"]["gripper_opening"] == 0.0
    assert rpc.target["right"]["gripper_opening"] == 1.0   # never commanded: it follows what is measured
    robot.set_gripper("left", closed=False, steps=1)
    robot.hold(1)
    assert rpc.target["left"]["gripper_closed"] is False and rpc.target["left"]["gripper_opening"] == 1.0


def test_episode_loop_runs_skills_and_reports_native_success(workspace, tmp_path):
    router = ScriptedRouter([
        {"tool": "motion.no_such_skill", "args": {}},
        {"tool": "motion.move_arm_by", "args": {"arm": "right", "dz": 0.5}},           # refused: too far
        {"tool": "motion.move_arm_by", "args": {"arm": "right", "height": 0.1}},       # bad argument name
        {"tool": "motion.move_arm_by", "args": {"arm": "right", "dz": 0.08}},
    ])
    summary = run_episode(Robot(FakeRPC(success_height=0.97), "e1"), workspace, "make_kong", router,
                          tmp_path / "router.jsonl")
    lines = [json.loads(line) for line in (tmp_path / "router.jsonl").read_text().splitlines()]
    whys = [line["result"]["why"] for line in lines]
    assert "unknown tool" in whys[0] and "0.15 m" in whys[1] and "bad arguments" in whys[2]
    assert summary["success"] and summary["outcome"] == "native success" and summary["calls"] == 4


def test_router_give_up_stops_without_moving(workspace, tmp_path):
    rpc = FakeRPC()
    summary = run_episode(Robot(rpc, "e1"), workspace, "make_kong", ScriptedRouter([]), tmp_path / "r.jsonl")
    assert summary["outcome"].startswith("give_up") and rpc.step_id == 0


def test_task_profile_limits_tools(workspace):
    (workspace / "tasks" / "make_kong").mkdir()
    (workspace / "tasks" / "make_kong" / "router.json").write_text(json.dumps(
        {"note": "lift", "tools": {"lift": {"skill": "motion.move_arm_by"}}}))
    skills = load_skills(workspace)
    assert "motion.move_arm_by" in skills and not any(name.startswith("contract.") for name in skills)
    assert tool_table(workspace, "make_kong", skills) == ("lift", {"lift": "motion.move_arm_by"})
    (workspace / "tasks" / "make_kong" / "router.json").write_text(json.dumps(
        {"note": "", "tools": {"x": {"skill": "motion.missing"}}}))
    with pytest.raises(ValueError, match="unknown skills"):
        tool_table(workspace, "make_kong", skills)


def test_parse_call_png_and_corpus_seed():
    assert parse_call('<think>{"tool":"x"}</think> sure: {"tool": "give_up", "args": {"reason": "ok"}}') == \
        {"tool": "give_up", "args": {"reason": "ok"}}
    assert parse_call("no json here") is None
    listed = "Here is the plan.\n1. pick up the cup\n2) REPEAT: put a bottle in the bin\n- not a step\n"
    steps = [{"text": "pick up the cup", "repeat": False}, {"text": "put a bottle in the bin", "repeat": True}]
    assert parse_call(listed) == parse_call(listed, "plan") == {"tool": "plan", "args": {"items": steps}}
    both = listed + "```python\na = 1\n```"
    assert parse_call(both, "plan")["tool"] == "plan" and parse_call(both, "program")["tool"] == "run_program"
    assert parse_call("Plan.\n```python\na = 1\n```") == {"tool": "run_program", "args": {"code": "a = 1\n"}}
    assert parse_call("```python\na\n```\n```python\nb\n```") is None
    png = png_bytes(np.full((3, 5, 3), 200, np.uint8))
    assert png[:8] == b"\x89PNG\r\n\x1a\n" and int.from_bytes(png[16:20], "big") == 5
    idat = png[png.index(b"IDAT") + 4:png.index(b"IEND") - 8]
    assert len(zlib.decompress(idat)) == 3 * (1 + 5 * 3)
    assert eval_seed_of("robodojo-seed2") == 2
    with pytest.raises(ValueError):
        eval_seed_of("seed2")


def test_conditional_cell_records_only_dispatched_skills_at_episode_end(workspace, tmp_path):
    code = ("arms = motion.where_are_arms()\n"
            "if not arms['ok']:\n"
            "    motion.open_gripper(arm='left')\n"
            "if arms['ok']:\n"
            "    motion.move_arm_by(arm='right', dz=0.08)")
    router = ScriptedRouter([parse_call(f"```python\n{code}\n```")])
    log = tmp_path / "router.jsonl"
    result = run_episode(Robot(FakeRPC(success_height=0.97), "e"), workspace, "fixture", router, log)
    turn = json.loads(log.read_text())
    events = turn["executed_skills"]
    assert result["success"] and [e["skill"] for e in events] == ["motion.where_are_arms", "motion.move_arm_by"]
    assert events[-1]["ok"] and events[-1]["end_step"] == result["steps"]
    assert all(e["seconds"] >= 0 for e in events)
    assert "executed_skills" not in turn["result"]


class Listening(ScriptedRouter):
    """A scripted router that keeps what the loop told it."""

    def decide(self, system, turn, image_png, expect=None):
        self.heard = getattr(self, "heard", []) + [(expect, turn)]
        return super().decide(system, turn, image_png, expect)


def test_plan_first_loop_ticks_steps_by_skill_results_and_ends_by_itself(workspace, tmp_path):
    def program(code):
        return parse_call(f"```python\n{code}\n```")

    plan = parse_call("1. raise the right gripper\n2. REPEAT: raise it again\n3. open the left gripper", "plan")
    lift, opened = program("motion.move_arm_by(arm='right', dz=0.02)"), program("motion.open_gripper(arm='left')")
    router = Listening([plan, lift, lift, program("motion.move_arm_by(arm='right', dz=0.5)"),
                        program("motion.move_arm_by(arm='right', dz=0.6)"), opened, lift])
    log = tmp_path / "router.jsonl"
    result = run_episode(Robot(FakeRPC(), "e"), workspace, "fixture", router, log)
    assert result["outcome"] == "plan finished" and result["calls"] == 6 and len(router.calls) == 1
    assert [(s["status"], s["rounds"]) for s in result["plan"]] == [("done", 1), ("done", 1), ("done", 1)]
    assert [expect for expect, _ in router.heard] == ["plan"] + ["program"] * 5
    told = [turn for _, turn in router.heard]
    assert told[0].endswith("Now write the plan: a numbered list of steps, no code.")
    assert "1. [NOW] raise the right gripper" in told[1] and told[1].endswith("Do step 1 now and nothing else: raise the right gripper.")
    assert "1. [done] raise" in told[3] and "2. [NOW, 1 done so far] REPEAT: raise it again" in told[3]
    assert "The last attempt at this step did not succeed (attempt 2)" in told[4] and "0.15 m" in told[4]
    assert "3. [NOW] open the left gripper" in told[5]
    turns = [json.loads(line) for line in log.read_text().splitlines()]
    assert turns[0]["call"]["tool"] == "plan" and turns[-1]["plan"][2]["status"] == "done"


def test_plan_gives_a_step_three_tries_then_moves_on_and_can_be_rewritten():
    from rsl.native.plan import Checklist, parse_plan

    plan = Checklist(parse_plan("1. first\n2. second\n3. third"))
    for ok in (False, False, False, True):
        plan.record(ok)
    assert [s["status"] for s in plan.summary()] == ["failed", "done", "todo"] and plan.index == 2
    assert "1. [gave up] first" in plan.render() and "3. [NOW] third" in plan.render()
    plan.replace_rest(parse_plan("1. another way\n2. REPEAT: and again"))
    assert [s["text"] for s in plan.summary()] == ["first", "second", "another way", "and again"]
    plan.record(True)
    for ok in (False, False):                       # a REPEAT step that never succeeded is given up
        plan.record(ok)
    assert plan.finished and plan.summary()[-1]["status"] == "failed"
    assert parse_plan("no steps here") is None and len(parse_plan("\n".join(f"{i}. x" for i in range(1, 40)))) == 12
    script = Checklist.unplanned("anything")
    for _ in range(9):
        script.record(False)
    assert not script.finished                      # a fixed script is never cut short by its own failures


def test_nothing_from_the_success_check_reaches_the_router(workspace, tmp_path):
    lift = parse_call("```python\nmotion.move_arm_by(arm='right', dz=0.05)\n```")
    plan = parse_call("1. REPEAT: raise the right gripper", "plan")
    router = Listening([plan, lift, lift, lift])
    robot = Robot(FakeRPC(success_height=0.99), "e")
    result = run_episode(robot, workspace, "fixture", router, tmp_path / "router.jsonl")
    assert result["success"] and result["outcome"] == "native success" and result["calls"] == 3
    for _, turn in router.heard:                      # the episode succeeded, the router was never told
        assert not any(word in turn.lower() for word in ("success", "score", "native", "evaluat"))
        assert set(line.split(":")[0].split(" ")[0] for line in turn.splitlines() if line[:1].isupper()) <= {
            "Task", "Reply", "Remaining", "Plan", "Last", "Do", "Now"}


def test_failed_program_sent_again_unchanged_is_not_run_twice(workspace, tmp_path):
    refused = parse_call("```python\nmotion.move_arm_by(arm='right', dz=0.5)\n```")     # too far: nothing moves
    lift = parse_call("```python\nmotion.move_arm_by(arm='right', dz=0.02)\n```")
    log = tmp_path / "router.jsonl"
    run_episode(Robot(FakeRPC(), "e"), workspace, "fixture", ScriptedRouter([refused, refused, lift, lift]), log)
    turns = [json.loads(line) for line in log.read_text().splitlines()]
    assert "0.15 m" in turns[0]["result"]["why"] and turns[0]["executed_skills"]
    assert turns[1]["result"]["why"].startswith("this is the same program") and "0.15 m" in turns[1]["result"]["why"]
    assert turns[1]["executed_skills"] == []
    assert turns[2]["result"]["ok"] and turns[3]["result"]["ok"]      # a program that works may be sent again


def test_batch_retries_an_unstable_scene_reset_once(monkeypatch, tmp_path):
    from rsl.backends import EpisodeResult, NativeBackend

    monkeypatch.setattr("rsl.native.experiment_metadata.export", lambda *paths: None)
    backend = NativeBackend({}, {"kind": "scripted", "calls": []})
    attempts = []

    def run_one(task, eval_seed, layout, workspace, output):
        attempts.append(Path(output).relative_to(tmp_path).as_posix())
        if layout == 5 and len(attempts) == 1:
            raise RuntimeError("UnStableError: All scene Unstable Error!")
        return EpisodeResult(task, layout, True, 1.0, 1, 1.0, str(output))

    monkeypatch.setattr(backend, "run_one", run_one)
    results = backend.run(["general_pickup"], "robodojo-seed0", 2, tmp_path / "ws", tmp_path, first_layout=5)
    assert [r.layout for r in results] == [5, 6]
    assert attempts == ["general_pickup/0005", "reset_retry/general_pickup/0005", "general_pickup/0006"]

    def never_five(task, eval_seed, layout, workspace, output):
        if layout == 5:
            raise RuntimeError("UnStableError: All scene Unstable Error!")
        return EpisodeResult(task, layout, True, 1.0, 1, 1.0, str(output))

    monkeypatch.setattr(backend, "run_one", never_five)
    (tmp_path / "second").mkdir()
    kept = backend.run(["general_pickup"], "robodojo-seed0", 2, tmp_path / "ws", tmp_path / "second", first_layout=5)
    assert [r.layout for r in kept] == [6]          # the layout that cannot be reset is left out and recorded
    assert json.loads((tmp_path / "second/invalid_layouts.json").read_text())[0]["layout"] == 5
    with pytest.raises(RuntimeError, match="INSUFFICIENT_DATA"):
        backend.run(["general_pickup"], "robodojo-seed0", 1, tmp_path / "ws", tmp_path / "second", first_layout=5)
    hangs = []

    def hang_once(task, eval_seed, layout, workspace, output):
        hangs.append(layout)
        if len(hangs) == 1:
            raise TimeoutError("Simulator not ready after 600s")
        return EpisodeResult(task, layout, True, 1.0, 1, 1.0, str(output))

    monkeypatch.setattr(backend, "run_one", hang_once)
    assert len(backend.run(["general_pickup"], "robodojo-seed0", 1, tmp_path / "ws", tmp_path / "hang")) == 1

    def never_starts_on_layout_0(task, eval_seed, layout, workspace, output):
        if layout == 0:
            raise TimeoutError("Simulator not ready")
        return EpisodeResult(task, layout, True, 1.0, 1, 1.0, str(output))

    monkeypatch.setattr(backend, "run_one", never_starts_on_layout_0)
    kept = backend.run(["general_pickup"], "robodojo-seed0", 2, tmp_path / "ws", tmp_path / "hang_twice")
    assert [result.layout for result in kept] == [1]   # the lost layout is no episode, and no failure either
    lost = json.loads((tmp_path / "hang_twice" / "invalid_layouts.json").read_text())
    assert lost == [{"task": "general_pickup", "layout": 0, "reason": "simulator did not start twice"}]
    with pytest.raises(RuntimeError, match="INSUFFICIENT_DATA"):
        backend.run(["general_pickup"], "robodojo-seed0", 1, tmp_path / "ws", tmp_path / "hang_only")
    # An interrupted batch is continued: a finished episode is read back, an unfinished folder is set aside.
    batch = tmp_path / "interrupted" / "general_pickup"
    (batch / "0000").mkdir(parents=True)
    (batch / "0000" / "episode.json").write_text(json.dumps(
        {"calls": 3, "wall_s": 9.0, "native": {"valid_for_success_rate": True, "native_success": True, "native_score": 1.0}}))
    (batch / "0001" / "native").mkdir(parents=True)
    ran = []
    monkeypatch.setattr(backend, "run_one", lambda task, seed, layout, ws, out: ran.append(layout) or
                        EpisodeResult(task, layout, False, 0.0, 1, 1.0, str(out)))
    continued = backend.run(["general_pickup"], "robodojo-seed0", 2, tmp_path / "ws", tmp_path / "interrupted")
    assert ran == [1] and [(r.layout, r.success, r.turns) for r in continued] == [(0, True, 3), (1, False, 1)]
    assert len(list(batch.glob("0001.interrupted_*"))) == 1
    monkeypatch.setattr(backend, "run_one", lambda *a: (_ for _ in ()).throw(RuntimeError("simulator crashed")))
    with pytest.raises(RuntimeError, match="simulator crashed"):
        backend.run(["general_pickup"], "robodojo-seed0", 1, tmp_path / "ws", tmp_path / "third")


def test_cut_off_reply_is_retried_with_a_short_reply_request_and_counted(monkeypatch):
    import io
    from rsl.native.program import ChatRouter

    runaway = "```python\n" + "motion.open_gripper(arm='left')\n" * 60
    replies = iter([(runaway, "length"), (runaway, "length"), ("```python\ngive_up('no tool places things')\n```", "stop")])
    sent = []

    def respond(request, timeout):
        sent.append(json.loads(request.data))
        text, finish = next(replies)
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": text}, "finish_reason": finish}]}).encode())

    monkeypatch.setattr("rsl.native.program.urllib.request.urlopen", respond)
    router = ChatRouter("http://localhost.invalid", "test")
    call = router.decide("system", "turn", None)
    assert call["tool"] == "run_program" and "give_up" in call["args"]["code"]
    assert router.request_stats()["replies_cut_off"] == 2
    retry = sent[1]["messages"]
    assert "cut off" in retry[-1]["content"] and "at most 10 lines" in retry[-1]["content"]
    assert retry[-2]["content"].count("open_gripper") == 7 and retry[-2]["content"].endswith("...")
    assert sent[1]["repeat_penalty"] == 1.15 and "repeat_penalty" not in sent[0]

    always = iter([(runaway, "length")] * 3)
    monkeypatch.setattr("rsl.native.program.urllib.request.urlopen", lambda request, timeout: io.BytesIO(json.dumps(
        {"choices": [{"message": {"content": next(always)[0]}, "finish_reason": "length"}]}).encode()))
    lost = ChatRouter("http://localhost.invalid", "test").decide("system", "turn", None)
    assert lost == {"tool": "give_up", "args": {"reason": "router produced no program (3 replies cut off at the token limit)"}}


def test_episode_summary_says_whether_any_skill_ran(workspace, tmp_path):
    idle = run_episode(Robot(FakeRPC(), "e"), workspace, "fixture", ScriptedRouter([]), tmp_path / "idle.jsonl")
    assert idle["skills_dispatched"] == 0 and not idle["valid_attempt"]
    lift = parse_call("```python\nmotion.move_arm_by(arm='right', dz=0.02)\n```")
    moved = run_episode(Robot(FakeRPC(), "e"), workspace, "fixture", ScriptedRouter([lift]), tmp_path / "moved.jsonl")
    assert moved["skills_dispatched"] == 1 and moved["valid_attempt"]


def test_router_http_usage_includes_invalid_reply_retry(monkeypatch):
    import io
    from rsl.native.program import ChatRouter

    messages = iter(["no tool call", '{"tool":"done","args":{}}'])

    def respond(request, timeout):
        body = {"choices": [{"message": {"content": next(messages)}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 3}}
        return io.BytesIO(json.dumps(body).encode())

    monkeypatch.setattr("rsl.native.program.urllib.request.urlopen", respond)
    router = ChatRouter("http://localhost.invalid", "test", retries=1)
    assert router.decide("system", "turn", None)["tool"] == "done"
    stats = router.request_stats()
    assert stats["requests"] == stats["requests_with_token_usage"] == 2
    assert (stats["input_tokens_reported"], stats["output_tokens_reported"]) == (24, 6)


def test_router_memory_shows_earlier_turns_as_text_only(monkeypatch):
    import io
    from rsl.native.program import ChatRouter

    sent = []

    def respond(request, timeout):
        sent.append(json.loads(request.data)["messages"])
        reply = "```python\nprint(%d)\n```" % len(sent)
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": reply}}]}).encode())

    monkeypatch.setattr("rsl.native.program.urllib.request.urlopen", respond)
    for memory_turns, expected_roles in ((0, ["system", "user"]), (1, ["system", "user", "assistant", "user"])):
        sent.clear()
        router = ChatRouter("http://localhost.invalid", "test", memory_turns=memory_turns)
        for turn in ("first", "second", "third"):
            router.decide("system", turn, b"png")
        assert [m["role"] for m in sent[-1]] == expected_roles
        assert sent[-1][-1]["content"][0]["text"] == "third"
    assert sent[-1][1]["content"] == "second" and "print(2)" in sent[-1][2]["content"]


@pytest.mark.parametrize("library", ["seeds/task-naive", "library"])
def test_shipped_style_example_is_a_valid_program_for_its_own_tools(library):
    import ast

    from rsl.native.cell import check

    example = ROOT / library / "harness" / "ROUTER_EXAMPLE.md"
    if not example.exists():
        pytest.skip("this library ships no style example")
    skills = load_skills(ROOT / library)
    tree = check(parse_call(example.read_text(encoding="utf-8"))["args"]["code"], skills)
    called = {f"{node.func.value.id}.{node.func.attr}" for node in ast.walk(tree) if isinstance(node, ast.Call)
              and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name)}
    assert called and called <= set(skills), called - set(skills)   # the router copies names from the example
