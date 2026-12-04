# RoboDojo skill learning

[Pickup training results and skill revision logs](results/pickup-training/README.md) | [Frozen libraries and dustbin evaluation](bundles/pickup/README.md)

A small router model (Qwen3.8-Flash-Next, Qwen3.5 4B/9B) runs RoboDojo episodes by choosing which
shared skill to call. Frontier reviewers (Opus through Claude Code, Sol through Codex) read the
router's results on the **train** tasks and refine the shared skills, the shared markdown harness
and the per-task router profiles. The library they produce is scored once on the **test** tasks.

## What is learned

Use head and wrist RGB, measured robot state, and fixed camera intrinsics and mounting transforms. Camera calibration is an installation-time input shared across conditions. Use it to compute rays from pixels. A single RGB pixel requires an explicit plane or additional observation to infer distance. Exclude simulator depth, masks, object poses, per-scene geometry and privileged run-time camera state. The earlier calibrated pickup scores are historical.

The native 24-task comparison starts from `seeds/task-naive/`. The older `library/` contains pickup development work and is ineligible as the zero-task control. The runner snapshots the seed and develops its own copy.

The [practice schedule](splits/agentic-v2-practice-batches.csv) mixes five distinct tasks per batch. Freeze before the first episode and after batches 12 and 24, once every task in the current group has supplied five layouts. Once all three checkpoints exist, `rsl compare-checkpoints --config config/native-qwen9b.local.yaml --out <fresh-directory>` scores them on the same held-out cases. See `splits/agentic-v2.md` for the design.

For a future physical robot, the geometry provider can use installation-measured camera and hand-eye calibration. Both library versions must use the same installation and RGB alignment check. The current simulated seed estimates only planar x/y from gripper image motion and measured end-effector positions. Its estimate is approximate when the fingertips and target are at different heights.

- `harness/*.md`: shared instructions every router episode reads (`ROUTER.md`) and shared lessons (`LESSONS.md`).
- `skills/*.py`: shared skills on the AMP robot API. Every skill returns `{'ok', 'measured', 'why'}` and refuses
  before moving when a precondition fails (`skills/contract.py`).
- `tasks/<task>/router.json`: per-task tool list and note (`note`, `tools`), allowed only for train tasks.

## Splits

The 42 tasks and their five RoboDojo dimensions are fixed in `catalog/robodojo42.yaml`.

```bash
rsl show splits/agentic-v2.yaml   # the debated split (see splits/agentic-v2.md)
rsl split stratified --name stratified-30-seed0 --test-fraction 0.3 --seed 0 --out splits/stratified-30-seed0.yaml
rsl split holdout --name holdout-memory --category memory --out splits/holdout-memory.yaml
rsl split explicit --name mine --train make_kong,swap_blocks --test cover_blocks --out splits/mine.yaml
rsl show splits/stratified-30-seed0.yaml
```

- `stratified`: holds out the same share of every dimension, so each dimension is tested.
- `holdout`: tests one whole dimension the library never practiced.
- For agentic-v2, use robodojo-seed0 throughout. Practice on train layouts 0-4 and validate on 5-9.
  Test and diagnostics use held-out tasks. Other splits specify their own corpora.

## Learning loop

```bash
cp config/learn.example.yaml config/learn.local.yaml   # edit backend and reviewer commands
rsl check --split splits/stratified-30-seed0.yaml --library library
rsl learn --config config/learn.local.yaml
rsl evaluate --config config/learn.local.yaml --library runs/stratified-30-seed0/run1/library --out runs/stratified-30-seed0/run1/test
```

Each iteration:

1. Run the router on the train tasks (learn corpus) with the current library.
2. One reviewer (they take turns) edits a copy of the library from a packet of train results and failed-trace locations.
3. Static check: Python compiles, profiles only for train tasks, no file names a test task, nothing outside the library parts.
4. Gate: run current and proposal on fresh gate episodes. Adopt only if total successes do not fall and no task
   loses more than `max_task_drop`. Results are cached per library version.
5. Append the outcome to `ledger.jsonl`. A rejected proposal stays on disk for inspection.

The skill-writing loop uses train tasks only. Under the 2026-12-03 meeting decision, evaluation scores and status may inform the harness training method and training code. Record the panel and method changes when using this feedback; keep evaluation trajectories and task-specific fixes out of the skill-writing loop.

## Backends

- `NativeBackend` (this Windows PC) runs RoboDojo in Isaac Sim 5.1 natively, one fresh simulator process per
  episode, through the GPT-as-Policy RoboDojo bridge (official RoboDojo f57e163). The program layer follows RAX:
  the router calls skills, each skill checks preconditions, moves, verifies and returns `{ok, measured, why}`.
  - `src/rsl/native/sim.py`: start the simulator, wait for its ready line, RPC connection, shutdown.
  - `src/rsl/native/robot.py`: the robot API skills use: `pose`, `opening`, `images`, `move_eef` (bounded IK
    step plus one 25 Hz physics step per control), `set_gripper`, `hold`. World frame, metres, wxyz quaternions.
  - `src/rsl/native/program.py`: the episode loop. The router (`ChatRouter`: any OpenAI-compatible endpoint such as
    llama.cpp or vLLM serving Qwen) sees only the harness, the task note, the tool list, the last result and the
    head image, and answers with one JSON tool call. `ScriptedRouter` replays fixed calls for smoke tests.
  - Smoke test: `rsl episode --config config/native-smoke.local.yaml --task stack_blocks --layout 0 --out runs/smoke/x`.
  - Known limit: tasks with articulated objects (for example `make_toast`) fail on Windows because RoboDojo's PhysX
    warning monitor imports the Linux-only `fcntl`. Skills may use the fixed camera calibration.
- `AmpBackend` runs `amp eval robodojo` from [apple-aiml-research/ml-amp](https://github.com/apple-aiml-research/ml-amp)
  with the library snapshot as `--workspace`. AMP needs Linux x86_64, bubblewrap, Isaac Sim 5.1, RoboDojo at its pin
  (09bd5f5) and the assets (about 39 GB). The episode record fields it parses are unverified against AMP's code;
  parsing fails closed when `success` is missing.
- `FakeBackend` is a deterministic stand-in used by the tests.

## Not built yet

- **AMP router adapter** (only for `AmpBackend` on Linux): an OpenAI-compatible endpoint between AMP and the small
  model that turns the router's tool call into AMP's one `python` call. The native runtime does not need it: its
  episode loop already plays that role.
- **Frontier escalation at test time**: calling a reviewer when the router gives up on a test task, with the cost recorded.
- **Task skills**: the seed library has only generic motion primitives; grasp, place and perception skills are what
  the reviewers are expected to write.

## Tests

```bash
python -m venv .venv && .venv/Scripts/python -m pip install -e ".[test]"
.venv/Scripts/python -m pytest -q
```
