# Handoff: build the baseline skill library (written 2026-12-02 by Claude, for Codex / GPT-6 Astra)

Read this first, then `README.md` and `splits/agentic-v2.md`.

## Current primary experiment

Use the 0-, 12- and 24-task comparison in `splits/agentic-v2.md`. The native learning config starts from `seeds/task-naive` and uses `splits/agentic-v2-practice-batches.csv`. Run 12 mixed batches on each group of 12 tasks, with five distinct task/layout cases per batch and one Sol revision opportunity. In the second group, provide the scheduled practice records from the first group as replay. Freeze after 0, 60 and 120 practice cases. Keep reviewer context within this campaign. Historical pickup results, skill constants and trajectories must stay outside it. Freeze all three checkpoints before testing. Launch only upon an explicit experiment-start request.

## Historical pickup baseline with supplied calibration

On 2026-12-03 the home Windows machine published the frozen library at `runs/baseline-v1/library`. Its content version is `fa220f061653` and its source run is `runs/pickup_q8_wrist_centered_contact`. Keep this historical pickup comparison separate from the 0/12/24-task campaign. Both pickup versions used a fixed table plane. The local Qwen3.5-9B Q8_0 router ran every scored episode with seed 0 and a 200-step limit.

Practice layouts 0–4 yielded 5 native wins in 5 scheduled cases, using 420 control steps, 6 router requests and 18 vision requests. Disjoint training-validation layouts 5–9 yielded 4 native wins in 5 scheduled cases, using 494 steps, 6 router requests and 22 vision requests. Layout 5 failed the native stability check before the first action on two fresh starts. Scored wall time was 464 seconds for practice and 441 seconds for validation. Validation wall time including both reset attempts was 519 seconds. The pre-development Q8 library yielded 1/5 and 0/5 confirmed wins on the same panels. New-task transfer remains unmeasured. The validation aggregate was consulted repeatedly during development.

`runs/baseline-v1/provenance.json` contains the release audit. `runs/pickup_q8_wrist_centered_contact/paired_vs_initial.json` contains the paired comparison. Per-episode timing, Q8 request counts and executed skill timelines are in the source run's `metadata/` directory. The additional regrasp-identity and opposed-edge candidates stayed outside this release.

## Goal

A small open VLM router (Qwen3.5-9B, local) runs RoboDojo episodes by choosing one shared Python skill per turn.
Frontier models (you, Astra; also Opus and Sol) write and refine the shared skills (`library/skills/*.py`) and the
shared markdown harness (`library/harness/*.md`) from results on TRAIN tasks only. The frozen library is then
scored on TEST tasks. The research question: how much of the frontier-vs-small-model gap does a
frontier-written skill library close, and at what cost.

The pickup-only procedure below documents the earlier pilot.

## State on 2026-12-02 (Home Windows PC, RTX 3090 24 GB)

Verified:
- Native Windows runtime works: Isaac Sim 5.1 starts, one fresh simulator per episode (~3 min start), skills move
  the robot, RoboDojo reports success/score. Smoke: right end-effector raised 5 cm, 1.9 mm error.
- Qwen3.5-9B router works end to end: 11 valid JSON tool calls in one stack_blocks episode, 0.85-3.4 s per decision.
  Score 0 (only motion primitives existed). It sees images correctly.
- 24 unit tests pass (`.venv/Scripts/python -m pytest -q`).

Not yet verified in the real simulator:
- The baseline skills `perception.locate_object`, `grasp.pick_up`, `grasp.pick_up_object` (unit-tested on a fake
  simulator only). The first real probe failed before reset because local assets were incomplete (see below).

Done after this was first written (2026-12-02, ~23:55):
- Full RoboDojo Assets downloaded (15,365 files, 39 GiB), verified against HF metadata (0 problems), linked into
  `C:/AI/robodojo/RoboDojo-f57e163/Assets`, and both local configs point `simulator.source` at that checkout.

Nothing is committed. The repo is a local git repo on `main` with no remote. Ask the user before creating a remote,
pushing, or committing on their behalf.

## Paths on this PC

| What | Path |
|---|---|
| This repo | `C:/Users/tube1/Desktop/Github/robodojo-skill-learning` (venv `.venv`, Python 3.12) |
| Simulator Python (Isaac Sim 5.1) | `C:/Users/tube1/Documents/Codex/robodojo-sim51-env/Scripts/python.exe` |
| RoboDojo source for THIS repo | `C:/AI/robodojo/RoboDojo-f57e163` (official f57e163, XPolicyLab 5d0be14, clean) |
| Full assets (verified, linked) | `C:/AI/datasets/RoboDojo-assets-35ab585/Assets` (HF dataset RoboDojo-Benchmark/RoboDojo, revision 35ab585879d4fa4349b752923c2575ae8e4be599, 2026-11-04) |
| Bridge (RoboDojo RPC server) | `C:/Users/tube1/Desktop/Github/harnesswam-review-comparison/third_party/gpt-as-policy-upstream` |
| Do NOT modify | `C:/Users/tube1/Desktop/Github/harnesswam-review-comparison` (GPT-as-Policy; its `third_party/robodojo-official/Assets` is a 3.1 GB subset used by other experiments) |
| Qwen model files | `C:/AI/models/quantized/Qwen3.5-9B/{Qwen3.5-9B-Q8_0.gguf, mmproj-F16.gguf}` (unsloth conversion, SHA-256 verified) |
| llama.cpp | `C:/AI/tools/llama.cpp/b10675/llama-server.exe` |

## Assets (DONE; steps kept for reference or a new machine)

1. Wait for `tools/download_assets.py` to finish (log `runs/assets_download.log`, ends with `DOWNLOADED ...` and `exit=0`).
2. Verify every file: `.venv/Scripts/python tools/verify_assets.py --root C:/AI/datasets/RoboDojo-assets-35ab585`
   (must print `"problems": 0` and exit 0; it fails closed).
3. Link the assets into the source: `cmd /c mklink /J C:\AI\robodojo\RoboDojo-f57e163\Assets C:\AI\datasets\RoboDojo-assets-35ab585\Assets`
4. In `config/native-qwen9b.local.yaml`, set `backend.simulator.source: C:/AI/robodojo/RoboDojo-f57e163`
   (done in `native-qwen9b.local.yaml` and `native-smoke.local.yaml`).

Why this revision: it is the last asset state before RoboDojo's 2026-12-01 "Verified" release, which changed
objects, metadata and eval layouts together with new code. Our code pin f57e163 (2026-10-21) matches 11-04 assets.
The assets stay on the C: SSD while experiments run (simulator start reads them every episode); the user wants them
moved to the D: HDD when the experiment is idle (then repoint the junction).

## Start the router model

```
cd C:/AI/models/quantized/Qwen3.5-9B
C:/AI/tools/llama.cpp/b10675/llama-server.exe -m Qwen3.5-9B-Q8_0.gguf --mmproj mmproj-F16.gguf --jinja -ngl 99 -c 16384 --host 127.0.0.1 --port 18090 --alias qwen3.5-9b
curl http://127.0.0.1:18090/health   # {"status":"ok"}
```

Thinking is disabled per request (`chat_template_kwargs: {enable_thinking: false}` in the config).

## How to run things

- One episode with the configured router: `.venv/Scripts/rsl episode --config config/native-qwen9b.local.yaml --task general_pickup --layout 0 --corpus robodojo-seed0 --out runs/x`
- Debug a skill in one real episode (REPL-like, no router): write a script that uses `robot`, `skills`, `out`, `save(tag)`;
  then `.venv/Scripts/python tools/skill_session.py --config config/native-qwen9b.local.yaml --task general_pickup --layout 0 --script <rgb-proprio-probe.py> --out runs/sessions/name`.
  It saves head/wrist PNGs and `session.json` (skill results, native outcome).
- Ask the router for one decision on a recorded frame: `tools/router_probe.py`.
- Static check of a library against the split: `.venv/Scripts/rsl check --split splits/agentic-v2.yaml --library library`.
- Each output directory must be new (runs refuse to overwrite).

## Robot and skill contract

- Robot API (`src/rsl/native/robot.py`): `robot.instruction`, `robot.remaining_steps`, `robot.images()` (cam_high,
  cam_left_wrist, cam_right_wrist; 480x640 RGB), `robot.png(camera)`, `robot.pose(arm)` (link6 position, wxyz quaternion,
  world frame), `robot.opening(arm)` (0 closed .. 1 open), `robot.move_eef(arm, position, quaternion_wxyz=None,
  gripper_closed=None, ...)` (bounded IK + one 25 Hz step per control; stops early on stalls), `robot.set_gripper`,
  `robot.hold`, `robot.vlm(prompt, png) -> text` (Qwen endpoint for perception skills).
- Every skill: first argument `robot`, returns `{'ok': bool, 'measured': dict, 'why': str}`, refuses BEFORE moving
  when a precondition fails, and `why` tells the router what to change. Skills may import each other by file name.
- An episode ends (EpisodeEnded) as soon as RoboDojo declares success or the step limit is reached.

## Facts already established (use them, do not rediscover)

- World axes: x right, y forward, z up. Read the current arm pose through the robot API.
- Qwen3.5-9B points in 0..1000 normalized coordinates: `{"point_2d": [x, y]}`; on a recorded stack_blocks frame the
  purple cube came out 6 px from its true pixel.
- Top-down grasp that worked in an archived successful Sol stack_blocks episode: link6 quaternion about
  (0.5, -0.5, 0.5, 0.5), fingers closed at link6 z 0.936-0.962 (table + about 0.17), lifted to about 0.99.
- general_pickup: instruction "Pick up the <target> by 10 cm."; success = target lifted 0.10 m; step limit 200 only
  (8 s at 25 Hz), so skills must be efficient. Objects vary (bell, bicycle, bottle, bread, cactus, can, car, ...),
  placed in x [-0.4, 0.4], y [-0.2, 0.05], random yaw up to 20 deg.
- Failure modes of the router with motion-only skills: guessed coordinates below the table, repeated the same failing
  call three times, used the wrong arm, wasted steps on unreachable targets.
- The server warns that camera frames lag physics by one render.
- Tasks with articulated objects crash on Windows (RoboDojo PhysX monitor imports Linux-only fcntl); they are excluded.

## Split and protocol (decided; see splits/agentic-v2.md and .csv)

- train 24 (two groups of 12, five layouts per task in mixed five-task batches),
  test 10, diagnostic 2 (hang_mugs, fold_clothes; scored separately), excluded 6.
- Use robodojo-seed0 throughout. Practice on train layouts 0-4 and validate on 5-9. Test and diagnostics
  use held-out tasks with 10 pre-fixed cases per task, identical for all three libraries.
- Use head and wrist RGB, measured robot state, and fixed camera intrinsics and mounting transforms. Camera calibration is an installation-time input shared across conditions. Use it to compute rays from pixels. A single RGB pixel requires an explicit plane or additional observation to infer distance. Exclude simulator depth, masks, object poses, per-scene geometry and privileged run-time camera state.
- The frozen pickup baseline also used joint state, end-effector poses and gripper opening inside skills, plus fixed camera geometry and table height. Report these inputs explicitly.
  Skills and skill writers must not use simulator object poses, layout JSON files, evaluator state or held-out trajectories. The 2026-12-03 meeting permits evaluation scores/status for harness learning methods and training code; document any use when interpreting an evaluation score.
  `rsl check` rejects any library file that names a test or diagnostic task.

## Historical pickup procedure

The single-task pickup audit and release rule belong to the previous pilot. Its snapshots are excluded from the 0-, 12- and 24-task comparison.

### Previous pickup-only pilot steps

1. Start the Qwen server (assets are already done).
2. Probe: `tools/skill_session.py` with a fresh RGB/proprioception probe on general_pickup seed0 layouts 0-4.
   Look at the saved PNGs. Check: does `locate_object` land on the object (check by comparing the reported pixel to the visible target), does the arm reach the top-down approach pose within the 200-step budget, does
   the gripper close on the object (opening above 0.02), does RoboDojo report success.
3. Fix the skills from what you see: grasp height per object size, approach speed, arm choice, re-locating with a
   wrist camera, refusal messages the router can act on. Keep skills general; never special-case object names.
4. Run full episodes with the Qwen router (`rsl episode`), seed0 practice layouts 0-4. The router should only need
   `grasp.pick_up_object(name=...)` for this task; tighten `library/harness/ROUTER.md` if it does not.
5. When it works reliably on the practice layouts, measure on robodojo-seed0 validation layouts 5-9, then copy `library/` to a frozen baseline
   (e.g. `runs/pickup-rgb-no-calibration/library`, record `rsl.library.version`) and report success rate and step use.
6. After freezing pickup, visit the remaining train tasks in order. The native learning config starts from
   `runs/pickup-rgb-no-calibration/library`. Before practicing each task, compare its current and pickup-only libraries
   on seed-0 layouts 10-14. Keep those results out of the review packet. Stack-block experience informed
   the initial grasp and is excluded from clean first-exposure aggregates. Practice the new task on
   layouts 0-2 and compare proposals on layouts 5-9 of seen tasks. Save libraries after tasks 10 and 24.
7. Each turn the native Qwen router replies with one fenced Python program that calls the listed skills
   (`rsl.native.cell.run_program`: checked before anything moves, at most 30 skill calls, no imports beyond
   math/json/re, no `while`). The program's calls, printed lines and any error come back next turn, so Qwen
   can send a corrected program. Compare router texts with `tools/router_code_probe.py` before spending
   simulator time. Only train reviewers change the persistent shared library.
8. At final evaluation, compare frozen pickup and final libraries on identical held-out cases. Keep
   diagnostics separate. Do not seed the library with public solutions to held-out RoboDojo tasks.

### Historical pickup comparison

Score the clean seed in `library` into a fresh before run before developing it. Freeze the before run's copy.
It already provides object localization and a top-down grasp. The contrast measures the effect of
refining these skills. Use local Qwen Q8_0 in both arms, with the same router, asset revision, seed 0,
layout order, and 200-step limit. Score training layouts 0-4 and disjoint train validation layouts
5-9 separately. The before control always completes all ten, regardless of practice score.
A frozen candidate's existing matched episodes can be reused. Keep validation trajectories out of skill development.
Report percentage-point change, paired gains and losses, and request counts. Compare step efficiency
on layouts where both versions succeed. These ten layouts measure pickup performance on this split.

```powershell
.venv/Scripts/python tools/score_pickup.py --candidate library --run runs/pickup_rgb_no_calibration_before --config config/native-qwen9b.local.yaml --all-layouts
.venv/Scripts/python tools/compare_pickup_skills.py --before runs/pickup_rgb_no_calibration_before --after <frozen-candidate-run> --out <new-comparison.json>
```

For a candidate with only practice data, pass `--panel practice`. Report it as a development result.
The comparison checks both library versions, model identity, config digest and native episode records.

### Historical pickup baseline release rule

Keep all five originally scheduled layouts in each panel. Release requires at least four native wins
in practice and four in disjoint train validation, with each win verified within the 200-step limit.
A layout rejected by the native stability check on two fresh starts before any policy action remains
unscorable. Record both the observed rate among scorable layouts and the conservative lower bound
of native wins divided by five. Keep the original layout and both reset receipts. Four documented
wins with one such invalid reset give an observed 4/4 and a scheduled-panel lower bound of 4/5.
This rule was recorded after the preceding candidates and before any scored validation episode of the local-surface candidate.
The validation panel has been used for candidate selection. Only the untouched task split can
measure new-task transfer.

Use `tools/freeze_pickup_baseline.py <completed-run> --check-only` to audit a candidate. Omit
`--check-only` to publish a qualifying verified snapshot at `runs/pickup-rgb-no-calibration/library`.
The verifier checks the original model and configuration, both complete scheduled panels, native
episode/reset identities and library version; the destination must be new.

## Native experiment metadata

Each new episode writes experiment_metadata.json with its task, evaluation seed, layout, library version, UTC timestamps, total and phase times, camera, router settings, and model-request counts. The HTTP counters include router retries and vision calls. Token totals cover only responses that returned usage. router.jsonl records ordered router decisions, arguments, skill results, timings and control steps. Its executed_skills field records registered skill dispatches, including calls actually reached inside a conditional cell. Internal Python helper functions are outside this count.

Native task batches and pickup scoring also write metadata/task-metadata.json and metadata/episode-metadata.jsonl. To regenerate the cross-run archive, use the following command with a local output directory.

```powershell
.venv/Scripts/python tools/export_task_metadata.py --runs runs --out runs/experiment-metadata
```

Task totals are separated by run, stage, seed, library and available model identity. They include success, control steps, wall time, router decisions, HTTP requests, selected tools and executed skills. An invalid reset is a separate unscored attempt. Historical counts come from the native receipt, scored campaign summary and router trace. Null means the earlier instrumentation did not record the field. Coverage counts accompany partial totals. Vision HTTP time is part of skill time and must not be added to it. Keep evaluation metadata outside the library and skill-review inputs.
