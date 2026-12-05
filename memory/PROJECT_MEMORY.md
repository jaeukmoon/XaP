# Project memory (repo-local)

This file travels with the repo so any machine (home, company) and any agent (Claude, Codex) can resume.
Rule: whenever the project changes (decision, result, protocol, environment), add a dated entry at the TOP
of "Log", newest first, and name the machine. Keep entries short and factual. No secrets, no company-confidential
content. `HANDOFF.md` holds procedures; this file holds what happened and what was decided.

## Standing facts

- Goal: a small open VLM router (Qwen3.5-9B) picks shared Python skills on RoboDojo; frontier models (Sol, Astra,
  Opus) refine `library/skills` and `library/harness` from train results only; frozen libraries are scored on
  held-out tasks.
- Primary experiment: compare libraries frozen after 0, 12 and 24 train tasks (0 / 60 / 120 practice episodes) on
  10 test tasks x 10 seed-0 layouts. Split and protocol: `splits/agentic-v2.md`, schedule
  `splits/agentic-v2-practice-batches.csv`, config example `config/task-count-comparison.example.yaml`.
  It starts only on an explicit request.
- Runtime is NOT AMP. `NativeBackend` drives the GPT-as-Policy RoboDojo bridge
  (`hybrid_rollout.robodojo.robodojo_server.server`, repo jaeukmoon/GPT-as-Policy, branch
  harnesswam-review-comparison, `third_party/gpt-as-policy-upstream`), one fresh Isaac Sim 5.1 process per episode.
  Skills use this repo's Robot API (`src/rsl/native/robot.py`: world frame, link6 pose, bounded IK step per control).
- AMP relation: `AmpBackend` only shells out to `amp eval robodojo --workspace <library>`. Our skills do not run in
  AMP's kernel (AMP exposes `ep`/`rh`, Pose7 in the robot root frame, waypoint chunks), and AMP practice notebooks
  (`fewshot_best5/<task>`) do not run on our Robot API. Reuse in either direction needs a port or an adapter
  that implements one API on top of the other. AMP's RoboDojo pin is 09bd5f5; ours is f57e163.
- Requirements to run on another machine: Isaac Sim 5.1 env with RoboDojo deps; RoboDojo source at f57e163 with
  XPolicyLab 5d0be14; Assets from HF dataset RoboDojo-Benchmark/RoboDojo revision
  35ab585879d4fa4349b752923c2575ae8e4be599 (`tools/download_assets.py`, `tools/verify_assets.py`); the bridge
  checkout above; an OpenAI-compatible Qwen3.5-9B endpoint with image input; a reviewer CLI (codex or claude).
  Linux: drop `graphics_api: d3d12` (Windows only); articulated tasks need no PhysX monitor patch there.
- Git-ignored, so not in the repo: `runs/` (except the frozen `runs/baseline-v1`), `logs/`, `config/*.local.yaml`,
  `*.bak`, `.venv/`.

## Log (newest first)

### 2026-12-05 21:10 KST, Home Windows DESKTOP-IJSE4FQ

**Five-task practice run stopped by the user; it continues on the company machine.**

- Stopped at 21:08 KST during general_pickup round 1's selection: the seed library scored 3/5 (score 3.0)
  on layout group 1, layouts 0-4; Opus's round-1 proposal 3/4 (score 3.0) with layout 4 cut off mid-episode
  (it would be set aside and rerun on resume). Before practice on the test group (layout group 2, layouts
  0-9): 1 success in 8 valid episodes. Nothing judged or adopted yet; no other task started.
- Ended: the launcher, the run, the simulator and the Qwen server. The lock file was removed and the stop
  is marked in `five_tasks_1.log`. The home run directory
  `D:/RoboDojoExperiments/step_router_runs/practice/five_tasks_1` is kept and can still be resumed here
  with `resume_five_tasks_1.cmd`.
- For the company machine: the code is on branch `step-router-outside-skills` of
  github.com/jaeukmoon/XaP (resume support a24d26a and later). Copy `config/practice.example.yaml` to
  `config/practice.local.yaml` and set the simulator paths, the router endpoint and the reviewer command
  for that machine; run `rsl practice --config config/practice.local.yaml`, then `--resume` after any stop.
  The home run directory is not on the company machine, so a company run starts fresh. The simulator
  needs the IsaacLab and cuRobo submodules of the RoboDojo checkout installed into its venv.
- On ending the processes, a PowerShell filter on command lines also matched several of this session's
  own stale Git Bash tool shells and ended them; no other program was affected.

### 2026-12-05 20:40 KST, Home Windows DESKTOP-IJSE4FQ

**Run stopped at the Opus usage limit; a bug had thrown away round 1's proposal unjudged. Fixed, resumed.**

- State found at 20:29: the run had stopped at 18:56 with exit code 2 in general_pickup round 3 ("You've
  hit your 5-hour limit, resets 8pm"). general_pickup before practice on the test group: 1 success in 8
  valid episodes (2 of the 10 layouts had no episode), score sum 1.0.
- Bug: the headless Claude Code reviewer runs the user's hooks, which write `.claude/eval-events` and
  `.claude/verify` records into its working directory, the proposal. The static check rejected both
  proposals for "file outside the library parts", so round 1 was never run on the selection group although
  Opus had changed five files and reported five successful simulator tries on layouts 0-4; and round 2,
  where Opus hit the limit and changed nothing, passed as "changed" and was counted as a round.
- Fix (commit a24d26a): after a review, every top-level entry of the proposal that is not harness, skills
  or tasks is moved to `proposal_<reviewer>/outside_library/`; a proposal without a library change is not
  a finished review. Tests 67 passed, 1 skipped.
- Run state repaired without deleting: `ledger.jsonl` renamed `ledger.before_recheck.jsonl`, rounds 2 and
  3 renamed `r2.superseded_*`, `r3.superseded_*` (their practice ran with a library that may now be
  replaced). Round 1's finished review is judged again on resume. Resumed 20:31 through the launcher; the
  selection batch of the seed library started (`gate/9d421a115cf7`).
- Lesson for per-task practice with a Claude Code reviewer: the reviewer and this assistant share one
  5-hour usage limit; a review with 8 simulator tries used most of one window.

### 2026-12-05 17:40 KST, Home Windows DESKTOP-IJSE4FQ

**The practice run can be interrupted and continued (user request: the usage limit is nearly spent).**

- `rsl practice --resume` (commit 77e775c): a finished task (`summary.json`), a finished batch
  (`results.json`) and a finished episode (`episode.json`) are read back; an unfinished episode folder or
  review is renamed `*.interrupted_<time>` and done again; adopting an accepted library is safe to repeat.
  A reviewer that exits with an error, runs into its time limit or changes nothing raises
  `ReviewerUnavailable`: the run stops with exit code 2 and the round is not counted, so a spent Opus
  usage limit costs nothing but waiting. Tests: 67 passed, 1 skipped.
- To continue the run, start `D:/RoboDojoExperiments/step_router_runs/practice/resume_five_tasks_1.cmd`
  (double click, or from a shell). It refuses a second copy through a lock file, starts the Qwen server
  when port 18090 does not answer, and appends to `five_tasks_1.log`; the last log line says with which
  exit code it stopped (0 all tasks done, 1 a task crashed, 2 waiting for the reviewer).
- The first start (old code, about 17:10) was stopped after 3 finished test episodes of general_pickup;
  the run was started again at 17:36 through the launcher, detached from the Claude session. The start
  time of 17:25 in the entry below was a guess; the log has the real times.
- Shell trouble on this PC today, cause unknown: Git Bash commands and PowerShell process listing hung for
  minutes several times while a simulator was starting, while the file tools reached the same files at
  once. Stopping a background shell task did not stop its Python children; they were ended by process id.

### 2026-12-05 17:25 KST, Home Windows DESKTOP-IJSE4FQ

**Simulator restored; five-task practice run started (user approved the download and the plan).**

- Recovery: `git submodule update --init --depth 1 third_party/IsaacLab third_party/curobo` in
  `C:/AI/robodojo/RoboDojo-f57e163` (IsaacLab afca7b09 = version 0.54.3, cuRobo d17b54ce), then
  `pip install --no-deps --no-build-isolation -e` of `third_party/IsaacLab/source/isaaclab` and
  `third_party/curobo` into `Documents/Codex/robodojo-sim51-env`. cuRobo needs no compiler: its CUDA
  kernels are compiled at run time unless `CUROBO_USE_PYBIND=1`. The simulator venv now depends on the
  benchmark checkout under `C:/AI/robodojo`, no longer on a dated Codex workspace folder.
- Check: one general_pickup episode on layout group 2, layout 0, ran as a valid scored attempt (200 steps,
  score 0, 224 s including first-run kernel compilation).
- Run started 17:25 KST in the background: `rsl practice --config config/practice.local.yaml`, run
  directory `runs/practice/five_tasks_1` (= `D:/RoboDojoExperiments/step_router_runs/practice/five_tasks_1`),
  log `D:/RoboDojoExperiments/step_router_runs/practice/five_tasks_1.log`. Order: general_pickup,
  stack_blocks, put_bottles_into_dustbin, build_tower, cover_blocks. Per task: `summary.json` (before and
  after on the test group), `ledger.jsonl` (one line per round), `rounds/rN/verdict.json`; a crashed task
  leaves `<task>.error.txt` in the run directory. The run cannot resume inside a task.

### 2026-12-05 17:10 KST, Home Windows DESKTOP-IJSE4FQ

**User decision: practise the same task, test on other layouts of it. Per-task practice loop added. Simulator cannot start.**

- User decision: the test is no longer a task that was never practised. Each task is practised and then
  tested on layouts of the same task it has not seen, with the layout group (seed) as the difference, as
  in AMP1's few-shot protocol and in the Google harness study. This replaces the rule that test-split tasks
  (dustbin among them) are evaluation only. First trial asked for: five tasks, Opus writes the skills.
- AMP1's protocol, read from the paper: practice on seed 0, the best of five practice runs chosen on
  seed 1, results reported on seed 2. All three layout groups are on this PC for every task
  (`Assets/Eval_Layout/RoboDojo/arx_x5/{0,1,2}`, 2690 files each). The harness study's training seeds of
  100 and above are not published layout files.
- Code (branch step-router-outside-skills): `rsl practice --config CFG [--task T]`, function
  `practice` in `src/rsl/loop.py`. Per task, own run directory and own library: seed library scored on
  the test group (before); each round the router practises on new layouts of the learn group, the
  reviewer proposes, the proposal is kept only if strictly better on the gate group (more successes, or
  as many with a higher summed score, counted on common layouts); final library scored on the same test
  layouts (after; skipped when nothing was accepted). A round is skipped when practice succeeds on every
  layout. A proposal the router cannot load is rejected before any simulation. One task's crash does not
  stop the others. `tools/try_skill.py` follows the practice config (task list, learn group).
  `config/practice.example.yaml` holds the reviewer instructions with `{task}`, `{round_dir}`,
  `{first_layout}`, `{last_layout}` fields.
- Other changes: a layout whose simulator does not start twice is written to `invalid_layouts.json` and
  left out instead of stopping the batch; the old gate refuses a comparison with unequal episode counts.
  Tests: 66 passed, 1 skipped.
- Proposed plan, not yet confirmed by the user: one task per RoboDojo capability dimension
  (general_pickup, stack_blocks, put_bottles_into_dustbin, build_tower, cover_blocks), 3 rounds, 5 practice
  and 5 gate layouts, 10 test layouts, Qwen3.5-9B routes at practice and test, Opus reviews with up to 8
  simulator tries per round. At most about 79 episodes per task; pickup episodes take about 150 s and
  dustbin about 390 s, so roughly one to one and a half days in total.
- BLOCKER, this PC: no simulator episode can start. The simulator venv
  (`Documents/Codex/robodojo-sim51-env`) has editable installs of IsaacLab 0.54.3 and cuRobo that point
  into `Documents/Codex/2026-09-30/new-chat/outputs/RoboDojo-runtime/third_party/`, and that folder no
  longer exists. It disappeared on 2026-12-04 between about 19:56 and 19:59 KST (last successful episode
  started about 19:56; C drive free space rose by about 110 GB in the same minutes). This session did not
  delete it (checked in its transcript); it is not in the Recycle Bin nor under D:. The submodule folders
  of `C:/AI/robodojo/RoboDojo-f57e163/third_party` are empty; its pins are IsaacLab afca7b09 and cuRobo
  d17b54ce (forks yuechen0614/IsaacLab and yuechen0614/curobo). The other IsaacLab copy on this PC
  (`Documents/Codex/isaac-study`) is version 0.44.9 and does not fit. Recovery needs a download and a
  reinstall into the simulator venv, which waits for the user's approval.
- Also seen: the git global identity file (`~/.gitconfig`) is missing on this PC since today; commits here
  pass the earlier author identity for the one command.

### 2026-12-05 16:30 KST, Home Windows DESKTOP-IJSE4FQ

**User direction and a gap in the Google harness study: no task that was never practised is tested.**

- User statement: the direction this project should take is the Google harness study (arXiv 2611.34778).
- Keyword search over the whole HTML text, appendices included: no evaluation on a held-out task. Every
  reported test is on unseen layouts or seeds, or under visual, position or instruction shifts, of a task
  whose code was written for it and usually evolved on its own training episodes; the trained policies are
  the benchmark's own fine-tunes.
- Nearest evidence inside the study: code written with zero rollouts on the task (round 0) scores 50.3
  against 88.9 and 91.7 after gated evolution rounds; on 10 RoboDojo tasks unevolved code scores 27.0
  (Flash), 23.7 (Sonnet), 36.5 (Opus). Helper functions and lessons from other tasks of the same
  benchmark lift round-0 code by 7.3 points (43.5 -> 50.8, 143 cells). A shared tool bank evolved for
  four rounds matches eight rounds of per-task code evolution. In all of these a frontier model still
  writes the code of the tested task.
- Consequence: this project's test (a task never practised, a 9B router, a shared library) is outside
  what the study measures. Open choice for the user: adopt the study's protocol (practise each test task
  on training layouts, test on unseen layouts) or keep the held-out-task test as this project's own
  question.

### 2026-12-05 16:10 KST, Home Windows DESKTOP-IJSE4FQ

**Correction: AMP1 against the Google harness study on RoboDojo, matched setting.**

Both read from arXiv HTML (AMP1 2611.09892 latest version, harness study 2611.34778 v1).

- Neither headline number is zero-shot. Both practise each task on its own layouts and test on unseen
  layouts of the same task, all 42 tasks, RGB only.
  - AMP1 with memory (Opus 5.5, high reasoning, no trained manipulation policy): 26.4% without practice,
    84.1% after per-task practice, 57.6% after one episode of each task with a shared memory. Practice on
    seed 0, run five times per task, best run chosen on seed 1, reported on seed 2. The model reasons and
    commands the arm in every test episode; the simulation is paused while it reasons.
  - Harness study: code evolved on 5 to 20 training layouts per task (seeds 100 and above), tested on
    seed 0 layouts 0-19. Best rows: WALL-OSS-1.0-lite 35.0 alone -> 57.0 with frozen code and no model
    call -> 62.2 with failure-triggered rescue; Awomo-0.5I 29.6 -> 45.1 -> 51.4 -> 53.2.
- So in the matched setting AMP1 is higher (84.1 against 62.2) and it uses no trained manipulation policy.
  This corrects the interpretation of the 15:50 entry: "no trained policy" is not by itself why this
  project fails. The study's "direct gripper poses fail" arm (0.7-3.3% on three RoboDojo tasks) is a model
  reading poses off the image, not an agent that writes code, calibrates, checks and retries.
- What AMP1's 84.1 costs and what differs from this project: a frontier model thinking at every turn of
  every test episode with the clock stopped; memory written for the same task that is tested. This
  project tests a task that was never practised (dustbin) with a 9B router and skills learned on one other
  task. The nearest published numbers are AMP1's cross-task pass (57.6, Opus itself) and Opus memory read
  by a cheaper model on practised tasks (Qwen3.8-Flash-Next 19.3 -> 45.4). No paper reports this
  project's setting.
- Not read: AMP1's practice budget per task; whether the harness study pauses RoboDojo during model calls.

### 2026-12-05 15:50 KST, Home Windows DESKTOP-IJSE4FQ

**Dustbin comparison finished; reading of the Google harness study (arXiv 2611.34778).**

- Dustbin (test task, evaluation only), Qwen3.5-9B, plan-first routing, seed 0, final counts. Before
  learning: 0/4 valid episodes (layouts 0, 2, 3, 4; layout 1 was lost three times to simulator start-up
  hangs), one successful pick, no successful put. After the Opus pickup learning: 0/5, no successful pick.
  This replaces the 0/3 against 0/3 of the entry below. The plan and the skill composition were right in
  every episode; the failures are arm reach, locating the dustbin while holding a bottle, and unstable
  grasps. The pickup learning did not transfer and made picking on dustbin no better.
- Paper read on the user's request: "Toward Agentic Robotics: A Large-Scale Study of Harness Design for
  Robot-Use Agents", arXiv 2611.34778, code google-research/x-as-policies. Read from the abstract and
  the HTML body text; appendices and figures not read. What matters for this project:
  - A language model that sets gripper poses directly fails, also the strongest one with high reasoning
    effort. On two-arm RoboDojo direct gripper poses fail across language models and calling a trained
    manipulation policy (pi0.5) restores execution.
  - 15 frozen trained policies are used as tools: six pi0.5 fine-tunes, three MME-VLA variants, pi0,
    RLDX-1, Xiaomi-Robotics-1, DM0.5, WALL-OSS-1.0-lite and the world action model Awomo-0.5I.
  - RoboDojo rows of the results table (42 tasks; numbers read from flattened table text, so the column
    meaning is my inference): pi0.5 alone 9.6 -> 28.1 with the best harness; DM0.5 19.6 -> 31.1;
    Awomo-0.5I 29.6 (official leaderboard) -> 53.2 with a pool of three language models and run-time
    rescue; WALL-OSS-1.0-lite 35.0 -> 62.2.
  - RoboDojo is RGB-only in the paper as well. Perception there comes from Grounding DINO, SAM 2 and
    CoTracker3, and metric depth from Depth Anything V2 calibrated against known robot and table
    geometry. Evolution uses training seeds 100 and above and tests on seed 0.
  - A revision is accepted only when training success rises without major regressions; without that
    check unverified edits lowered test accuracy on RoboDojo. About four evolution rounds.
- My interpretation, not measured here: this project has no trained manipulation policy, so the language
  models and their code decide every hand position, which is the setting the paper reports as failing.
  It matches what the dustbin and pickup records show (right plans, failed reach and grasp).
- Not decided by the user: whether to add a trained manipulation policy as a tool. Still open from the
  entry below: the gate accepts no-gain proposals, four gate episodes cannot show a gain, no inner trace
  of a skill call that never returns, start-up hangs.

### 2026-12-04 19:35 KST, Home Windows DESKTOP-IJSE4FQ

**Plan-first routing, pre-provided skills, Opus learning with simulator tries (branch step-router-outside-skills).**

Work folder `C:/Users/tube1/Desktop/Github/robodojo-step-router` (git worktree, branch from main 4753fa0),
kept apart from the Sol campaign's uncommitted files on `sol-simulator-pickup-learning`. Its `runs/` is a
junction to `D:/RoboDojoExperiments/step_router_runs`: the C drive ran out of space (0 MB free) at about
19:20 and several episodes before that failed with MemoryError, closed RPC or a start-up hang. A dustbin
episode writes about 0.9 GB under `native/`.

- User decisions: bring in the pre-provided skills of GaP (MORSL) and PyRUA-Lean rewritten for camera-only
  sensing, general tools only, no per-task programs; tool-count limit lifted; the router divides the task
  into steps first and the skills of a step are chosen when that step comes; skill results and their
  advice text may be fed back, grader information may not.
- Runtime (`src/rsl/native/plan.py`, `program.py`): first reply is a numbered plan without code; the
  runtime names one step per turn, ticks it by the result of its own skills, gives a step three tries
  (a `REPEAT:` step ends after two misses in a row), ends the episode when the list is done. Programs
  can no longer call done or give_up. At most four skill calls per program. A reply cut off at the token
  limit is retried with a request for a short one and a repeat penalty. A test checks that nothing from
  the success check reaches the router. After the router stops, the robot holds still to the deadline so
  the native score is valid. A gripper keeps its last command (before, an arm that was not being moved
  was commanded to its measured opening, which stops squeezing a held object).
- `seeds/provided-skills` (11 router tools): `measure.locate`, `manipulate.pick_up` (jaws turned across
  the long side, from two ends pointed at by the vision model), `place_on`, `put_in`, `home`,
  `check.holding`, `check.placed`, plus the four basic tools. 14 of the 33 public GaP skills were
  rewritten, 19 could not be (point clouds, cables, feature mating); no general handover exists in either
  source. Mapping: `docs/outside_skills_port.md`.
- Fake-table probe, one step per turn before the plan was added: 38/40 and 33/40 against 36/40 for
  whole-task programs on the first split. The probe has only short tasks and cannot rank turn schemes.
- Dustbin (test task, evaluation only), Qwen3.5-9B, seed 0, 700 steps, no learning, layouts 2-4:
  0/3 success, score 0, all valid attempts (10-12 skill calls each), no cut-off reply. Plans were right
  (one step per bottle, pick_up then put_in). One successful pick in three episodes, no successful put.
  Failures: arm cannot reach above the bottle or a view of it; dustbin not located while holding.
- Pickup, same seed, no learning: 2/5 before practice (layouts 10-14) and 1/5 practice (0-4). The
  task-naive seed had scored 0/10 on 2026-12-03.
- Opus learning round (`runs/provided_skills/pickup_round_1`), with `tools/try_skill.py` (a fixed program
  in the simulator, at most 8 tries per review; started through subprocess with the prompt on stdin, the
  headless session may run that one command). Opus used all 8 tries and rewrote `pick_up` (wrist re-aim
  while hovering, grasp 0.03 m lower, two jaw directions, arm home after a failure, pull-in lift). Its
  tries: success on layouts 0, 1 (earlier version) and 4; the final version failed on layout 1.
  Gate, layouts 6-9 (5 invalid): 0/4 before, 0/4 after, accepted as 0 vs 0. After the change every gate
  episode spent all 200 steps inside one pick_up call, so the record shows nothing of what happened.
- Dustbin after the pickup learning, layouts 0, 1, 3: 0/3, score 0, no successful pick. Layout 3 is the
  only one scored on both sides so far (one pick before, none after). The other episodes were lost to
  the full disk and are being rerun.
- Open: the gate accepts no-gain proposals; four gate episodes cannot show a gain; a skill call that
  never returns leaves no inner trace; simulator start-up hangs recur in clusters, cause unknown.

### 2026-12-04 00:40 KST, Home Windows DESKTOP-IJSE4FQ

**First learning round on general_pickup (Qwen router, Opus reviewer): success stayed 0; grasps appeared.**

- Remote named by the user: https://github.com/jaeukmoon/XaP (public), branch main.
- Run `runs/agentic-v2/first_task_round_1`. Zero-shot seed: before practice 0/5, practice 0/5, score 0.
  Qwen copied "z + 0.10" from the style example and closed the gripper in the air every time.
- Opus proposal (static check passed, 6 tools, 3849 harness characters): `skills/manipulate.py`
  `pick_up(target, lift_m)` (locate, open, hover, descend, close, check opening, lift, one retry), task
  profile exposing only pick_up, example and rules updated, LESSONS.md.
- Gate, layouts 6-9 (layout 5 is invalid: scene unstable at reset every time, left out for both):
  before 0/4, after 0/4, score 0 on both. After the change 3 of 4 episodes grasped and lifted the object
  0.088 to 0.093 m; the task needs 0.10 m. The skill accepts a move that stops within 0.015 m, so the lift
  ends short. The gate would have accepted this proposal (0 vs 0, no gain required).
- My check of a one-line lift fix (lift 0.02 m higher, 5 mm tolerance; `gate_run4/lift_fix_check`): 0 of 2,
  one more lost to a start-up hang. On the same layout the same skill grasped in one run and closed on
  nothing twice in the next; reach above the object also failed where it had worked. Grasping is not
  repeatable yet, so the lift height is not the only cause. Not confirmed as a fix.
- The reviewer could not run the simulator and said so; it tested on a fake robot only.
- Infrastructure: the learn command stopped at the gate on layout 5; the gate was finished with a resume
  script. `NativeBackend.run` now retries a reset that is unstable and a start-up hang once, records a
  layout that is unstable twice in `invalid_layouts.json` and leaves it out. The simulator hung at start
  (viewport window extension) four times this night in clusters; cause unknown. `rsl learn` cannot resume.
- Videos of layout 6 before and after, and layout 9 after: `results/first_task_round_1/`.

### 2026-12-03 22:05 KST, Home Windows DESKTOP-IJSE4FQ

**Seed arm tools now work on the grasp point between the fingers (user request); first learning round started.**

- `robot_io.arm_state` reports and `move_arm` moves the point 0.15 m ahead of the wrist link along the
  gripper's forward axis; `move_arm(..., pointing="down" | "forward")` turns the gripper (wrist quaternions
  [0.5, -0.5, 0.5, 0.5] and [0.707, 0, 0, 0.707], the latter is the start pose). Commit 184d331.
- Where 0.15 m comes from: marks every 2 cm along the wrist's forward axis were projected into a saved head
  frame of the start pose with the fixed calibration; the open fingertips sit at the 0.16 m mark. This is
  self-observation of the robot, not task experience. Uncertainty about 1 cm.
- Check: a scripted program on the seed tools only (locate, move above pointing down, move down, close,
  lift) succeeded on general_pickup layout 0: native success, score 1.0, 104 of 200 steps. The descent
  stopped 8 mm short on the table and reported not-reached, yet the grasp held (opening 0.353).
- One learning round started 22:05: `config/first-task-round.local.yaml`, sequential, iterations 1, task
  general_pickup, router Qwen3.5-9B, reviewer Opus through the claude CLI (full path to `claude.cmd`;
  the bare name is not found by subprocess on Windows), run dir `runs/agentic-v2/first_task_round_1`.
  Episodes: 5 before practice (layouts 10-14), 5 practice (0-4), then 5 + 5 on layouts 5-9 for the
  library before and after the reviewer's change.

### 2026-12-03 21:50 KST, Home Windows DESKTOP-IJSE4FQ

**Task-naive seed composed with five router tools; size limits added; zero-shot settings compared.**

- User decisions: do not keep many skills; a limit that rejects an over-size library, like the memory index;
  no extra models (VRAM), plain skills only. Which tool to merge or retire is the reviewer's judgement;
  the static check only enforces the limit (`rsl.library.MAX_ROUTER_TOOLS = 10`, `MAX_HARNESS_CHARS = 6000`).
  Retired code stays in the run directory snapshots. The reviewer prompt now states this.
- Seed tools seen by the router: `measure.locate(target)`, `robot_io.arm_state`, `move_arm`, `set_gripper`,
  `inspect_view`. Building blocks are hidden by a leading underscore (`_pixel_ray`, `_world_to_pixel`,
  `_triangulate`, `_wrist_view_pose`, `_point_at`); other skills may call them. `locate` first uses the
  wrist cameras as they are (no steps) and moves an arm to look only when neither sees the target.
- general_pickup has a 200-step budget: an arm move costs 15-80 steps, so looking by moving is expensive.
  Scripted check (layout 0): five objects located in 23 steps total, four without moving. Still views can be
  1-3 cm off (scissors measured 2.6 cm below the table); the hover view agreed within 4 mm.
- Router text (ships as `harness/ROUTER.md` = `tools/code_probe_world/router_texts/whole_task.md`, plus a
  per-library `ROUTER_EXAMPLE.md`). Fake-table probe, three turns allowed, Qwen3.5-9B Q8:
  practice 38/40, second 37/40, untouched split 33/40 (first try 37, 28, 29). No-guidance text on the
  untouched split under the same runtime: 30/40 (first try 22). So most of the gain over the first
  measurement (20/40) comes from the runtime, and the rules mainly raise the first-try rate.
  Variants that lost: object-role planning rules 61/80; a style example with made-up tool names 14 and 13
  of 40 (Qwen copies the names); thinking mode 5-10 of 40 at 40 s per reply.
- The probe is coarse: five cases share one wording, so a whole family flips together; 3-4 points of 40
  are not a difference. One real effect found this way: an abstract rule "never assign to a tool name" is
  not followed (10 programs rejected), a generated list of the actual names is (2). `prompt_parts` now
  appends that list, so the rule follows the library.
- Zero-shot simulator comparison, Qwen, general_pickup layouts 0-1, six episodes
  (`runs/zero_shot_settings`): original five tools 0/2, never moved, only asked the vision model;
  nine separate measuring tools 0/2, no position measured, the arm copied from the example could not
  reach; five tools with `locate` 0/2, position measured in both, wrist brought above the object once.
  No setting grasps: the measured hand position is the wrist link and nothing tells the router the finger
  length or a downward orientation. That is left for skill learning on the first task.
- Final seed with the runtime fixes, same two layouts (`runs/zero_shot_settings/final`): 0/2 success; in both
  Qwen located the object, chose the nearer arm, brought the wrist 0.10 m above it and closed the gripper on
  nothing; once it then called done("picked up ..."). Its own success report is not evidence.
- Failure patterns seen, for the reviewers: Qwen copies argument values from the example (`arm="left"`);
  an arm left in front of the head camera hides the target; without memory of its last program it resent
  the same failing program ten times. Runtime answers: `locate` reports `nearest_arm`; a failed program
  that moved nothing is not run again unchanged; a program cut off by the episode end still lists its calls.

### 2026-12-03 21:20 KST, Home Windows DESKTOP-IJSE4FQ

**Camera-only geometry and pointing skills added to the task-naive seed (user: no extra models, plain skills).**

- New in `seeds/task-naive/skills`: `robot_io.point_at(camera, target)` (the same Qwen points on a 0-1000
  scale, then re-reads a 3x enlarged crop), `camera_calibration.world_to_pixel`, `triangulate` (two cameras,
  refuses when the rays pass more than 0.03 m apart) and `wrist_view_pose` (arm pose that aims a wrist camera
  at a point from 0.25 m). Own implementation of standard geometry on the existing calibration model; the
  idea comes from HexaShell and Auriga, no code was copied. Tests: `tests/test_seed_geometry_skills.py`.
- Pointing check on a saved head frame (general_pickup layout 0): 7 of 7 named objects pointed on the object,
  an absent object answered null. The refined point was nearer the object centre than the first answer.
- Simulator check, one scripted episode (`runs/seed_geometry_check/layout0`, general_pickup layout 0, 124 s):
  wrist view poses at elevation 45/60/75 degrees were all reached within 3 mm; the target appeared within
  about 20 px of the wrist image centre; three independent head+wrist triangulations of the baseball agreed
  within 4 mm ([0.2734, 0.0413, 0.788], [0.2750, 0.0380, 0.7906], [0.2752, 0.0375, 0.791]), ray gaps
  0.2 to 5.6 mm. Ground truth was not read (observation rule), so absolute error is unverified.
- The measured end-effector position is the wrist link, not the fingertips: it projects about 90 px below
  where the gripper appears in the head image (same column). Grasp skills must add the finger offset.
- Table height is not part of the current observation protocol, so height has to come from two views.
- Runtime guards added after measuring in the real loop: `done()` is refused before any tool has run and
  ignored inside a program that also called tools; first-turn text is "Nothing has run yet."; router memory
  of earlier turns exists as an option (`memory_turns`) and made no difference (61/80 with and without).

### 2026-12-03 21:10 KST, Home Windows DESKTOP-IJSE4FQ

**Sources for stronger camera-only base tools (user request). Nothing ported yet.**

Read from the public READMEs and prompt/docs files on 2026-12-03; no code was cloned or run, Windows use is
unverified. Both harnesses are Linux and built for frontier models; only their geometry ideas/modules are of
interest here.

- HexaShell (github.com/HexaFuture/HexaShell, Apache-2.0, arXiv 2610.23479): RoboDojo, same robot and cameras.
  14 general calls: motion `goto` (with `dry_run`), `gripper`, `home`, `wait`; perception `look` (grid, crop,
  zoom, marks), `find`, `measure`, `to_world`, `to_pixel`; state `task`, `state`, `things`, `image`, `camera`.
  Its RoboDojo prompt states there is no depth camera: positions come from pictures plus camera models.
  `to_world(cam, pixel, z=plane | pair=second view)`, `to_pixel` to check a point by projecting it back.
  Their ablation (420 RoboDojo episodes, GPT-6-Astra, no skills): full 67.8%, without SAM3 and geometry calls
  but with camera models 63.2%, SAM3 without geometry 41.8%, pictures only 40.2%. So pixel-to-3D through
  calibration is the tool that matters; SAM3 outlines add little. Usable files for us: `hexashell/geometry.py`,
  `hexashell/vision/cameras.py`, `overlay.py`; `find`/`measure` need SAM3 and are out at home.
  Reported advice: read pixels from an enlarged crop (about twice as precise; the grid does not help), measure
  again with a wrist camera hovering about 25 cm above (two views settle to 1-2 mm).
  Unmodified Qwen3.8-27B in this harness: 13.1% on RoboDojo (35.7% after fine-tuning on harness episodes).
- Auriga (github.com/lose4578/Auriga, MIT, arXiv 2611.01112): RoboDojo default backend, 57.7% success with a
  frontier model. Tools: `geometry_query` (stereo triangulation, pixel-to-plane), `stereo_guide` (draws the
  epipolar line of a chosen pixel in the second camera so the model can pick the matching pixel),
  `robotic_view` (arm pose that puts a wrist camera at a wanted viewpoint), `vision_compare` (before/after
  image change), `robot_contact_overlay`, action preview before execution. Depth, SAM 3.1 and a VGGT height
  service exist but are optional and not needed for RoboDojo.
- CaP-X (github.com/capgym/cap-x, MIT, arXiv 2603.22435, ICML 2026): benchmark tiers from high-level macros
  down to atomic primitives; scores fall as primitives get lower-level. Its perception servers are SAM3,
  ContactGraspNet (depth) and OWL-ViT; only the OWL-ViT detector fits the camera-only rule.
- Candidate additions to the task-naive seed, in order: (1) look with crop/zoom, (2) two-view triangulation
  and reprojection check, (3) wrist-camera hover pose, (4) motion dry-run and gripper holding width,
  (5) before/after image difference. Open point for the user: these change what the 0-task seed contains.

### 2026-12-03 19:30 KST, Home Windows DESKTOP-IJSE4FQ

**Repo base decision: stay on this repo for home skill-distillation tests.**

- No surveyed repo (AMP1, PyRUA-Lean, GaP, KnowinAgent, RAX, ASPIRE, RATs, GO-3 Nano) works as a base on this
  PC (Windows, no SAM3). The user's reluctance about GPT-as-Policy came from an earlier Agent+WAM experience,
  not from a structural mismatch: here it is only the simulator transport; routing, skills, harness, split and
  adoption gate are ours (code-as-policy).
- Home scope: test whether Opus/Sol can write skills while watching the Qwen 9B router. Company continuation
  goes through an adapter over AMP; home success rates are not comparable with company AMP numbers.

### 2026-12-03 19:00 KST, Home Windows DESKTOP-IJSE4FQ

**PyRUA-Lean feasibility test parked; GaP pre-provided skills (open-robot-skills) assessed.**

- PyRUA-Lean probe (`C:/AI/src/PyRUA-Lean` 3cb319e): its policy server starts on Windows in a separate venv
  (`C:/AI/envs/xpl-policy`, websockets >= 14). The official RoboDojo evaluation client starts Isaac but stops at
  `FileNotFoundError .../Assets/Robots/x5/curobo.yml` (motion-planner config not generated on this PC). Not
  resolved. PyRUA-Lean perception also needs SAM3, which the user says cannot be used on this machine (the
  Hugging Face repo is gated for the user's account). Test stopped at the user's request; probe servers killed.
- User proposal: add GaP's pre-provided skills (paper says 51) instead. Checked
  `graph-robots/open-robot-skills` at 752dfbd (Apache-2.0, cloned to `C:/AI/src/open-robot-skills`): the public
  repo has 33 skill folders and 8 tool bundles (curobo, curve, gemini-er, geometry, grounding-dino, molmo,
  sam3, vlm), not 51.
- Finding: none of the 33 runs here as-is. 20 call SAM3 directly; the rest take an oriented box or point cloud
  produced by those perception skills from RGB-D, or need a collision-aware planner (cuRobo / `motion.*`) or
  simulator object boxes (`sim.*`, tagged sim-only). They are graph-node recipes on GaP's connector
  (`ctx.tool("robot.go_to_pose", ...)`), single-arm by default, not plain `skill(robot, ...)` functions.
  So adopting them conflicts with both the "no SAM3" constraint and the observation rule (no depth, masks,
  object poses).
- What is reusable is the design knowledge, to be re-implemented on our Robot API (RGB + measured state only):
  jaw-opening grasp check with an "unknown" outcome separate from "empty" (`verifying-grasps/verify_grip.py`,
  camera-free), close across the short axis of elongated objects (`proposing-short-axis-grasps`, heading from a
  VLM two-point estimate instead of a box), align orientation above the object before a straight descent
  (`grasping-direct-ik`), lift / carry / descend-and-release sequence (`transporting-objects`), always open the
  gripper first, named exit outcomes per skill.
- Protocol note: any pre-provided skills must go into the zero-task seed for all three conditions (0/12/24
  tasks), otherwise the comparison measures the added skills, not practice.
- Decision pending: user to choose whether to port that subset (first target: carry-and-place, the gap the
  dustbin transfer check exposed).

### 2026-12-03 18:00 KST, Home Windows DESKTOP-IJSE4FQ
- Survey of candidate base repos (user request; read-only, numbers from READMEs/PRs via summaries, unverified
  unless noted). No candidate is verified on native Windows; none has a task-level train/test split.
  - PyRUA-Lean (github.com/DAGroup-PKU/PyRUA-Lean, Apache-2.0, arXiv 2610.01939): RoboDojo through an XPolicyLab
    adapter, runtime codex/claude/openai (any chat-completions endpoint), `robo.move_to/set_gripper/locate/...`
    API, pure-Python sandbox. The model writes a Python cell per turn; no cross-task skill library. Best runtime base.
  - KnowinAgent-for-RoboDojo (github.com/Robo-Harness/KnowinAgent-for-RoboDojo, Apache-2.0, arXiv 2612.01893):
    practice -> review -> freeze pipeline, `knowledge/<task>/SKILL.md + skill.py`, shared library, mock backend with
    CPU tests. Skills are per task. Closest to our skill-refinement stage.
  - uni-robot-agent (github.com/Open-RUA/uni-robot-agent, MIT): open-model baseline, markdown skills only.
  - AMP1: closest overall on Linux (shared workspace, evaluate a frozen workspace with another model).
  - RAX: RoboDojo supported, but actors are a coding CLI or an LLM-free program; no slot for a skill-selecting model.
  - GO-3 Nano program policy: not a standalone repo; unmerged XPolicyLab PR #214, one hand-built program per task,
    no LLM at run time. Reference only (`gm/lib`, workflow rules).
  - Not usable: ASPIRE/Skeptic, GaP, RATs (no RoboDojo); RegHarness, LEAP, Harness2, UniCraft (no code).
  - Reference designs: OrimaPI router contract (`{"skill_id", "reason"}`, XPolicyLab PR #236, licence unclear);
    Skill-RSI "Compile Once, Run Cheap" (github.com/Orillusion/embodied-skill-rsi, RoboTwin only): strong model
    writes and qualifies frozen skills, a cheap model calls them (DeepSeek-flash 147/150).
- Structural note: XPolicyLab (github.com/XPolicyLab/XPolicyLab) splits the simulator client and the policy server
  over a websocket, so a policy/harness process could run in WSL2 or on Linux while Isaac Sim runs on Windows.
  Not tested here. No decision yet on switching the base.

### 2026-12-03 17:40 KST, Home Windows DESKTOP-IJSE4FQ
- Portability rule added to `rsl check` (user request): skill files may not use private `robot._...` attributes or
  import transport/runtime modules (rsl, socket, subprocess, msgpack, urllib, requests, http, ctypes,
  multiprocessing, pickle). Stated in the reviewer prompt and AGENTS.md. Current library, zero-task seed and the
  frozen pickup baseline all pass. Purpose: the library can later run on another runtime (for example an adapter
  that implements the Robot API on top of AMP) without edits.
- Decision direction: keep developing at home on the native runtime; align with AMP at the company through an
  adapter if needed. A native Windows port of AMP is impractical (fcntl in many modules, AF_UNIX bridge, killpg,
  /dev/shm, bubblewrap); AMP in WSL2 talking to the Windows simulator over TCP was identified as possible but not tried.
- PRIOR ART, verified in the AMP1 paper arXiv 2611.09892 v4 (not in v1): weaker models using memory written by
  Opus 5.5 on RoboDojo few-shot (practiced tasks, unseen layouts): Sonnet 5.5 47.2% own -> 69.5%, Qwen3.8-Flash-Next
  19.3% own -> 45.4%, Haiku 5.5 19.8% own -> 42.7%; Opus itself 26.4% zero-shot -> 84.1%. AMP exposes this as
  `amp practice fewshot eval RUN --model M`. So "frontier-written memory helps a cheaper model" is already reported
  for per-task memory. What remains ours: held-out TASK transfer with a shared library, a router that only selects
  skills, a 9B-class model, the 0/12/24 task-count comparison, and failure-triggered escalation.

### 2026-12-03 17:30 KST, Home Windows DESKTOP-IJSE4FQ
- First commit of the repo (user request). Next: push to a git remote so the company machine can continue.
- User rule: update this file on every project update.
- Historical pickup pilot (Codex, GPT-6 Astra; router Qwen3.5-9B Q8_0): frozen `runs/baseline-v1/library`, version
  fa220f061653. general_pickup seed 0: practice layouts 0-4 went 1/5 -> 5/5; validation layouts 5-9 went 0/5 -> 4/5
  (layout 5 unscorable: native stability check failed twice before any action). Practice control steps 945 -> 420,
  router requests 44 -> 6. Validation was consulted repeatedly during development, so it is not a clean estimate.
- Transfer check of that pickup library on put_bottles_into_dustbin (before vs after, 10 layouts each): 0 wins in
  the first 17 of 20 episodes, both arms. Traces show grasps sometimes hold a bottle but no carry-and-place skill
  exists. Run still in progress at this entry; outputs are outside the repo (Codex work folder).
- Protocol changes made in Codex: seed-0 corpus for all stages (practice layouts 0-4, validation 5-9); zero-task
  seed `seeds/task-naive` (robot I/O only); observation rule allows fixed camera intrinsics and mounting transforms,
  forbids simulator depth, masks, object poses, layout files; router may submit an episode-local `run_cell`.
- Five formerly excluded articulated tasks start on Windows after `docs/robodojo-windows-physx-monitor.patch`
  (server start and metadata RPC only; no episode run). Split assignments unchanged.
- Router model: unquantized BF16 does not fit next to Isaac Sim on 24 GB; Q8_0 runs locally. OpenRouter serves
  `qwen/qwen3.5-9b` in BF16 (not adopted).

### 2026-12-02, Home Windows DESKTOP-IJSE4FQ
- Repo created by Claude: splits over the 42 tasks, library format, learning loop with adoption gate, native
  Windows backend, router loop. Split agentic-v2 decided with the user after a debate with GPT-6 Astra:
  train 24 / test 10 / diagnostic 2 (hang_mugs, fold_clothes) / excluded 6; reasons in `splits/agentic-v2.csv`.
- User reasoning: tasks a practiced Opus cannot solve (store_tools_in_toolbox, 0/49 in AMP1) are excluded, since a
  frontier-refined library cannot make a small model succeed there; train on as many usable tasks as possible.
- First router episode with motion-only skills (stack_blocks): 11 valid tool calls, score 0.
- Full RoboDojo Assets downloaded and verified (15,365 files, 0 problems); kept on the C: SSD during experiments,
  to be moved to the D: HDD when idle.
