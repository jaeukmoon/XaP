# Opus-Written Robot Harness Driven by Qwen4-35B-A3B — Experiment Plan

Paper reproduced and extended: **Robota-RSI — "Toward Unified Harness Pre-Training, Consolidation, and
Post-Training for Robot-Use Agents"** (NVIDIA, arXiv 2612.13193, 2026-12-08).

Written 2026-12-11. Live copy: https://claude.ai/artifact/2dYnbvaD1ah6ZEEMJEPtDi (this file is the branch copy for
coding at the company).

Test whether a robot harness that Claude Opus 5.5 writes in the Robota-RSI style (a shared strategy plus checked
native tools) lets the open model Qwen4-35B-A3B control RoboDojo tasks, including tasks the harness never trained on.

## Company scope (decided 2026-12-11)

| Part | Status at the company |
| --- | --- |
| Phase 0-5: environment, end-to-end system, baseline, harness pre-training (Loop 1), consolidation (Loop 2), held-out answer, replication | **Run** |
| Arms A0, A1, A2, A3, A4, A5 (Q1 transfer, Q2 held-out) | **Run** |
| Loop 3 post-training, arms A6/A7, Phase 6, hypothesis H3 | **Deferred** — kept below so the design is not lost |
| RoboDojo version | **Use the version the company code is already pinned to**; write that commit and asset revision into `configs/` in Phase 0 and never change it mid-study |

## 1. Goal and hypotheses

Three questions. Model weights never change. Opus 5.5 only writes text and code; Qwen4-35B-A3B makes every robot
decision at test time.

| Id | Question | Compared arms | Why it matters |
| --- | --- | --- | --- |
| Q1 transfer | Does an Opus-written harness lift Qwen4 on the tasks it was trained on? | Qwen4 alone vs Qwen4 + Opus harness, 27 tasks / 34 configurations | Replicates the paper's PEAR result (2.1% to 24.4%) with a newer, smaller-active model (3B active) |
| Q2 held-out | Does the lift survive on tasks the harness never saw? | Same arms, harness trained on 20 tasks, scored on 7 others | The paper trains and scores on the same 27 tasks; this is the gap our work fills |
| Q3 adaptation (deferred) | When Opus adapts the strategy using Qwen4's own failures, does Qwen4 gain more than from direct reuse? | Direct reuse vs Opus post-training with Qwen4 as controller vs Opus post-training from an empty harness | The paper post-trains only with Opus as controller |

Hypotheses, fixed before any run:

1. H1: on the 34 configurations, Qwen4 + Opus harness succeeds at least 15 points more often than Qwen4 alone
   (paper: PEAR +22.3, base Qwen3.8-27B on LIBERO +36).
2. H2: on the 7 held-out configurations, the gain stays at least half of the in-task gain from H1.
3. H3 (deferred): Opus post-training driven by Qwen4 traces beats direct reuse by at least 0.10 mean task progress
   after 30 updates per task.

## 2. What Robota-RSI specifies and what it leaves out

Code is announced as "coming in two weeks" (about 2026-12-22) at github.com/robota-ai/robota. Build from the facts
below; treat every "not stated" item as our own recorded choice.

**The harness.** H = (P, L): P is a strategy (natural-language instructions), L an executable library. All source
tasks share one H. Episode memory resets between runs; P and L persist.

**Decision step (Eq. 4).** At each step the controller picks a_t = (k_t, x_t): a native tool k_t from the tool set K
and arguments x_t that satisfy that tool's JSON schema. It conditions on P, the instruction l, images and robot
readings o_t, and history h_t. The controller may also call `run_program` to execute code.

**Tool result (Eq. 5).** A tool returns r_t = (z_t, m_t, e_t). z_t is one of ok, refused, failed. m_t holds key
measurements. e_t names the failed stage and the reason. Intermediate motions stay inside the tool; the history gets
only (a_t, r_t).

**Layers (Eq. 6).** Tool_k sits on perception Phi and motion Psi, which sit on adapter operations
Omega = {capture, state, move, grip, plan}. A profile kappa records table height, arm bases, gripper width, camera
calibration and depth source. A new platform needs only a new adapter and profile.

**Skill (Eq. 3).** k(x) = [(g1, v1, rho1), ..., (gn, vn, rhon)]. Run primitive g_i, test it with check v_i, and on
failure apply recovery rho_i at most R_i times. If recovery fails, stop and return stage i with the reason.

**Consolidation objective (Eq. 1, 2).** Choose the harness with the lowest expected cost per episode, subject to
source success not falling below the pretrained harness. Cost per episode = sum over decisions of
(price_in x uncached input tokens + price_cache x cached input tokens + price_out x output tokens).

**Perception (Eq. 7, 8).** SAM 3 text-prompted masks. Depth from a Depth Anything 3 prior plus RoMa correspondences
triangulated across cameras with known poses. Back-project masked pixels (robot pixels removed) into one object cloud
per object. Queries return centre, extent and top height.

**Planning (Eq. 9).** An arm is usable only if IK solves for both object and destination and a collision-free plan
exists (cuRobo). If no arm qualifies, return refused before any motion. Near objects, move in straight Cartesian
segments; stop at contact when |commanded - measured position| exceeds epsilon.

**Post-training (Eq. 10, deferred).** For target task i, after b updates the harness is (P_i^(b), L_RH): only the
strategy changes, the library stays fixed, and each task has its own copy.

| Item the paper does not state | Our choice (change only by recorded decision) |
| --- | --- |
| The 27 task names | Reconstructed in section 3 from the 15 named exclusions; category counts match exactly |
| Strategy text, reviser prompts, "calling guidance" | Written by us; templates in section 7 |
| Pre-training iterations, cost, wall clock | 10 iterations maximum, stop after 3 without improvement |
| "Stronger task-specific reference runs" | Best Opus traces per task from short task-specific runs (3 updates), or AMP1 `fewshot_best5` notebooks |
| Full list of 42 native tools | 19 names known; the rest are produced by our consolidation step |
| Recovery count R_i, check tolerances, contact epsilon | R_i = 2 (from the blog's carry sketch), placement tolerance 2 cm, epsilon 1 cm; tune on train tasks only |
| Microbenchmark start states, rollout counts | 20 start states per skill; selection on 1 episode per configuration |
| PEAR serving, context, function-calling mode | Not reused; Qwen4 settings in section 8 |
| RoboDojo commit and step limits | The company code's pinned version; the benchmark's native step limits |

Two cautions about the paper's numbers. RoboDojo results come from layouts also used during development, so 49.4% is
a development score. And the reviser's reasoning effort is "maximum" in one section and "high" in another.

## 3. RoboDojo task set

The paper keeps 27 of RoboDojo's 42 tasks and scores 34 configurations. It never lists the 27, but it names all 15
exclusions. Removing those 15 from the 42-task catalog (`catalog/robodojo42.yaml`) leaves exactly 7 / 4 / 5 / 5 / 6
tasks per category, which matches the paper's Generalization (7), Memory (4), Precision (5), Long-Horizon (5) and
Open (6). The 7 extra configurations are the 7 Generalization tasks run again on randomized layouts. Treat this list
as a reconstruction; check it against the code release when it appears.

Robot and sensing (project blog): two ARX X5 arms in Isaac Sim; head camera plus two wrist cameras, RGB; depth is
estimated, never read from the simulator. Ten episodes per configuration, so 340 episodes per system.

| Category (configurations) | Tasks kept (task id) | Our split |
| --- | --- | --- |
| Generalization, standard + random layouts (7 + 7) | `stack_bowls`, `pack_objects_into_box`, `hang_mugs`, `make_toast`, `arrange_largest_number`, `sort_nesting_dolls_by_size`, `stack_blocks` | `sort_nesting_dolls_by_size` = held-out; `hang_mugs` = diagnostic; rest train |
| Memory (4) | `match_and_pick_from_conveyor`, `swap_blocks`, `press_by_number`, `imitate_sorting_sequence` | all train |
| Precision (5) | `fasten_screws`, `insert_tubes`, `pour_balls_into_vase`, `play_Xylophone`, `build_tower` | `build_tower` = held-out; rest train |
| Long-Horizon (5) | `classify_objects`, `play_tic_tac_toe`, `organize_table`, `make_kong`, `play_stacking_toy` | `play_stacking_toy` = held-out; rest train |
| Open (6) | `align_blocks`, `solve_equation`, `stack_blocks_by_language`, `classify_objects_by_language`, `pick_from_conveyor_by_image`, `store_tools_in_toolbox` | `align_blocks`, `classify_objects_by_language`, `pick_from_conveyor_by_image` = held-out; rest train |

The paper's 15 exclusions, with its stated physics reasons:

| Excluded task | Paper's reason |
| --- | --- |
| `put_bottles_into_dustbin` | Bottle friction of 10,000 makes bottles stick to the gripper |
| `push_T` | 0.35 kg block and high dynamic friction distort pushing |
| `swap_T` | High friction stops the blocks sliding |
| `sweep_blocks` | Small cubes are heavy with high dynamic friction |
| `fold_clothes` | Cloth has twice the gravity scale and excessive stretch stiffness |
| `pour_liquid_into_cup` | High liquid damping and a velocity cap distort flow |
| `pour_by_language` | Same liquid settings |
| `store_laptop_and_headphones` | Hinge cannot hold the laptop lid open |
| `plug_in_charger` | Plug bounces and the socket moves during insertion |
| `fill_egg_holder` | Eggs weigh 0.3 kg; robot self-collision disabled |
| `fill_pen_holder` | Holder's static friction far below its dynamic friction |
| `cover_blocks` | 2.5 cm cubes weigh 0.35 kg |
| `insert_key` | A 6 cm key weighs 0.2 kg |
| `general_pickup` | Clutter objects without a mass default to 0.5 kg |
| `deposit_coin` | No physics defect found; excluded anyway |

Two consequences for us. Our earlier split (`splits/agentic-v2.*`) trained on `general_pickup`, `cover_blocks`,
`push_T`, `sweep_blocks` and `pour_liquid_into_cup`, all of which the paper drops for physics defects; this plan does
not use them. And the paper keeps `store_tools_in_toolbox`, where AMP1's practised Opus scored 0/49, so expect
near-zero there for every arm.

## 4. Arms and task split

Two harnesses are built, both by Opus 5.5 with Opus as the practice controller, exactly as in the paper: H_all from
all 27 tasks (for Q1), and H_train from the 20 train tasks only (for Q2). Every score is reported on layouts no
harness version was ever selected on.

**Layout groups.** Development and pre-training use RoboDojo layout seed 0. Accept/reject decisions use seed 1. Final
scores use seed 2, layouts 0-9, the same 10 layouts for every arm (paired). This follows AMP1's few-shot protocol and
our 2026-12-05 decision, and fixes the paper's dev-set reporting.

**Split for Q2 (counts in configurations).** Train 20 tasks = 25 configurations. Held-out 6 tasks = 7 configurations
(`sort_nesting_dolls_by_size` runs standard and random). Diagnostic 1 task = 2 configurations (`hang_mugs` has no train
task with the same contact type, so a failure there is not read as "no transfer"). Total 34.

| Held-out task | Train task that shares its skills | Expected difficulty |
| --- | --- | --- |
| `build_tower` | `stack_blocks` | Precise stacking |
| `sort_nesting_dolls_by_size` | `stack_bowls`, `arrange_largest_number` | Ordering plus nesting |
| `play_stacking_toy` | `insert_tubes`, `stack_bowls` | Ring-on-peg insertion |
| `align_blocks` | `stack_blocks` (weak) | Pushing with a tool; no pushing task remains in train |
| `classify_objects_by_language` | `classify_objects` | Language grounding only |
| `pick_from_conveyor_by_image` | `match_and_pick_from_conveyor` | Moving target, lifting a basket |

**Arms.** Controller weights are fixed in every arm.

| Arm | Controller | Harness | Configurations scored | Question | Company |
| --- | --- | --- | --- | --- | --- |
| A0 | Qwen4 | None: per-arm end-effector actions, three RGB views, robot state, history | All 34 | Baseline for all | Run |
| A1 | Qwen4 | H_all after pre-training only | All 34 | Q1, what consolidation adds | Run |
| A2 | Qwen4 | H_all, consolidated (Robota-Harness) | All 34 | Q1 main | Run |
| A3 | Opus 5.5 | H_all, consolidated | All 34 | Ceiling; checks our rebuild against the paper's 49.4% | Run |
| A4 | Qwen4 | H_train, consolidated | Held-out 7 + diagnostic 2 | Q2 main | Run |
| A5 | Opus 5.5 | H_train, consolidated | Held-out 7 + diagnostic 2 | Q2 ceiling | Run |
| A6 | Qwen4 | H_train, then 30 strategy updates per held-out task by an Opus reviser reading Qwen4 traces | Held-out 7 | Q3 main | Deferred |
| A7 | Qwen4 | Base tools only, then the same 30 updates | Held-out 7 | Q3 control ("from scratch") | Deferred |

When the official Robota-Harness is released, add A2-official: Qwen4 with NVIDIA's harness on all 34 configurations,
to separate our rebuild's quality from the transfer question.

## 5. System to build

Build on this branch, which starts from `step-router-outside-skills`: that code already drives RoboDojo through the
GPT-as-Policy simulator bridge, has an OpenAI-compatible router client, a Claude Code reviewer runner, and an
ok/refuse/failed result contract (`library/skills/contract.py`). New work goes in a new package, `robota_repro`, so
the step-router experiment stays intact.

```text
  Controller (weights fixed): Qwen4-35B-A3B via vLLM  |  Opus 5.5 via Anthropic API
        |  one native tool call per decision: {name, arguments}  (or run_program)
        v
  Tool registry: name + description + JSON schema for each tool
        |
  Skills (checked):  carry, stand_up, insert, ...   = list of (primitive, check, recovery, max retries)
  Primitives:        locate, heights, reach, plan_to, pick, place, press, advance, nudge, park, home
        |                         |
  Perception (Phi)                Motion (Psi)
  SAM 3 masks                     cuRobo IK + collision check -> refuse before moving
  Depth Anything 3 + RoMa         straight Cartesian near objects, stop when |cmd - measured| > epsilon
  object cloud -> centre/extent/top
        |                         |
  Adapter (Omega): capture, state, move, grip, plan   +   profile (table height, arm bases, cameras)
        |
  RoboDojo in Isaac Sim (GPT-as-Policy RPC bridge), two ARX X5 arms, head + 2 wrist RGB cameras

  Offline, between episodes:  Opus 5.5 reviser (Claude Code, headless)
     reads traces + scores -> edits strategy.md and library/*.py -> static checks -> sim tests -> accept/reject
```

Package layout. Each module has one job; the arrows above are the only allowed imports, downward.

```text
robota_repro/
  adapters/robodojo.py        Omega ops on the existing NativeBackend RPC (capture, state, move, grip, plan)
  adapters/profiles/robodojo.yaml   table height, arm base poses, gripper width, camera K and extrinsics
  perception/segment.py       SAM 3 text prompt -> mask per camera; robot-pixel mask from the arm's rendered links or a fixed self-mask
  perception/depth.py         Depth Anything 3 prior + RoMa matches across head/wrist cameras, triangulated with known poses
  perception/objects.py       Eq. 7-8: back-project masked pixels, union across cameras -> centre, extent, top height
  motion/reach.py             Eq. 9: IK for object and destination per arm + cuRobo plan; returns the feasible arm set
  motion/execute.py           Cartesian segments, contact stop, gripper commands
  tools/registry.py           Tool dataclass {name, description, schema, fn}; exports OpenAI-style function specs
  tools/primitives.py         primitive tools (first layer, written by us, frozen during RSI)
  library/                    Opus-editable: skills/*.py and strategy.md (a git working copy per harness version)
  controller/loop.py          Eq. 4-5 decision loop, history, budgets, logging
  controller/clients.py       vllm_openai(Qwen4), anthropic(Opus); same interface
  controller/no_harness.py    A0 baseline: direct end-effector action schema
  rsi/reviser.py              runs `claude -p` in a copy of library/, collects the diff
  rsi/checks.py               static checks: tool references resolve, no task names, schemas valid, unit tests pass
  rsi/pretrain.py, rsi/consolidate.py   Loop 1 and Loop 2 (rsi/posttrain.py later, when post-training is run)
  eval/run_suite.py, eval/metrics.py, eval/stats.py
  configs/split_robota27.yaml, configs/models/*.yaml, configs/arms/*.yaml
```

Rule carried over from the step-router work: move every file the headless reviser writes outside `library/` (hook
records under `.claude/`) aside before the static check, or the check rejects a good proposal.

## 6. Interfaces

The paper reports 42 native tools in 5 families and names 19 of them. We write the first layer (primitives) by hand
and freeze it; Opus may add or change only skills and the strategy. Arguments marked "ours" are our design.

| Family | Tool | Arguments (ours unless noted) | Layer | Source of the name |
| --- | --- | --- | --- | --- |
| Perception and geometry | `locate` | object: str | Primitive | Paper/tools page |
| Perception and geometry | `heights` | region: str = "table" | Primitive | Tools page |
| Planning | `reach` | object: str, target: str | Primitive | Tools page |
| Planning | `plan_to` | arm: left/right, pose: [x,y,z,qw,qx,qy,qz] | Primitive | Tools page |
| Manipulation | `pick` | object: str, arm: left/right/auto | Primitive | Tools page |
| Manipulation | `place` | target: str, arm, offset_m: [dx,dy,dz] | Primitive | Tools page |
| Manipulation | `press` | target: str, arm | Primitive | Tools page |
| Manipulation | `push_bar` | object: str, direction: [dx,dy], distance_m | Primitive | Tools page |
| Manipulation | `advance` | arm, direction: [dx,dy,dz], max_m; stops at contact | Primitive | Paper (Fig. 11) |
| Manipulation | `grasp`, `insert` | object/target, arm | Primitive | Tools page |
| Verification | `check_placement` | object: str, target: str, tolerance_m = 0.02 | Primitive | Paper/blog |
| Verification | `check_grip` | arm | Primitive | Paper ("grip checks") |
| Local recovery | `nudge` | object: str, dx_m, dy_m | Primitive | Tools page |
| Local recovery | `park`, `home` | arm | Primitive | Tools page |
| Skill | `carry` | object: str, target: str, arm = auto (paper signature) | Skill, Opus-editable | Paper Eq. / Fig. 4 |
| Skill | `stand_up` | object: str; pauses for an orientation decision, then resumes a two-arm handoff | Skill | Paper Fig. 5 |
| Escape hatch | `run_program` | code: str (Python against primitives only) | Always present | Paper |

The tool schema the controller sees (OpenAI function-calling format, same for Qwen4 and Opus):

```json
{"type": "function",
 "function": {
   "name": "carry",
   "description": "Pick an object and place it at a target. Checks reachability first, verifies grip and placement, retries placement at most 2 times.",
   "parameters": {"type": "object",
     "properties": {"object": {"type": "string"},
                    "target": {"type": "string"},
                    "arm": {"type": "string", "enum": ["left", "right", "auto"], "default": "auto"}},
     "required": ["object", "target"]}}}
```

Every tool returns this result (Eq. 5). Keep it short: it is all the controller learns about the motion.

```json
{"status": "ok | refused | failed",
 "measured": {"error_cm": 1.4, "arm": "right", "object_top_m": 0.812},
 "failed_stage": null,
 "reason": "",
 "steps_used": 37}
```

`refused` means nothing moved (for example, no arm reaches both object and target). `failed` means the robot moved
and a check failed after the allowed retries; `failed_stage` names the stage, such as "place".

The A0 baseline (no harness) exposes one tool instead, `act`, with per-arm end-effector targets:
`{left: {xyz, quat_wxyz, gripper: open/close} or null, right: same, steps: 1-50}`. It sees the same three RGB views,
robot state and history.

Log one JSON line per decision to `runs/<arm>/<task>/<layout>/decisions.jsonl`:

```json
{"run_id": "...", "arm": "A2", "harness_hash": "sha256...", "model": "Qwen/Qwen4-35B-A3B", "reasoning_effort": "high",
 "task": "stack_blocks", "config": "standard", "seed": 2, "layout": 3, "t": 5,
 "tool": "carry", "arguments": {"object": "red block", "target": "blue block"},
 "result": {"status": "ok", "measured": {"error_cm": 1.1}},
 "tokens": {"input_uncached": 4100, "input_cached": 22000, "output": 310, "reasoning": 900},
 "latency_s": {"model": 3.2, "tool": 41.0}, "native_steps_total": 212, "schema_error": null}
```

And one line per episode to `episodes.jsonl`: native success, task score (0-1), decisions, native control steps,
wall minutes, model cost in USD (Opus) or GPU-seconds (Qwen4), end reason (success, budget, give_up, crash).

## 7. Self-improvement loops

All loops share one engine: run episodes, give Opus the evidence, let it edit a copy of the harness, check the copy,
then accept or reject it on layouts it did not see. Run Loop 1 and Loop 2 twice: once over all 27 tasks (H_all) and
once over the 20 train tasks (H_train). For H_train, the static check also blocks every held-out task name.

### Loop 1: pre-training (one shared strategy and library)

Start H0 = frozen primitives + the strategy template below + no skills. Practice controller: Opus 5.5, reasoning
high, USD 4 cap per episode.

1. **References, once.** For each task, run a short task-specific loop (3 updates, 2 episodes each, seed 0 layouts
   0-4) and keep the best-scoring trace per layout. These stand in for the paper's "stronger task-specific reference
   runs". Alternative if cost is tight: AMP1's `fewshot_best5` practice notebooks for the same task ids.
2. **Practice.** Each iteration k runs H_k once per configuration on seed 0, layout k mod 5 (25 episodes for H_train,
   34 for H_all).
3. **Evidence pack per task.** Score; the decision trace as rows (tool, arguments, status, failed stage, reason);
   first and last head image; the reference trace and score on the same layout.
4. **Revise.** Headless Claude Code, Opus 5.5, effort max, working in a copy of `library/`. It may edit `strategy.md`
   and `skills/*.py` and add unit tests. It may not edit primitives, the adapter or the scorer.
5. **Static checks (`rsi/checks.py`).** Every tool named in `strategy.md` exists in the registry; no task id or task
   title appears in `strategy.md` or skills (regex over all 42 RoboDojo ids and their spaced titles); every schema is
   valid JSON Schema; unit tests pass. Any failure means reject, with no simulator time spent.
6. **Targeted tests.** For each changed tool, 3 simulator start states from train tasks that use it; it must not
   crash or move after returning refused.
7. **Accept or reject on seed 1.** Run the candidate once per configuration on fixed seed 1 layouts. Accept if total
   successes are no lower than the current harness on the same layouts and no task loses more than 1 success. Cache
   the current harness's seed 1 results.
8. **Stop** after 10 iterations or 3 rejections in a row. The result is H_pre. Tag every version with a content hash.

### Loop 2: consolidation (repeated tool chains become checked skills)

1. **Mine.** From accepted-harness traces, count tool-call sequences of length 2-6, with arguments replaced by roles
   (object, target, arm). Keep sequences that appear in at least 3 tasks; take the top 8 by frequency x length.
2. **Write skills.** Opus turns each into a skill: a list of (primitive, check, recovery, max retries), plus name,
   description and schema. It also updates `strategy.md` to prefer the skill.
3. **Microbenchmark.** Each skill runs from 20 start states taken from train-task seed 0 resets. Count failures per
   stage, give Opus the counts and traces, and allow up to 3 rounds of fixes. The simulator may set up the start
   state, but the skill's own inputs stay non-privileged: images, robot state and calibration only.
4. **End-to-end check.** Run the candidate once per configuration on seed 1, twice per layout pair. Compute success
   rate and cost per episode (Eq. 2, with Opus's current per-token prices for uncached input, cached input and output
   stored in `configs/models/opus.yaml`).
5. **Accept** only if success is no lower than H_pre on the same layouts and cost is lower. The result is H_RH, the
   frozen library L_RH plus strategy P_RH.

### Loop 3: post-training (Q3, per held-out task) — deferred

Not run at the company in the first pass. Design kept for later:

1. b = 0..30. At each b, run 4 episodes with **Qwen4 as controller** on seed 0 layouts 0-3.
2. Opus 5.5 (effort high) reads those 4 traces and edits only this task's strategy copy P_i. The library is
   checksum-locked; any change to it means reject.
3. Keep the strategy with the best mean development progress (the paper's Eq. 11: per task, max over b of mean
   progress).
4. Final score: that strategy, Qwen4, seed 2 layouts 0-9 (10 episodes; the paper used 4).
5. Starting points: A6 from H_train's H_RH; A7 from primitives and the empty template. Cost: 7 tasks x 124
   development episodes x 2 starting points = 1,736 Qwen4 episodes. Run a reduced first pass first: `build_tower`,
   `classify_objects_by_language` and `play_stacking_toy`, 15 updates each.

### Strategy template (`strategy.md`, written by us, then edited by Opus)

1. Role: you control two arms only through the listed tools; one tool call per reply.
2. Order of work: locate before moving; reach before carry when unsure; verify after every placement.
3. Reading results: on refused, change arm, target or approach, never repeat the same call; on failed, read
   `failed_stage` before retrying.
4. Recipes by task type, never by task name: stacking, sorting by attribute, insertion, pressing in sequence, moving
   targets, two-arm handoff.
5. Budget: stop with `give_up` when 3 different approaches to the same sub-goal fail.

### Reviser prompt (`rsi/prompts/revise.md`), in this order

Goal (raise shared success across all listed tasks; lower cost only in Loop 2) · rules (no task names, edit only
allowed paths, add a unit test per changed behaviour, explain each change in `CHANGES.md`) · current `strategy.md` ·
tool registry dump · evidence packs · previous rejected proposals with their rejection reason.

## 8. Serving Qwen4-35B-A3B

Model facts from the Hugging Face card (Qwen/Qwen4-35B-A3B, card update 2026-12-07): 35B total with about 3B active
per token, plus a 20B n-gram embedding and a 2B multi-token-prediction module (57B stored parameters in BF16). 40
layers mixing Gated DeltaNet linear attention and sparse attention; 256 experts, 8 routed + 1 shared per token.
Image and video input. 1,048,576-token context. Apache-2.0.

| Setting | Value | Reason |
| --- | --- | --- |
| Engine | vLLM, OpenAI-compatible server (card: `vllm serve Qwen/Qwen4-35B-A3B`; flags from the vLLM recipe page) | Our clients already speak this API |
| Precision and GPUs | BF16 on 2 x 80 GB (tensor parallel 2) as the reference; an FP8 build on 1 x 80 GB only after Phase 0 shows equal tool-call validity | About 114 GB of BF16 weights |
| max-model-len | 262,144 | One episode is about 0.8M tokens in total, but each request carries only the trimmed history |
| Reasoning | `chat_template_kwargs: {reasoning_effort: "high"}` for all main arms; `"off"` as a separate speed run on A2 only | The paper ran base Qwen at its highest setting; "high" is the card's default |
| Sampling (thinking) | temperature 1.0, top_p 0.95, top_k 20, min_p 0, presence_penalty 0 | Card's recommendation |
| Tool calls | Native function calling if vLLM's recipe names a parser that works; otherwise structured output: a JSON schema of {name: enum of tool names, arguments: object}, validated against the chosen tool's schema | The card names no tool-call or reasoning parser |
| Images per decision | Current head + two wrist images, long side 1024 px; earlier turns keep text only | Keeps each request small |
| Budgets per episode | 100 decisions, 90 minutes, RoboDojo's native step limit | The paper's limits for PEAR |

Phase 0 checks, all logged, before any experiment episode:

1. The server starts and returns reasoning separately from content (the card says reasoning arrives as
   `reasoning_content` or `reasoning`).
2. Vision: on 5 saved RoboDojo head images, Qwen4 names the objects and their colours correctly in at least 4.
3. Tool calls: 50 saved decision states replayed with the full tool list. At least 98% must name a real tool with
   arguments that pass the schema. Below that, switch to structured output and repeat.
4. Latency: median model time per decision at reasoning high, under 15 s with 4 episodes running at once.
5. Determinism note: record vLLM version, model revision hash, GPU type and seed for every run.

## 9. Evaluation protocol

All final scores use seed 2, layouts 0-9, with harnesses frozen and hashed before the first final episode. Every arm
sees the same layouts, so results are paired by (configuration, layout).

| Arm | Final episodes | Development episodes (not scored) |
| --- | --- | --- |
| A0 Qwen4, no harness | 340 | 0 |
| A1 Qwen4 + H_all pretrained | 340 | 0 (harness built by Opus) |
| A2 Qwen4 + H_all consolidated | 340 | 0 |
| A3 Opus + H_all consolidated | 340 | Opus loops for H_all |
| A4 Qwen4 + H_train consolidated | 90 (7 held-out + 2 diagnostic configurations) | 0 |
| A5 Opus + H_train consolidated | 90 | Opus loops for H_train |
| A6, A7 (deferred) | 70 each | 868 each (Qwen4) |

**Metrics per episode.** Native success (RoboDojo's own criterion); task score in 0-1 (RoboDojo's partial credit);
decisions; native control steps; wall minutes; tokens (uncached in, cached in, out, reasoning); model cost (USD for
Opus, GPU-seconds for Qwen4); count of refused and failed results per tool; schema errors and unknown tool names.

**Primary comparisons, fixed in advance** (Holm correction across the two run at the company):

1. A2 vs A0 on 34 configurations (Q1).
2. A4 vs A0 on the 7 held-out configurations (Q2).

(When post-training is run later: A6 vs A4 and A6 vs A7 on the 7 held-out configurations, Holm over all four.)

**Statistics.** Success difference with a 95% interval from a bootstrap that resamples tasks, then layouts within
tasks (10,000 draws); exact McNemar test on paired successes; the same bootstrap for mean task score. Report per
category and per task in an appendix table. Resource metrics are reported twice: over all episodes, and over layouts
both arms solved (the paper reports only the second, which favours the arm with fewer, easier successes).

**Read-out rules.** Report the held-out diagnostic (`hang_mugs`) separately. Report A3 against the paper's 49.4%. If
A3 falls below 30%, our rebuild is too weak to judge transfer: stop and fix the harness, or switch to the official
release.

## 10. Phases, budgets and go/no-go gates

Order: the held-out question (Q2) comes before the replication (Q1), because Q2 is what the paper leaves open and the
official release may cover Q1 for us. Each phase ends with a working, logged system; nothing later starts until its
gate passes.

1. **Phase 0, environment (about 2 days).** Linux GPU machine; RoboDojo plus Isaac Sim at the company code's pinned
   version; vLLM serving Qwen4; Opus API access; SAM 3 access on Hugging Face. Check whether
   github.com/robota-ai/robota is public. Gate: the five serving checks pass, and the RoboDojo commit and asset
   revision are written into `configs/`.
2. **Phase 1, smallest end-to-end system (about 3 days).** Adapter, perception, motion, the primitives, the controller
   loop and logging. Smoke runs: Opus with primitives only, and A0 with Qwen4, 3 episodes each on `stack_blocks`. Gate:
   episodes finish with valid logs; on 20 simulator frames, the perceived object centre is within 2 cm of ground truth
   (ground truth is read only by this test, never by tools).
3. **Phase 2, baseline (about 1 day of simulator time).** A0 on all 34 configurations, seed 2.
4. **Phase 3, build H_train (about 7 days).** Loop 1 then Loop 2 on the 20 train tasks, Opus as practice controller.
   Gate: Opus with H_train succeeds on at least 30% of train configurations on seed 1; otherwise fix the primitives
   before going on.
5. **Phase 4, held-out answer (about 2 days).** A4 and A5. This produces the main result of the study.
6. **Phase 5, build H_all and replicate (about 7 days).** Loop 1 and Loop 2 on all 27 tasks; A1, A2, A3. If the
   official harness has been released by then, also run A2-official.
7. **Phase 6, adaptation (deferred).** Loop 3 reduced pass (3 tasks, 15 updates); if A6 beats A7 by at least 0.05
   progress, run the full 7 tasks x 30 updates.

Budget estimates for the company scope (Phases 0-5). These are our own projections from the paper's per-episode
figures (Opus about USD 1.27 per episode with the pretrained harness, 0.69 after consolidation, 7-10 minutes per
episode), not measured costs.

| Item | Episodes | Estimated Opus API cost (USD) |
| --- | --- | --- |
| Loop 1 + Loop 2 for H_train (references, 10 iterations, consolidation, reviser calls) | about 800 | 1,300 |
| Loop 1 + Loop 2 for H_all | about 1,050 | 1,700 |
| A3 and A5 final runs | 430 | 300 |
| Qwen4 final episodes, A0/A1/A2/A4 | 1,110 | 0; about 185 simulator-hours, about 23 hours wall with 8 simulators in parallel |
| Total | | about 3,300 |

Deferred post-training would add about USD 1,300 in reviser calls and about 1,900 Qwen4 episodes.

Stop rules: stop the whole study if Phase 0 shows tool-call validity below 90% even with structured output, or if A3
ends below 30% (the rebuild is too weak to test transfer).

## 11. Risks and open decisions

| Risk | Effect on the result | Mitigation |
| --- | --- | --- |
| Our rebuild is weaker than NVIDIA's harness | A small Qwen4 gain could reflect a weak harness, not weak transfer | A3 checked against 49.4%; rerun with the official harness when released |
| RoboDojo version differs from the paper's | The paper (leaderboard read 2026-12-07) probably used the 2026-12-01 "Verified" release; absolute numbers may not match | Use the company code's pinned version (decided); report it next to every number; never change it mid-study |
| Qwen4 tool-call format unknown | Schema errors would count as control failures | Phase 0 check 3; structured-output fallback |
| Perception stack is heavy (SAM 3 gated, Depth Anything 3, RoMa, cuRobo) | Phase 1 could slip | If SAM 3 access is blocked, use a text-prompted open segmenter and record the change |
| Held-out set is small (7 configurations, 70 episodes) | Wide intervals | Report intervals; extend to seed 2 layouts 10-19 if the interval on comparison 2 includes 0 |
| Opus usage limits | Loops stall mid-iteration | Use API keys, not a Claude subscription, for the reviser; make every loop resumable from its ledger |
| Physics defects in kept tasks | Noise | The paper's exclusions already applied; log crash and reset failures separately from task failures |

Decided:

- [x] RoboDojo version: the company code's pinned version (2026-12-11).
- [x] Company scope: up to and including consolidation (Phases 0-5, arms A0-A5); post-training deferred (2026-12-11).

Still open:

- [ ] References for Loop 1: Opus task-specific runs (about USD 160 extra) or AMP1's `fewshot_best5` notebooks
      (free, but written for AMP1's API).
- [ ] Whether to wait for the official code (about 2026-12-22) before Phase 3, or start the rebuild now.
- [ ] Main reasoning setting for Qwen4: high (planned) or xhigh.

## 12. Sources

- [Robota-RSI paper, arXiv 2612.13193 (HTML)](https://arxiv.org/html/2612.13193), read in full 2026-12-11; figures
  seen only as captions
- [Robota-RSI project page](https://robota-ai.github.io/robota-rsi/),
  [native tools page](https://robota-ai.github.io/robota-rsi/tools.html),
  [blog](https://robota-ai.github.io/robota-rsi/blog.html): robot, cameras, tool names, code release note
- [Qwen4-35B-A3B model card](https://huggingface.co/Qwen/Qwen4-35B-A3B): architecture, reasoning settings, sampling
- [AMP1: On Agentic Manipulation Policies, arXiv 2611.09892](https://arxiv.org/html/2611.09892v1): few-shot seed
  protocol, `store_tools_in_toolbox` 0/49
- [Work plan with the prior-art comparison table](https://claude.ai/artifact/KEMgyPhj7QFFXxMSJTCPNe)
- RoboDojo 42-task catalog: `catalog/robodojo42.yaml` in this repository (from AMP1's `fewshot_best5` folder names)
