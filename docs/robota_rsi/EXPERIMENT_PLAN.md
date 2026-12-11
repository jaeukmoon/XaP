# Robota-RSI Harness Driven by Open Models (Qwen4-35B-A3B, DeepSeek-V4.1-Flash) — Experiment Plan

Paper: **Robota-RSI — "Toward Unified Harness Pre-Training, Consolidation, and Post-Training for Robot-Use
Agents"** (NVIDIA, arXiv 2612.13193, 2026-12-08).

Written 2026-12-11 and restructured the same day into two stages. This branch file is the canonical copy for coding
at the company; the claude.ai doc (https://claude.ai/artifact/2dYnbvaD1ah6ZEEMJEPtDi) keeps the earlier
single-stage version.

Two stages, run in this order:

1. **Stage 1, validate NVIDIA's published harness (run first).** NVIDIA has published the tools of its trained
   harness, the output of pre-training plus consolidation on 27 RoboDojo tasks. Run that harness in our environment
   with two open controllers, Qwen4-35B-A3B and DeepSeek-V4.1-Flash, on the same 27 tasks with layouts never used in
   development, and on tasks the harness never saw. Nothing is trained. Opus 5.5 runs only a few episodes, for
   comparison videos.
2. **Stage 2, reproduce the training (after the Stage 1 gate).** Rebuild the pre-training and consolidation loops
   with Opus 5.5 as the writer, and test whether a harness trained on 20 tasks lets Qwen4 solve held-out tasks.
   Sections 1-11.

## Company scope (decided 2026-12-11)

| Part | Status at the company |
| --- | --- |
| Stage 1: published harness with Qwen4 and DeepSeek; known tasks on new layouts, never-seen tasks; Opus comparison videos | **Run first** |
| Stage 2 Phases 0-5: harness pre-training (Loop 1), consolidation (Loop 2), held-out answer, replication; arms A1-A5 | **Run after the Stage 1 gate** |
| Loop 3 post-training, arms A6/A7, Phase 6, hypothesis H3 | **Deferred** — kept below so the design is not lost |
| RoboDojo version | **Use the version the company code is already pinned to**; write that commit and asset revision into `configs/` in Stage 1 Phase 0 and never change it mid-study |
| Start | **Now**, without waiting for the full code release |
| Qwen4 reasoning | **`xhigh`** for all main arms |
| DeepSeek-V4.1-Flash reasoning | **`reasoning_effort` 100**, its maximum and the model card's evaluation setting |
| Opus 5.5 in Stage 1 | **Comparison videos only**: 2 tasks, 1 episode each, on the layout the open models also run |
| Loop 1 references (Stage 2) | **Opus 5.5 task-specific runs**, as in the paper; nothing from AMP1 |

# Stage 1 — Validate NVIDIA's published harness in our environment

## What the published harness is

The paper trains one shared harness in two steps on 27 RoboDojo tasks (34 configurations, section 3). Opus 5.5
success: 9.1% without a harness, 38.5% after pre-training, 49.4% after consolidation, all on layouts also used
during development. Post-training was run only on 10 RoboWild tasks (mean task progress 0.488, against 0.293 when
starting from an empty harness), never on RoboDojo. The published tools are the consolidated library: the tools page
says one shared library supports the source tasks and initializes task-specific post-training.

Paper numbers to compare against (direct reuse, no target-specific training, same 340 RoboDojo episodes): PEAR 2.1%
to 24.4%, GPT-6.2 Astra 40.0% to 65.3%, Kimi K3.1 Pro 25.3% with the harness. On LIBERO-Long (10 tasks x 5 unseen
initial states, new platform adapter): Opus 5.5 56% to 80%.

What is public (section 4.5): the 46 tool cards, each with its model-facing description and its implementation.
Not public, or not yet located: the runtime those tools call, and the shared strategy text.

## The published tool code is not self-contained (checked 2026-12-11)

All 46 cards (63 code parts, 6,785 lines) were downloaded and parsed with Python's `ast`. Every part parses, but the
code calls a large runtime that no card defines.

| Finding | Count | Examples |
| --- | --- | --- |
| Names used but defined in no card | 931 | |
| of which constants | 659 | `TABLE_Z`, `JAW_M`, `ARM_BASE_CM`, `VIEW_CAM`, `SEMANTICS` |
| of which helper functions or modules | 266 | `world_of`, `_cloud_now`, `_depth_cloud`, `carry_by_wall`, `_locate_one`, `ik_reach` |
| Hidden runtime modules | 5 | `h3` (215 uses: `to_cm`, `ARMS`, `VIEWS`, quaternion helpers, `to_world`), `rd` (RoboDojo runner: `ARMS`, `TABLE_Z`, `CAMERAS`, `EpisodeOver`), `ag`, `kin`, `sight` |
| Imports of unpublished modules | 5 | `robodojo_locate.Perception`, `robodojo_sam3.Sam3Client`, `robodojo_runner`, `rapid_depth`, `bench_profile` |
| Methods of a runtime object the tools call | 35 | `self._perceive`, `self._plan_to`, `self._move_ee`, `self._run_program`, `self._call_vla`, `self._pear_ik` |
| Tools that use `h3` or `rd` | 41 of 46 | |
| Tools registered through `@macro(dict(name=..., description=..., ...))` | 31 | `carry`, `pick`, `place` |

Consequence: moving the cards onto our own adapter would mean rewriting about 900 hidden definitions, which is a
rewrite, not a port. Stage 1 therefore runs the cards inside NVIDIA's own runtime.

## Where that runtime is: the demo release (inspected 2026-12-11)

`robota-demo.tar.gz` (SHA-256 `574447078ad63ced6cb12b0fefecc8c55815055c67b91e93dfa7bef68494e900`, matches
`SHA256SUMS`) was downloaded on the home machine, unpacked and read; nothing in it was run. It holds 252 files and no
links or absolute paths.

| Finding | Detail |
| --- | --- |
| The runtime is there, compiled | `runtime/pilot_v9/pilot.cpython-311-x86_64-linux-gnu.so` (59 MB, Cython) for RoboDojo; `runtime/libero/pilot.cpython-310-...so` plus `luh` and `pear` modules for LIBERO. No Python source: the image check fails if any `.py` appears in the core folder |
| The hidden modules are inside it | Module names in the RoboDojo core include `pilot.rapid_h3` (the cards' `h3`), `pilot.robodojo_env` and `pilot.robodojo_runner` (`rd`), `pilot.robodojo_pyrua_kin` (`kin`), `pilot.robodojo_sight` (`sight`), `pilot.robodojo_locate`, `pilot.robodojo_sam3`, `pilot.rapid_depth`, `pilot.bench_profile`, `pilot.knowhow`, `pilot.playbook`, `pilot.llm`, `pilot.vla` |
| Version | `setup/VERSION`: "Robota demo v1 (2026-12-09): compiled demo (core v5 7cb8a33, uh 2.9z63; PEAR LIBERO env, codewm) on RoboDojo c3af1ac; adapters RoboDojo, LIBERO" |
| RoboDojo pin | Docker image `FROM robodojo:c3af1ac` (`setup/Dockerfile`, `ARG BASE`); assets `RoboDojo-Benchmark/RoboDojo` at `35ab585879d4fa4349b752923c2575ae8e4be599`, "the revision its leaderboard evaluation used" |
| Model connection | `--model anthropic:MODEL@effort`, `openai:MODEL@effort` with `OPENAI_BASE_URL` (any OpenAI-compatible server, e.g. vLLM), or `openrouter:VENDOR/MODEL`. Keys come from a mode-600 secrets file. Models without a list price count as USD 0 |
| VLA off | The RoboDojo episode script aborts unless the run is "rgb, v2, step fixes, no VLA" (`rd.RD_VLA_SERVER` empty) |
| Tasks | `runtime/pilot_v9/tasks_robodojo.json`: 54 entries = all 42 RoboDojo tasks + 12 randomized variants, each with its instruction and a 100-turn limit. All 27 tasks of section 3 and all 15 excluded tasks are runnable |
| LIBERO | Compiled LIBERO adapter (one Panda arm, robosuite) for suites `libero_10` (LIBERO-Long), `libero_goal`, `libero_spatial`, `libero_object`, `libero_90`. LIBERO-PRO appears only as a PEAR environment config, not as a `robota` suite |
| Episode limits | Hard model-cost cap per episode (`--usd`, default 2), 6,300 s wall (`P1_EP_S`), 32,768 output tokens per call (`RAPID_MAX_TOKENS`) |
| Layouts | `--layout N` (default 30) within layout set `PILOT_RD_LAYOUT_SET` (default 1); how these map to RoboDojo's seed groups is not documented |
| Strategy text | Compiled into the core (likely `pilot.knowhow` / `pilot.playbook`); not readable as a file. Every run folder keeps the turns, the reasoning and the pictures the model saw, and `robota export RUN` writes an episode as chat-format JSONL, so the prompt the model received can be read from the first episode |
| No-harness mode | `robota compare` shows "the same task with and without the harness" and labels the second "none: the model drives the arm with act()". The episode script accepts modes `both`, `pose` and `tools`; which one is the no-harness mode must be confirmed in Phase 0 |
| One-decision check | `robota decide --model M --task TEXT --image PNG` runs one real harness decision without the simulator and reports whether the model made a valid native-tool call |
| Requirements | Linux x86_64, one NVIDIA GPU (about 24 GB for simulator and perception per RoboDojo episode, model not included), about 200 GB disk, 1-2 hours for `./robota setup`, Hugging Face access to `facebook/sam3` |

So Stage 1 needs no port and no waiting: build the demo image, point it at our model servers, and run.

## Controllers

| Controller | Repository and pin | Settings | Role |
| --- | --- | --- | --- |
| Qwen4-35B-A3B | `Qwen/Qwen4-35B-A3B`, record the revision hash | Section 8; reasoning `xhigh` | Main |
| DeepSeek-V4.1-Flash | `deepseek-ai/DeepSeek-V4.1-Flash` (MIT), record the revision hash; a separate `DeepSeek-V4.1-Flash-1017` repository exists, do not mix them | `reasoning_effort` 100, temperature 1.0, top_p 0.95 (card's evaluation settings); images in, 1M context | Main |
| Opus 5.5 | Anthropic API | Reasoning high, as in the paper | Comparison videos only |

DeepSeek-V4.1-Flash facts from its model card (read 2026-12-11): multimodal mixture-of-experts with 552B backbone
parameters and 8B / 16B activated parameters (the card lists both), 1M-token context, reasoning effort 1-100.
Serving: **use the DeepSeek endpoint the company already runs** (decided 2026-12-11); we do not host it. Record its
base URL, served model name and model revision in `configs/stage1/deepseek_published.yaml`, and run the five serving
checks of section 8 against it, like Qwen4.

How each controller reaches NVIDIA's runtime (its `--model` syntax): Qwen4 as `openai:Qwen/Qwen4-35B-A3B@xhigh` with
`OPENAI_BASE_URL` set to our vLLM server; DeepSeek as `openai:<the company endpoint's served model name>@<effort>` with
`OPENAI_BASE_URL` set to the company DeepSeek endpoint; Opus as `anthropic:claude-opus-5-5@high`. The runtime reads one
`OPENAI_BASE_URL` per run, so run the Qwen4 and DeepSeek arms as separate batches. The core is compiled, so how it turns `@effort` into a request field is not visible.
In Phase 0, log the raw requests at the vLLM server and confirm that Qwen4 receives `reasoning_effort: xhigh` and
DeepSeek effort 100. If the field is missing or wrong, add it at the server (a vLLM default chat-template argument, or
a small proxy that rewrites the request), not in NVIDIA's code.

## Evaluation sets

| Set | Tasks | Episodes per arm | What it tests | Paper number to compare |
| --- | --- | --- | --- | --- |
| Known tasks, new layouts | The 27 tasks / 34 configurations of section 3; seed 2, layouts 0-9 | 340 | Layouts never used to develop the harness | Opus 49.4% (development layouts); PEAR 24.4%, Kimi K3.1 Pro 25.3%, GPT-6.2 Astra 65.3% |
| Never-seen RoboDojo tasks | The 15 tasks the paper excluded (section 3), standard configuration; seed 2, layouts 0-9 | 150 | New tasks, same robot and cameras | None |
| Never-seen benchmark | LIBERO-Long, 10 tasks x 5 initial states, the paper's protocol | 50 | New tasks and a new robot (single Panda arm) | Opus 56% without, 80% with the harness |
| Optional extension | LIBERO-PRO (perturbed LIBERO) | Decide after LIBERO-Long | Robustness to perturbations | None |

Never-seen RoboDojo tasks. All 15 are in the runtime's task list (`tasks_robodojo.json`), with their instructions.
Only `deposit_coin` has no physics defect in the paper's list. In Phase 0, read the
release notes of the company's RoboDojo pin and mark which of the 14 defects are fixed there. Report two groups
separately: "clean" (`deposit_coin` plus every task whose defect is fixed) and "defect" (the rest). Read the defect
group only as a lower bound. The harness and strategy stay exactly as published: no task-specific hints.

LIBERO-Long. The paper reached LIBERO through a new adapter and profile (Eq. 6). The demo includes that adapter in
compiled form: `robota run libero_10 TASK --model M --trial N`. Success is LIBERO's own check. The paper's protocol
uses 5 unseen initial states per task; map them to `--trial 0-4` and record the mapping. LIBERO-PRO is not a `robota`
suite, so it stays optional.

## Arms

| Arm (config file) | Controller | Harness | Sets |
| --- | --- | --- | --- |
| `qwen4_published` | Qwen4-35B-A3B | Published harness | All |
| `deepseek_published` | DeepSeek-V4.1-Flash | Published harness | All |
| `qwen4_alone` | Qwen4-35B-A3B | None: the `act` end-effector tool of section 6 (on LIBERO, the equivalent end-effector action) | All |
| `deepseek_alone` | DeepSeek-V4.1-Flash | None, same as above | All |
| `opus_video` | Opus 5.5 | Published harness | 2 video episodes |

Run the alone arms inside the same runtime, in its no-harness mode (the `act()` arm of `robota compare`), so both
arms share the simulator, cameras and episode limits. Use our own `robota_repro/controller/no_harness.py` only if
that mode cannot be selected. `qwen4_alone` on known tasks is the same run as Stage 2's arm A0, so Stage 2 reuses
it.

Strategy text. NVIDIA's strategy is compiled into the core and is used as is for every arm; nothing is added. Read
it once from the first episode's export (`robota export`), store its hash, and check that the hash is the same in every
later episode.

## Comparison videos (Opus 5.5)

- Tasks: `stack_blocks` (the demo's own example command) and `pack_objects_into_box` (several carries into a
  container). Seed 2, layout 0. Opus, Qwen4 and DeepSeek each run the same layout.
- Record the head and both wrist cameras with RoboDojo's own recorder. Compose the three controllers side by side
  with ffmpeg (`hstack`, `vstack`), and render each decision (tool, arguments, status) as a subtitle from
  `decisions.jsonl`.
- Output: `runs/stage1/videos/<task>_seed2_layout0_<controller>.mp4` and `<task>_seed2_layout0_side_by_side.mp4`.
- Cost: 2 Opus episodes at about USD 0.69 each (the paper's consolidated figure), under USD 5 with retries. The first
  Opus episode is also the smoke test that the runtime works in our environment.

## Code to write for Stage 1

NVIDIA's runtime is used unchanged. Our code only drives it, serves the models and reads its results.

```text
tools/extract_robota_tools.py          section 4.5: cards -> one .py per part + MANIFEST.json (reference only)
robota_repro/stage1/run_published.py   one (arm, task, layout) -> `robota run robodojo TASK --model M --layout N --usd X`
                                       or `robota run libero_10 TASK --model M --trial N`; batches several episodes through
                                       the episode script's OP_RUNS="layout:rep:mode:task ..." with PARALLEL
robota_repro/stage1/collect.py         run folder -> our decisions.jsonl / episodes.jsonl schema (section 6); reads the
                                       turns, the tool calls and results, the reasoning, the cost and the success flag
robota_repro/stage1/videos.py          side-by-side videos from each run's video.mp4, with decision subtitles
robota_repro/stage1/request_log.py     a pass-through proxy in front of vLLM that logs each request's reasoning field
                                       and can set it (Phase 0, step 6)
configs/stage1/<arm>.yaml              one file per arm in the table above: model string, base URL, mode, usd cap
```

Never commit anything from the demo (no license); `third_party/robota_published/` stays git-ignored.

## Stage 1 procedure and gates

1. **Phase 0, environment (about 2 days).**
   1. Fetch the published artifacts (section 4.5); run the extractor. Gate: 46 tools, every part parses.
   2. Build the demo image with `./robota setup`. First try the company RoboDojo pin as the base image
      (`ARG BASE` in `setup/Dockerfile`). Gate: `setup/check.sh` passes, including both core self-tests. If it fails on
      the company pin, build on `robodojo:c3af1ac` (the version the core was compiled and tested against) and label
      every Stage 1 number with it.
   3. Layouts: find out what `--layout N` and `PILOT_RD_LAYOUT_SET` select, and how they map to RoboDojo's seed
      groups. Fix the final-score layouts as 10 layouts of one set that the demo does not use by default (the default
      is layout 30 of set 1), and record the mapping in `configs/stage1/layouts.yaml`.
   4. No-harness mode: confirm which episode mode (`both`, `pose`, `tools`) gives the `act()`-only arm, from the
      replay of `robota compare` or a one-episode test.
   5. Serve Qwen4 with vLLM; point DeepSeek at the company endpoint. Run the five serving checks of section 8 for
      each. For check 3 (tool-call validity),
      use `robota decide --model M --task TEXT --image PNG` on 50 saved head images from different tasks.
   6. Reasoning field: put `request_log.py` in front of each server and confirm what the core sends for `@effort`
      (section "Controllers").
2. **Phase 1, smoke test and videos (1-2 days).** Opus on `stack_blocks` (seed 2, layout 0), then Qwen4 and DeepSeek
   on the same layout; then all three on `pack_objects_into_box`. Gate: six episodes with valid logs and videos;
   tool-call validity at least 98% for each open model.
3. **Phase 2, known tasks on new layouts (about 3 days of simulator time).** The two published-harness arms first (680
   episodes), then the two alone arms (680).
4. **Phase 3, never-seen RoboDojo tasks (about 2 days).** Four arms x 150 episodes.
5. **Phase 4, LIBERO-Long (about 5 days including the adapter).** Four arms x 50 episodes.

**Gate to Stage 2:** Phase 2 finished for both open models. If neither model gains at least 5 points over its alone
arm on known tasks, stop and diagnose before spending on Stage 2. Check, in this order: tool-call validity, episodes
cut by the time budget, and where tools fail (`failed_stage`).

## Stage 1 comparisons, fixed in advance

1. `qwen4_published` vs `qwen4_alone`, known tasks (paired by configuration and layout).
2. `deepseek_published` vs `deepseek_alone`, known tasks.
3. `qwen4_published` vs `deepseek_published`, known tasks.
4. Secondary, reported with intervals only: comparisons 1 and 2 on the clean never-seen RoboDojo group and on
   LIBERO-Long.

Holm correction over comparisons 1-3. Statistics and metrics as in section 9. Add the distribution of `failed_stage`
per tool, and count calls to tools tagged "not offered" (expected 0). Place results next to the paper's
direct-reuse numbers, noting that the paper's RoboDojo layouts were development layouts.

## Stage 1 budget (projections, not measured)

| Item | Episodes | Cost |
| --- | --- | --- |
| Opus comparison videos | 2, plus up to 2 retries | Under USD 5 |
| Open-model RoboDojo episodes | 1,360 known-task + 600 never-seen-task = 1,960 | GPU only; about 330 simulator-hours, about 41 hours wall with 8 simulators in parallel |
| Open-model LIBERO-Long episodes | 200 | GPU only; small |
| GPUs for serving | | Qwen4: 2 x 80 GB (section 8). DeepSeek: the company's existing endpoint |

# Stage 2 — Reproduce the training (after the Stage 1 gate)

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

The full code is announced as "coming in two weeks" (about 2026-12-22) at github.com/robota-ai/robota, but the real
source of every harness tool and a demo release are already public (section 4.5). We start now without waiting.
Build from the facts below; treat every "not stated" item as our own recorded choice.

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
| "Stronger task-specific reference runs" | Best Opus traces per task from short task-specific runs (3 updates) |
| Full list of 42 native tools | Now published: 46 tool cards with real source (section 4.5); our own library is still grown by our consolidation step |
| Recovery count R_i, check tolerances, contact epsilon | R_i = 2 and placement tolerance 2 cm, both confirmed by the published `carry` source (`tries` default 2, `tolerance` default 2 cm); epsilon 1 cm (ours); tune on train tasks only |
| Microbenchmark start states, rollout counts | 20 start states per skill; selection on 1 episode per configuration |
| PEAR serving, context, function-calling mode | Not reused; Qwen4 settings in section 8 |
| RoboDojo commit and step limits | The company code's pinned version; the benchmark's native step limits |

Three cautions about the paper's numbers. RoboDojo results come from layouts also used during development, so 49.4% is
a development score. RoboDojo saw only pre-training (38.5%) and consolidation (49.4%); post-training was run only on
10 RoboWild tasks. And the reviser's reasoning effort is "maximum" in one section and "high" in another.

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

NVIDIA's published harness is measured in Stage 1 on the same 34 configurations and the same seed 2 layouts
(`qwen4_published`). Our rebuild (A2) is compared with that result, which separates the quality of our rebuild from
the transfer question. A0 is Stage 1's `qwen4_alone` run on known tasks; it is not run again.

## 4.5 Published Robota artifacts to fetch (Stage 1, Phase 0)

Checked 2026-12-11 from the home machine: NVIDIA has already published the real Python source of every Robota-Harness
tool (it is what the project's tools page shows behind "Click to View"), the full report with figures, and a demo
release. Not published as such: the runtime the tools call (it may be inside the demo release; Stage 1 Phase 0
checks), the training loops, the learned strategy text and the reviser prompts (full code "coming in two weeks"). We
do not wait for them.

| What | Exact location | Pin / size | Contents |
| --- | --- | --- | --- |
| Learned tool source | `https://github.com/robota-ai/robota-rsi.git`, folder `assets/code/` | `main` = `287d195962c2267b3723b88c475299d92d0ee066` (2026-12-11); tag `v1` = `d4ad6ba15f65d1d103f77152b6e2553ab230b3ed` | 46 files `<tool>.json`, one per tool card, format `{"tool": "<name>", "parts": [{"label": "...", "code": "<python source>"}]}`. Example: `carry.json` (61 KB) has parts `carry` (56 lines, the `@macro` wrapper with description and arguments) and `_carry_impl` (717 lines) |
| Same files, direct URL | `https://robota-ai.github.io/robota-rsi/assets/code/<tool>.json` | — | Identical; use if `git clone` is blocked |
| Tool catalogue | `tools.html` in the same repository, the `var TOOLS=[...]` array | — | Name, family, tag and one-line description for all 46 cards |
| Full report with figures | `assets/robota-rsi-report.pdf` in the same repository | 13 MB | The paper's figures, which we have read only as captions |
| Demo release v1 (2026-12-09) | `https://github.com/robota-ai/robota-rsi/releases/download/v1/robota-demo.tar.gz` | 38,925,215 bytes | Runnable demo: `./robota setup`; `./robota start` (needs `ANTHROPIC_API_KEY`); `robota run robodojo stack_blocks --model ...`; `robota decide ... -o train.jsonl`. Inspected 2026-12-11: holds the compiled runtime (Stage 1, "Where that runtime is") |
| | `https://github.com/robota-ai/robota-rsi/releases/download/v1/robota-preview.tar.gz` | 9,272,757 bytes | Replay-only demo: `./robota compare`, `./robota video`, `./robota run` |
| | `https://github.com/robota-ai/robota-rsi/releases/download/v1/SHA256SUMS` | 173 bytes | Checksums for both archives |
| Full code (not released yet) | `https://github.com/robota-ai/robota` | `main` = `a818d4b5d72cb2c52b99f8662c1a2ab2a335ff12`: README and images only | Check weekly; when it lands, pin the commit and compare with section 4.5 files |

Fetch (Phase 0, company machine; paths relative to the root of this repository):

```bash
mkdir -p third_party/robota_published && cd third_party/robota_published
git clone https://github.com/robota-ai/robota-rsi.git site
git -C site checkout 287d195962c2267b3723b88c475299d92d0ee066
mkdir -p release_v1 && cd release_v1
for f in robota-demo.tar.gz robota-preview.tar.gz SHA256SUMS; do
  curl -fL -O "https://github.com/robota-ai/robota-rsi/releases/download/v1/$f"
done
sha256sum -c SHA256SUMS
mkdir -p demo preview
tar -xzf robota-demo.tar.gz -C demo && tar -xzf robota-preview.tar.gz -C preview
```

Then write and run `tools/extract_robota_tools.py <site>/assets/code <site>/tools.html third_party/robota_published/tools`.
It writes one file per part, `third_party/robota_published/tools/<tool>/<label>.py`, and
`third_party/robota_published/tools/MANIFEST.json` with, per tool: family, tag and description parsed from
`tools.html`, part labels, line counts, and the SHA-256 of the source JSON. Gate: 46 tools, every part non-empty,
every `.py` parses with `ast.parse`.

Handling:

- Add `third_party/robota_published/` to `.gitignore`. The `robota-rsi` repository has no LICENSE file at the pinned
  commit, so NVIDIA's code stays on the local machine and is never committed to our repository or copied into our
  `library/`.
- The demo archives are third-party code that asks for an API key. List their contents and read the entry script
  before running anything from them, and run them only in their own directory.

Published tool list. These are 46 cards; the paper counts 42 native tools, and 4 cards run only inside other tools.
Tags are as the page gives them. The page does not define "base". Our reading is that "base" marks the starting
tools that existed before self-improvement; confirm this in the report PDF before relying on it.

| Family | Tools (tag) |
| --- | --- |
| Perception / geometry (14) | `locate` (base), `locate_all`, `observe` (base), `back_project` (base), `triangulate` (base), `heights`, `grid_cells`, `row_end`, `row_views`, `watch_order`, `wait_for_change`, `await_turn`, `wait` (base), `measure_hand` (switch) |
| Planning (7) | `reach` (not offered), `plan_to` (base), `move_ee` (base), `home` (base), `act` (base), `register_program` (base), `run_program` (base) |
| Manipulation (19) | `pick`, `grasp`, `place`, `drop_in`, `pour`, `insert`, `carry` (shared skill), `carry_both` (switch), `stand_up` (shared skill), `tip_over`, `catch` (switch), `push`, `push_to`, `push_bar`, `press`, `shut` (switch), `advance`, `parallel` (switch), `wrap_up` (not offered) |
| Verification (3) | `grip_check`, `placement_check`, `depth_check` (all "inside tools") |
| Local recovery (3) | `nudge`, `park`, `repick` (bounded recovery, "inside tools") |

How we use them. NVIDIA learned these tools on all 27 tasks, which include our 6 held-out tasks. Two consequences follow.

1. **The held-out question (Q2) stays clean.** Nothing from the published code may enter H_train. The H_train reviser
   runs in a working copy that does not contain `third_party/`. `rsi/checks.py` rejects a proposal that shares any 5
   consecutive non-blank lines with an extracted file.
2. **Primitives may follow only the base tools.** Our hand-written primitive layer (section 6) may port the tools
   tagged "base" (`locate`, `observe`, `back_project`, `triangulate`, `wait`, `plan_to`, `move_ee`, `home`, `act`,
   `register_program`, `run_program`), but only after the report confirms that these existed before self-improvement.
   Until then, write the primitives from the paper's equations. Use the published base tools only to check
   interfaces: argument names, units (the published tools use cm) and return fields.
3. **Stage 1 runs the published library as is**, inside NVIDIA's runtime, because the cards are not self-contained
   (see "The published tool code is not self-contained" in Stage 1). Every local change to that runtime is logged in
   `third_party/robota_published/PORT_NOTES.md`; that file is local and not committed.
4. **Skill comparison after Loop 2.** For each of our consolidated skills, record the closest published tool and how
   their stages, checks and retry counts differ. This is evidence for the novelty and patent comparison, not a
   tuning signal.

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
{"run_id": "...", "arm": "A2", "harness_hash": "sha256...", "model": "Qwen/Qwen4-35B-A3B", "reasoning_effort": "xhigh",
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
   runs" (paper, pre-training section: the shared-harness reviser compares each task's trace with a stronger
   task-specific run on the same layout). Controller and reviser are both Opus 5.5, so the references come from the
   same model family as the paper's. Estimated extra cost about USD 160.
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
| Reasoning | `chat_template_kwargs: {reasoning_effort: "xhigh"}` for all main arms (decided 2026-12-11); `"off"` as a separate speed run on A2 only | The paper ran base Qwen at its highest setting; `xhigh` is Qwen4's highest |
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
4. Latency: median model time per decision at reasoning `xhigh` with 4 episodes running at once, recorded. If it is
   over 30 s, the 90-minute episode budget binds before the 100-decision budget: report how often, and raise the
   number of vLLM replicas rather than lowering the reasoning setting.
5. Determinism note: record vLLM version, model revision hash, GPU type and seed for every run.

## 9. Evaluation protocol

All final scores use seed 2, layouts 0-9, with harnesses frozen and hashed before the first final episode. Every arm
sees the same layouts, so results are paired by (configuration, layout).

| Arm | Final episodes | Development episodes (not scored) |
| --- | --- | --- |
| A0 Qwen4, no harness | 0 new (reuses Stage 1 `qwen4_alone`, 340) | 0 |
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
   version; vLLM serving Qwen4; Opus API access; SAM 3 access on Hugging Face. The published artifacts, the serving
   checks and the RoboDojo pin in `configs/` are already done in Stage 1; this phase adds only what Stage 2 needs
   (SAM 3, Depth Anything 3, RoMa, cuRobo). Gate: those four load and run on one saved RoboDojo frame.
2. **Phase 1, smallest end-to-end system (about 3 days).** Adapter, perception, motion, the primitives, the controller
   loop and logging. Smoke runs: Opus with primitives only, and A0 with Qwen4, 3 episodes each on `stack_blocks`. Gate:
   episodes finish with valid logs; on 20 simulator frames, the perceived object centre is within 2 cm of ground truth
   (ground truth is read only by this test, never by tools).
3. **Phase 2, baseline.** Already done: Stage 1's `qwen4_alone` on all 34 configurations, seed 2, is A0.
4. **Phase 3, build H_train (about 7 days).** Loop 1 then Loop 2 on the 20 train tasks, Opus as practice controller.
   Gate: Opus with H_train succeeds on at least 30% of train configurations on seed 1; otherwise fix the primitives
   before going on.
5. **Phase 4, held-out answer (about 2 days).** A4 and A5. This produces the main result of the study.
6. **Phase 5, build H_all and replicate (about 7 days).** Loop 1 and Loop 2 on all 27 tasks; A1, A2, A3. Compare A2
   with Stage 1's `qwen4_published` on the same layouts.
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
| Qwen4 final episodes, A1/A2/A4 (A0 comes from Stage 1) | 770 | 0; about 130 simulator-hours, about 16 hours wall with 8 simulators in parallel |
| Loop 1 reference runs (Opus task-specific, decided 2026-12-11) | about 130 | 160 |
| Total | | about 3,500 |

Deferred post-training would add about USD 1,300 in reviser calls and about 1,900 Qwen4 episodes.

Stop rules: stop the whole study if Phase 0 shows tool-call validity below 90% even with structured output, or if A3
ends below 30% (the rebuild is too weak to test transfer).

## 11. Risks and open decisions

| Risk | Effect on the result | Mitigation |
| --- | --- | --- |
| Our rebuild is weaker than NVIDIA's harness | A small Qwen4 gain could reflect a weak harness, not weak transfer | A3 checked against 49.4%; Stage 1 measures NVIDIA's published harness on the same 34 configurations and layouts |
| NVIDIA's compiled runtime does not build on the company RoboDojo pin | Stage 1 numbers would come from another simulator version | Build on `robodojo:c3af1ac`, the core's tested version, and label every number with it |
| The compiled core sends the wrong reasoning field to vLLM | Qwen4 or DeepSeek would run at a lower reasoning setting than decided | Stage 1 Phase 0 step 6: log and, if needed, set the field in a proxy at the server |
| Published code leaks into the held-out harness | Q2 would no longer be held-out | H_train reviser never sees `third_party/`; copy check in `rsi/checks.py` (section 4.5) |
| `xhigh` reasoning is slow | Episodes hit the 90-minute budget before 100 decisions | Phase 0 check 4; more vLLM replicas, not a lower setting |
| RoboDojo version differs from the paper's | The paper (leaderboard read 2026-12-07) probably used the 2026-12-01 "Verified" release; absolute numbers may not match | Use the company code's pinned version (decided); report it next to every number; never change it mid-study |
| Qwen4 tool-call format unknown | Schema errors would count as control failures | Phase 0 check 3; structured-output fallback |
| Perception stack is heavy (SAM 3 gated, Depth Anything 3, RoMa, cuRobo) | Phase 1 could slip | If SAM 3 access is blocked, use a text-prompted open segmenter and record the change |
| Held-out set is small (7 configurations, 70 episodes) | Wide intervals | Report intervals; extend to seed 2 layouts 10-19 if the interval on comparison 2 includes 0 |
| Opus usage limits | Loops stall mid-iteration | Use API keys, not a Claude subscription, for the reviser; make every loop resumable from its ledger |
| Physics defects in kept tasks | Noise | The paper's exclusions already applied; log crash and reset failures separately from task failures |

Decided (all 2026-12-11):

- [x] RoboDojo version: the company code's pinned version.
- [x] Company scope: up to and including consolidation (Phases 0-5, arms A0-A5); post-training deferred.
- [x] Start now; do not wait for the full code release (about 2026-12-22). Fetch the already-published tool code
      (section 4.5) in Phase 0.
- [x] Qwen4 reasoning: `xhigh` for all main arms.
- [x] Loop 1 references: Opus task-specific runs, as close to the paper as possible. Nothing from AMP1 is used.
- [x] Run Stage 1 first: NVIDIA's published harness with Qwen4-35B-A3B and DeepSeek-V4.1-Flash, on the 27 tasks with
      new layouts and on never-seen tasks (RoboDojo's 15 excluded tasks, LIBERO-Long). Stage 2 starts after the
      Stage 1 gate.
- [x] Opus 5.5 in Stage 1: comparison videos only (2 tasks, 1 episode each).
- [x] DeepSeek-V4.1-Flash: `reasoning_effort` 100; use the endpoint the company already serves.
- [x] Stage 1 runs NVIDIA's compiled runtime from the demo release unchanged (inspected 2026-12-11).

No open decisions remain.

## 12. Sources

- [Robota-RSI paper, arXiv 2612.13193 (HTML)](https://arxiv.org/html/2612.13193), read in full 2026-12-11; figures
  seen only as captions
- [Robota-RSI project page](https://robota-ai.github.io/robota-rsi/),
  [native tools page](https://robota-ai.github.io/robota-rsi/tools.html),
  [blog](https://robota-ai.github.io/robota-rsi/blog.html): robot, cameras, tool names, code release note
- [robota-ai/robota-rsi repository](https://github.com/robota-ai/robota-rsi) (site, `assets/code/*.json` tool source,
  report PDF, release v1) and [robota-ai/robota](https://github.com/robota-ai/robota) (full code, not yet released);
  both checked 2026-12-11
- [Qwen4-35B-A3B model card](https://huggingface.co/Qwen/Qwen4-35B-A3B): architecture, reasoning settings, sampling
- [DeepSeek-V4.1-Flash model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash): size, reasoning effort
  1-100, sampling, prompt encoding without a chat template; read 2026-12-11
- Published tool cards, all 46 parsed 2026-12-11 from `https://robota-ai.github.io/robota-rsi/assets/code/<tool>.json`:
  source of the runtime-dependency counts in Stage 1
- [AMP1: On Agentic Manipulation Policies, arXiv 2611.09892](https://arxiv.org/html/2611.09892v1): few-shot seed
  protocol, `store_tools_in_toolbox` 0/49
- [Work plan with the prior-art comparison table](https://claude.ai/artifact/KEMgyPhj7QFFXxMSJTCPNe)
- RoboDojo 42-task catalog: `catalog/robodojo42.yaml` in this repository (from AMP1's `fewshot_best5` folder names)
