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
