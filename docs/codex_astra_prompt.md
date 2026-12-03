# Historical pickup pilot prompt

The following prompt belongs to the earlier pickup-only pilot. For the current 0-, 12- and 24-task study follow `splits/agentic-v2.md` and the active native config.

# Prompt for Codex (GPT-6 Astra): build the baseline skill library

Start Codex in the repo folder with GPT-6 Astra at max reasoning, for example:

```
cd C:\Users\tube1\Desktop\Github\robodojo-skill-learning
codex --model gpt-6-astra -c model_reasoning_effort="max"
```

(`gpt-6.2-astra` is not available to this ChatGPT account in Codex; `gpt-6-astra` is.)

Then paste the prompt below.

---

You are the frontier skill builder for a robot-learning experiment. Work in
`C:\Users\tube1\Desktop\Github\robodojo-skill-learning` on this Windows PC (RTX 3090).

Read these first, in order:
1. `HANDOFF.md`: current state, paths, verified facts, commands, next steps.
2. `AGENTS.md`: rules for this repo.
3. `README.md`: architecture (splits, library, learning loop, native backend).
4. `splits/agentic-v2.md` and `splits/agentic-v2.csv`: train/test/diagnostic/excluded tasks with per-task reasons.
5. `docs/work_plan_cheap_model_frontier_skills.pdf`: the research plan (why a cheap router plus frontier-written skills).
6. Code you will build on: `src/rsl/native/robot.py` (robot API), `src/rsl/native/program.py` (router episode loop),
   `library/skills/{camera,perception,grasp,motion,contract}.py`, `library/harness/{ROUTER,LESSONS}.md`,
   `tools/skill_session.py`.

Goal: build the BASELINE library from the train task `general_pickup` only, so that the local Qwen3.5-9B router
reliably solves it, then freeze it. Instruction format: "Pick up the <target> by 10 cm."; success = the named object
lifted 10 cm; the step limit is only 200 control steps (25 Hz).

Steps:
1. Assets are already downloaded, verified (0 problems) and linked. Just confirm that
   `C:/AI/robodojo/RoboDojo-f57e163/Assets/Eval_Layout/RoboDojo/arx_x5/0/` contains general_pickup files and that
   `config/native-qwen9b.local.yaml` has `simulator.source: C:/AI/robodojo/RoboDojo-f57e163`.
2. Start the Qwen server ("Start the router model" in `HANDOFF.md`) and check `/health`.
3. Probe the existing skills in the real simulator with `tools/skill_session.py` on general_pickup, corpus
   robodojo-seed0, layouts 0-4. Inspect the saved PNGs and `session.json`: does `perception.locate_object` hit the
   object, does the arm reach the top-down approach within the step budget, does the gripper hold the object, does
   RoboDojo report success.
4. Improve the skills from what you observe: grasp height and approach for different object sizes, speed within
   200 steps, arm choice, re-locating with a wrist camera if needed, and `why` messages a small router can act on.
   Keep skills general (no object-name special cases), keep the `{ok, measured, why}` contract, and keep the unit
   tests passing (`.venv/Scripts/python -m pytest -q`); add tests for new logic.
5. Run full episodes with the Qwen router (`.venv/Scripts/rsl episode ...`) on seed0 practice layouts 0-4. Tighten
   `library/harness/ROUTER.md` if the router misuses tools.
6. When practice works reliably, measure on robodojo-seed0 layouts 5-9 of general_pickup. Keep test and diagnostic tasks held out.
   Then copy `library/` to `runs/pickup-rgb-no-calibration/library`, record `rsl.library.version(...)`, and stop.
   The router may revise short, episode-local skill-call cells. Keep its action interface identical for
   all compared libraries. The subsequent sequential training order and paired first-exposure evaluation
   are specified in HANDOFF.md.

Rules:
- Use AMP1's RoboDojo visual input condition: head and wrist RGB plus measured joint, gripper and end-effector state. Never provide depth, ground-truth masks, scene geometry, or camera intrinsics or extrinsics from configuration, simulation, or older libraries. Geometry and calibration may be estimated from allowed observations. Use identical inputs and tools before and after learning.
- The frozen pickup baseline also used joint state, end-effector poses and gripper opening inside skills, plus fixed camera geometry and table height. Report these inputs explicitly. Never read simulator object poses, layout JSON files or evaluator state.
- Never name a test or diagnostic task anywhere in `library/` (`rsl check --split splits/agentic-v2.yaml --library library`).
- Do not modify `C:/Users/tube1/Desktop/Github/harnesswam-review-comparison`.
- Do not commit, push, create a remote, or download large files without asking the user.
- Each run output directory must be new.

Report to the user in Korean, plainly (no tables or ASCII diagrams; the user reads on a phone): what you changed,
per-layout results (success, steps used, router calls), the separate success rates on seed0 practice and validation layouts, what still fails and why,
and the frozen library path and version.
