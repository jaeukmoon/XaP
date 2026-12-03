# Split agentic-v2: how the 42 RoboDojo tasks were assigned

Decided 2026-12-02. Per-task reasons, train donors and frontier ceilings are in `agentic-v2.csv`;
the machine-readable split is `agentic-v2.yaml`. The earlier debated version (10 train / 12 test /
14 reserve) and the debate transcripts are kept in `runs/debate/` (not tracked).

| Group | Count | Role |
|---|---|---|
| train | 24 | Two consecutive groups of 12. Each group supplies 12 mixed batches of five distinct tasks. |
| test | 10 | Main transfer score. Scored once with the frozen library, on pre-fixed layouts. |
| diagnostic | 2 | Held out like test, scored and reported separately: `hang_mugs`, `fold_clothes`. |
| excluded | 6 | Never used. |

## Selection principles

1. **Every test task has a train donor.** Each main test task shares its needed skills with at least one
   train task (see `train_donors`), so the score measures whether learned skills carry over, not whether
   the router can invent a new skill from nothing. Example: `pour_by_language` reuses pouring from
   `pour_liquid_into_cup`; the new part is choosing the target bowl from language.
2. **Near-duplicates are not test tasks.** `stack_blocks_by_language` adds little beyond `stack_blocks`,
   so it is a train task, not a test task.
3. **Unseen contact or object families are diagnostics, not test.** `hang_mugs` (handle on hook) and
   `fold_clothes` (deformable cloth) have no real donor. They are scored separately so a failure there is
   not read as "no transfer".
4. **Tasks a practiced frontier agent cannot solve are excluded.** `store_tools_in_toolbox` scored 0/49 for
   AMP1's Opus with practice; a library refined by a frontier model cannot be expected to make a 9B router
   succeed there. `insert_key` (7/50) stays in train only as the last, lowest-priority task.
5. **Five tasks were excluded at split creation because their native Windows servers failed to start.**
   On 2026-12-03 the home Windows installation passed a startup check for `make_toast`,
   `store_laptop_and_headphones`, `swap_blocks`, `press_by_number`, and `fill_egg_holder` after a
   [PhysX monitor compatibility patch](../docs/robodojo-windows-physx-monitor.patch) to RoboDojo
   `f57e163`. Each server created its task environment and answered a metadata RPC. Episode reset,
   control steps, and scores were outside this check. The CSV records eligibility at split creation.
   Existing train/test assignments still apply.
6. **Train on every other usable task.** More train tasks give more skill coverage and more donors for the
   test tasks. The core 10 are in the first group of 12. Task count, task identity and cumulative practice vary together.

## Protocol

- Use the published seed-0 corpus for all stages. Reserve train-task layouts 0-4 for practice
  and 5-9 for the paired adoption check. Test and diagnostic tasks are disjoint from train.
- The [practice schedule](agentic-v2-practice-batches.csv) fixes all 120 task/layout pairs and their order. Within each group of 12, every task appears once per pass for five passes. Each five-case batch uses distinct tasks and one frozen library version. Sol sees the five practice outcomes and their router traces together and gets one revision opportunity per batch.
- Freeze the initial library before any training observation, the 12-task library after batch 12 (60 practice episodes), and the 24-task library after batch 24 (120). First-exposure probes precede each task's first practice. Validation covers only tasks already encountered. Proposal rejection still counts toward the practice budget.
- In batches 13 through 24, Sol also receives five saved practice outcomes and trace references from a completed first-group batch. Replay assignments favor overlap in benchmark task categories among unused batches. Each first-group case is supplied once more. Replay adds zero simulator episodes. The ledger counts supplied records; it does not measure which traces Sol actually opened.
- Start all three conditions from the same pretrained Qwen Q8, RGB/proprioception interface and base tools. The zero-task seed contains generic robot I/O only, with no task profiles, historical pickup code, fitted grasp heights, stored episodes or earlier reviewer lessons. The first proposed revision uses the five practice cases in batch 1. Prior pickup experiments are historical.
- After freezing all three libraries, evaluate each on the same ten held-out tasks and ten predetermined seed-0 layouts per task (100 paired cases per library, 300 scheduled evaluations). Use the same Qwen, budgets and scoring rule, reset episode state for each case and keep the libraries frozen. Record per-task scores, calls, steps, wall time and skill use. Compare paired gains and losses at 0 to 12, 12 to 24 and 0 to 24.
- Evaluation scores/status may guide later training-method changes. Record each use; freeze a new comparison separately if the method changes. Individual skill authoring uses training observations only.
- Use head and wrist RGB, measured robot state, and fixed camera intrinsics and mounting transforms. Camera calibration is an installation-time input shared across conditions. Use it to compute rays from pixels. A single RGB pixel requires an explicit plane or additional observation to infer distance. Exclude simulator depth, masks, object poses, per-scene geometry and privileged run-time camera state.
- The historical pickup versions also assumed a fixed table height. Report that assumption for their separate dustbin transfer comparison. [AMP1's RoboDojo protocol](https://github.com/apple-aiml-research/ml-amp/blob/main/docs/robodojo.md#4-running-it) defines the reference camera condition. Keep simulator object poses, layout files and evaluator state out of skill inputs.
- For future physical testing, measure the intrinsics and the camera-to-base or camera-to-gripper transform at installation. Use the same measured values for the before and after libraries, verify image alignment at approach, and report these trials separately from the RoboDojo simulation results.

## Membership of the two training groups

First group: general_pickup, stack_blocks, classify_objects, stack_bowls, cover_blocks, insert_tubes, push_T,
sweep_blocks, pour_liquid_into_cup, match_and_pick_from_conveyor, pack_objects_into_box, imitate_sorting_sequence.

Second group: plug_in_charger, play_Xylophone, fasten_screws,
pour_balls_into_vase, arrange_largest_number, organize_table, deposit_coin, solve_equation, play_tic_tac_toe,
make_kong, stack_blocks_by_language, insert_key.
