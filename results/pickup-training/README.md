# How the pickup skills were learned

Qwen3.5-9B Q8_0 ran the robot on native RoboDojo. GPT-6.2-Sol edited skill code between evaluations in the December 4 experiments. The router weights stayed fixed. Pickup requires the object to rise more than 10 cm within 200 control steps. Wrist rise and a skill's own success flag can disagree with the evaluator. All counts below use the native decision. Dustbin is a separate transfer task.

## First pickup experiments

The earlier historical development used a different starting library. On the same five practice scenes, it went from **1/5 to 5/5** as the policy was refined to center contact using wrist RGB. Total router requests fell from **44 to 6**, vision requests from **42 to 18**. On the five scheduled validation scenes it went from zero confirmed wins to four. The final version won all four scorable validation episodes. Layout 5 failed to settle twice. The developers had consulted these validation results during refinement. Its released workspace is **fa220f061653**.

In a separate first skill-learning round, the task-naive router copied a height offset and closed in the air. Opus added a single composite pickup tool. On the paired layouts 6–9, the old and new library both scored 0/4. The new library grasped objects in three episodes and lifted them 8.8–9.3 cm. A higher lift alone did not reproduce the grasps. These results predate Sol's feedback experiments. [First-round proposal and videos](../first_task_round_1/)

## Sol first sees native Qwen traces and RGB

The task-naive seed is **a82828565b6b**. Sol received native scores, tool calls, head and wrist images. Each version faced the same five practice scenes. A separate fixed caller tested scissors and shovel. Request counts in the table are totals over five Qwen episodes, including failed calls. They count HTTP inference requests. One Qwen program can execute several skills.

| Version and change | Qwen wins / 5 | Mean score | Router requests | Vision requests | Fixed wins |
|---|---:|---:|---:|---:|---:|
| Task-naive seed | 0 | 0.00 | 29 | 116 | — |
| Composite pickup with head/wrist remeasurement at hover | 2 | 0.40 | 31 | 107 | 0/2 |
| Correct from achieved hover pose and retry an empty grip | 0 | 0.00 | 60 | 197 | 0/2 |
| Match the wrist contact point in the head view before descent | 0 | 0.00 | 22 | 94 | 0/2 |
| Unchanged third version, fresh repeat | 0 | 0.00 | 20 | 65 | — |

The first edit picked up the shell and white car. Later traces recorded missed descent tolerances and missing landmark matches. The 31 distinct episodes comprise five seed episodes reused once, 15 revised Qwen episodes, six fixed calls and five final repeats.

## Repeated Qwen practice and a fixed-caller diagnostic before each edit

This block started from the successful first pilot edit. The two columns of five wins use the same five layouts on separate, fresh simulator starts. An edit had to beat the incumbent's practice ranking to become the next parent. Revisions 2, 3 and 4 each started from revision 1. The fixed calls in each revision directory evaluated its **parent** before the edit.

| Qwen version | First / 5 | Repeat / 5 | Mean score | Router requests (10) | Vision requests (10) |
|---|---:|---:|---:|---:|---:|
| Pilot winner, measured again | 1 | 0 | 0.10 | 82 | 298 |
| Recover from missed hover using the achieved pose | 1 | 2 | 0.30 | 39 | 261 |
| Adjust closing direction using the wrist image | 0 | 1 | 0.10 | 66 | 258 |
| Correct horizontal contact immediately before descent | 1 | 2 | 0.30 | 64 | 297 |
| Rotate across the width of an elongated target | 2 | 3 | 0.50 | 61 | 239 |

The last library (**cadef3749dac**) won on scissors and the blue car in both repeats. Each of its 31 executed pickup calls used the intended target and requested lift. It missed the predeclared minimum of three wins in **each** repeat. The reserved pickup confirmation and twelve-task training did not run. [Input Sol received](evidence/repeated-pickup-author-input.txt) · [Parent-to-candidate code changes](reviewed-edits.json)

## What changed when Sol could request another simulator run

| Feedback or intervention, in order | What was observed after the change |
|---|---|
| Show RGB around the actual closing step and add empty-grip recovery | Qwen won 1/5 and 1/5. Only one of 24 closing transitions had coincided exactly with a regularly sampled feedback image in an earlier audit. |
| Give Sol a success and a failure per object, then return its own four new fixed/Qwen outcomes before the second edit | First edit lost all four hard-object trials. Frozen second edit won 1/5 and 2/5 under Qwen. |
| Replay identical successful action sequences, then test localization on matching robot poses | Both shovel and car trajectories won twice in fresh runs. New renders of matching poses shifted estimated locations by up to 2.70 cm in the tested cases. |
| Let Sol run its locator code on recorded practice images and replies | Valid fixes rose from 4/12 to 12/12 across two locator versions. Four fresh fixed skill calls with the latter all failed. |
| Feed back jaw opening, wrist pose and RGB around contact | First edit scored 0/2, final edit 0/4 fixed. On both car trials the wrist rose over 10 cm and the evaluator scored zero. |
| Let Sol choose a scene, edit and rerun Qwen | Three development attempts gave one win on scissors with the unchanged starting version. The submission lost all four fresh fixed calls. |
| Compare holding a closed jaw with lifting farther from two identical car grasps | Hold scored 0/2, extra lift 2/2. Both source grasps came from the white-car layout. |
| Give Sol the paired lift evidence and let it practice again | Three Qwen development attempts lost. The frozen edit **89bdb04936de** won both independent car calls (116 and 122 steps) and neither shovel call, for 2/4 fixed. |
| Lower the closure target on two previously empty shovel grasps | Measured closure moved down 1.96 and 1.91 cm. Both original controls and both lower grasps closed empty, scoring 0/2 in each condition. |
| Let Sol choose new Qwen trials using the closing-height evidence | A first revision missed the shovel. **f910b59c8ff6** then won with one Qwen request on the car (121 steps, 7 vision requests) and one on the shovel (154 steps, 13 vision requests). Fresh fixed calls gave 0/2 car and 1/2 shovel. No full five-layout Qwen panel was run on this version. |
| Provide nine examples of held and empty grasps across the practice objects | The first new car practice succeeded at step 114. The follow-up was interrupted before a submitted version or independent qualification. Sol had also requested a scissors trial with the same code; the controller recorded no official outcome for that request. |

The interactive regrasp revision tried a new contact after an empty closure and raised the wrist during the retry closure. The successful shovel trial moved to a different contact and closed again within a single pickup dispatch. Those two changes took effect together. Training successes from one skill and independent successes from a different skill cannot be pooled. [Sol's practice choices](sol-practice-decisions.json) · [Feedback at submission](evidence/interactive-regrasp-author-input.txt) · [Shovel miss](evidence/interactive-shovel-miss.png) · [Shovel success](evidence/interactive-shovel-success.png) · [Contact-aligned input](evidence/shovel-at-gripper-closure.png)

## Inspect the underlying logs

- [Panel totals](panel-totals.csv) groups verified episodes by study, stage, caller and content hash, with repetitions shown separately. The denominator counts eligible official scores in each group.
- [Scored episodes](episodes.csv) contains 277 unique native receipts from the historical Q8 and Sol runs included here. Each row gives the study, relative case path, caller, library hash, layout, steps, score, request counts and SHA-256 of the original native receipt. Empty fields indicate unavailable instrumentation. The early Opus comparison is documented separately above.
- [Unscored attempts](unscored-attempts.csv) lists 32 recorded attempts with missing or ineligible official outcomes. Some failures happen before an episode ID is assigned.
- [Router turns](router-turns.jsonl) contains 1,178 recorded decisions from the scored episodes. Join on episode_id to inspect the invoked tools, dispatched skills, arguments and control-step boundaries. Older logs can lack dispatch detail.
- [Edit history](reviewed-edits.json) covers 28 revision records, with exact code and prompt diffs when content changed. [Interactive decisions](sol-practice-decisions.json) records the 13 practice/submit actions persisted by the dialogue controller. The two author-input packets retain the recorded feedback text with machine-local path prefixes removed.
- The controlled diagnostic logs record [identical-command replays](same-commands.json), [post-grasp lift pairs](paired-postgrasp-lift.json), and [shovel closing-height pairs](paired-shovel-closing-height.json). These branches belong to their own comparisons and are excluded from the five-scene Qwen averages.
