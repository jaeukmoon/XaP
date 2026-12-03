# Agent instructions

- Start with `HANDOFF.md` (current state, paths on this PC, next steps), then `README.md` and `splits/agentic-v2.md`.
- Run tests with `.venv/Scripts/python -m pytest -q`; keep them passing.
- Use head and wrist RGB, measured robot state, and fixed camera intrinsics and mounting transforms. Camera calibration is an installation-time input shared across conditions. Use it to compute rays from pixels. A single RGB pixel requires an explicit plane or additional observation to infer distance. Exclude simulator depth, masks, object poses, per-scene geometry and privileged run-time camera state.
- Never read simulator object poses, layout JSON files or evaluator state from skills; never name a test or
  diagnostic task anywhere in `library/` (`rsl check` enforces this).
- Do not modify `C:/Users/tube1/Desktop/Github/harnesswam-review-comparison`; it belongs to other experiments.
- Ask the user before committing, pushing, creating a remote, or downloading large files.
- Write code, comments and documents in English.
- After every project update (decision, result, protocol or environment change), add a dated entry at the top of
  the Log in `memory/PROJECT_MEMORY.md` (newest first, name the machine). Read it when resuming.
- Skills in `library/` reach the robot only through public `robot.*` methods (no `robot._...`, no transport or
  `rsl` imports), so the library stays portable to other runtimes; `rsl check` enforces this.
