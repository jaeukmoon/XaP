# Lessons

## CHANGES (iteration 0)

Train before: general_pickup 1/5. Every failure was inside manipulate.pick_up.

What changed in skills/manipulate.py, pick_up:
- Hover is an approach only: tolerance 0.03 m, then a lower hover. Picks had stopped at hover misses of 0.013 m
  and 0.040 m (layouts 0, 2).
- Wrist re-aim: hovering above the thing, the arm's own wrist camera points at it again and x, y are corrected
  on the plane at the measured height (no control steps). Two locates of one car differed by 0.027 m.
- The pads go 0.03 m below the located top before closing (they had closed on nothing, opening 0.0).
- Two jaw directions inside one call (measured, then a quarter turn); after a failure the arm goes home, so the
  next call's locate sees the table again (layout 0 failed "could not reach a view" after a stuck arm).
- Lift goes straight up from where the jaws closed. If it falls short of lift_m, the held thing moves 0.10 m
  toward the arm's start at the same height (a far lift stopped at 0.0985 m).
- tasks/general_pickup/router.json: only pick_up, with a note. harness/ROUTER.md: no "other arm" advice; pass
  only listed arguments (the router had sent arm="left", a TypeError).

Simulator tries (one pick_up call each):
1. layout 1 shovel, no re-aim yet: success, 78 steps.
2. layout 4 car, no re-aim: both jaw directions closed on nothing, ran out of 200 steps.
3. layout 4 car, with re-aim: success, 101 steps.
4. layout 0 scissors: held (opening 0.692), wrist shift 0.022 m, but rose only 0.0985 m: fail.
5. layout 0 scissors, with pull-in lift: success, 125 steps.
6. layout 2 conch: held to the end (opening 0.41), fingers rose 0.1038 m, task not counted.
7. layout 2 conch, lift aim +0.05 m: the conch fell out (opening 0.0). Reverted to +0.02 m.
8. layout 1 shovel, final code: both jaw directions closed on nothing (opening 0.008), out of steps.
The final code is the code of tries 5, 6 and 8; with the re-aim it succeeded on layouts 0 and 4. The pull-in
lift is tested on layout 0 only.

Open problems:
- A pick that fails both directions costs about 160 control steps of 200, leaving no room for a router retry.
- Wide things (conch) are held only near the top; the lift may not count.
- Re-aim on a long thing (shovel) may pick another part than the head view did; try 8 missed, try 1 (no
  re-aim) did not.
