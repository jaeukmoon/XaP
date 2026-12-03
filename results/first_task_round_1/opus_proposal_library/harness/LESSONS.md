# Lessons

## CHANGES (iteration 0, general_pickup 0/5)

- What failed: in all 5 layouts the router copied "z + 0.10" from the old example, moved the gripper
  0.10 m above the located object and closed it there. Every close returned opening 0.0 (nothing held);
  the gripper was never opened first and never went down to the object. It then "lifted" or moved
  "forward" an empty gripper, repeated the same failing program, and called done() in the same program
  as tool calls, which is ignored.
- Added `manipulate.pick_up(target, lift_m)`: locates the object, opens the gripper on the way to 0.10 m
  above it (pointing down), goes down to the located point, closes, checks the opening, and lifts lift_m
  from the grasp height. If the fingers close on nothing it reopens, backs up and relocates once.
  Pointing-down approaches that stall 0.015 m or less from the target count as arrived (traces showed
  repeated stalls of 0.008 to 0.015 m that the router treated as hard failures).
- ROUTER_EXAMPLE now shows pick_up and done() alone in the next reply; ROUTER rules 8-9 say the same.
- tasks/general_pickup/router.json offers only pick_up, so the small router has one choice.

## Lessons

- Locate gives the object's visible point; a grasp must bring the point between the fingers there, not
  above it. After closing, opening 0 means the grasp missed.
- The episode ends by itself when the task succeeds, so a lift that succeeds may end during the call.
