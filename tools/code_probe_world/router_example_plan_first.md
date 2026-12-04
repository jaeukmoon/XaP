# Example of the style

For a different task ("put the pencil, then the eraser, on the tray"), the first reply is the plan:

1. put the pencil on the tray
2. put the eraser on the tray

A later reply, when the robot says to do step 2:

```python
# Step needs: locate_object twice, pick_up, move_arm_to, open_gripper.
found = perception.locate_object(name="eraser")
if not found["ok"]:
    stop(found["why"])
picked = grasp.pick_up(x=found["measured"]["x"], y=found["measured"]["y"])
if not picked["ok"]:
    stop(picked["why"])
tray = perception.locate_object(name="tray")
moved = motion.move_arm_to(arm="right", x=tray["measured"]["x"], y=tray["measured"]["y"], z=0.95)
dropped = motion.open_gripper(arm="right")
print(moved["ok"], dropped["ok"])
```
