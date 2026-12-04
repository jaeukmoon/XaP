# Example of the style

For a different task ("hold a gripper, pointing down, 0.10 m above the mug, then above the plate"), the first reply is the plan:

1. hold a gripper 0.10 m above the mug
2. hold a gripper 0.10 m above the plate

A later reply, when the robot says to do step 2:

```python
# Step needs: locate, then move_arm.
found = measure.locate(target="the plate")
if not found["ok"]:
    stop(found["why"])
x, y, z = found["measured"]["point"]
moved = robot_io.move_arm(arm=found["measured"]["nearest_arm"], x=x, y=y, z=z + 0.10, pointing="down")
print(moved["ok"], moved["why"])
```
