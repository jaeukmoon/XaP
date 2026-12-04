# Example of the style

For a different task ("hold a gripper, pointing down, 0.10 m above the mug"):

```python
# Plan: locate the mug; with the arm nearest to it go to (its x, its y, its z + 0.10).
found = measure.locate(target="the mug")
if not found["ok"]:
    stop(found["why"])
x, y, z = found["measured"]["point"]
moved = robot_io.move_arm(arm=found["measured"]["nearest_arm"], x=x, y=y, z=z + 0.10, pointing="down")
if not moved["ok"]:
    stop(moved["why"])
print("above the mug")
```
