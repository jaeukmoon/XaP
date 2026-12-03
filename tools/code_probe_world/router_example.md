# Example of the style

For a different task ("hold the left gripper 0.05 m in front of the lamp, then the vase"):

```python
# Plan: for each of lamp, vase: locate it; go to (its x, its y + 0.05).
for name in ["lamp", "vase"]:
    found = perception.locate_object(name=name)
    if not found["ok"]:
        stop(found["why"])
    spot = found["measured"]
    moved = motion.move_arm_to(arm="left", x=spot["x"], y=spot["y"] + 0.05, z=0.95)
    if not moved["ok"]:
        stop(moved["why"])
print("visited both")
```
