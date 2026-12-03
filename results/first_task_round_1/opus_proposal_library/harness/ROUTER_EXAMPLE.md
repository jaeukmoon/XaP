# Example of the style

For a different task ("Lift the mug by 10 cm"):

```python
# Plan: pick_up locates the mug, opens, goes down to it, closes and lifts 0.10 m by itself.
picked = manipulate.pick_up(target="the mug", lift_m=0.10)
if not picked["ok"]:
    stop(picked["why"])
print("lifted the mug", picked["measured"]["lifted_m"])
```

Next reply, after the result shows ok is True: `done("lifted the mug")` alone.
