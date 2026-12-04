# Example of the style

For a different task ("put the pencil and all the erasers in the box"), the first reply is the plan:

1. pick up the pencil and put it in the box
2. REPEAT: pick up an eraser and put it in the box

A later reply, when the robot says to do step 2:

```python
# Step needs: pick_up, then put_in.
picked = manipulate.pick_up(target="an eraser")
if not picked["ok"]:
    stop(picked["why"])
dropped = manipulate.put_in(container="the box")
print(dropped["ok"], dropped["why"])
```
