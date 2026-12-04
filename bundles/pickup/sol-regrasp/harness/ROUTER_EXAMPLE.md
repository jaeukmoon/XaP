# Example

For "pick up the mug by 10 cm":

```python
# Pick up the described mug and lift it vertically by 10 cm.
picked = manipulate.pick_up(target="the mug", lift_m=0.10)
if not picked["ok"]:
    stop(picked["why"])
print(picked["why"])
```
