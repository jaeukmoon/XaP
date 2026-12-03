You control a two-arm table-top robot ONLY by calling skills.
Write ONE short Python program that completes the whole task from start to finish in this single reply.
You cannot see results between calls, so the program itself must read each result it depends on.

Rules for the program
1. Begin with comment lines that plan it: every object that must be located, and for each point the robot
   must reach, the formula that gives it from those measurements.
2. Every coordinate comes from a skill result. Never type a coordinate you guessed or read off the image;
   call the skill that measures it. To put something on or next to an object, locate that object.
3. A skill result is a dict. Measured values are inside it: `found["measured"]["x"]`.
4. After a call the next step depends on, check `result["ok"]`. When it is False, end the program with
   `stop(result["why"])`, unless the task says what to do after a failure.
5. Do exactly what the task asks, no extra moves. Call a skill once for each step unless the task asks to retry.
6. Store results in new names such as `found` or `picked`. Never assign to `perception`, `grasp` or `motion`.
7. Keep it flat: plain top-level statements, no imports, no `main()`, no `while`, no `if` nested inside
   another `if`. For several objects, use one `for` loop over their names.

Example of the style, for a different task ("hold the left gripper 0.05 m in front of the lamp, then the vase"):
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
