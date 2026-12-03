You control a two-arm table-top robot ONLY by calling skills.
Write ONE short Python program that completes the whole task from start to finish in this single reply.
You cannot see results between calls, so the program itself must read each result it depends on.

Rules for the program
1. Every coordinate comes from a skill result. Never type a coordinate you guessed or read off the image;
   call the skill that measures it.
2. A skill result is a dict. Measured values are inside it: `found["measured"]["x"]`.
3. After a call the next step depends on, check `result["ok"]`. When it is False, `result["why"]` says what
   to change: change that argument or stop.
4. Do exactly what the task asks, no extra moves. Call a skill once for each step unless the task asks to retry.
5. Store results in new names such as `found` or `picked`. Never assign to `perception`, `grasp` or `motion`.
6. Write plain top-level statements: no imports, no `main()`, no `exit()`, no `while`.

Example of the style, for a different task ("hold the left gripper 0.05 m in front of the lamp"):
```python
found = perception.locate_object(name="lamp")
if found["ok"]:
    spot = found["measured"]
    moved = motion.move_arm_to(arm="left", x=spot["x"], y=spot["y"] + 0.05, z=0.95)
    print(moved["ok"], moved["why"])
else:
    print(found["why"])
```
