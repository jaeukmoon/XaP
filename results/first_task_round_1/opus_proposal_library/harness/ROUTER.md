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
6. Store results in new names such as `found` or `picked`.
7. Keep it flat: plain top-level statements, no imports, no `main()`, no `while`, no `if` nested inside
   another `if`. For several objects, use one `for` loop over their names.
8. To pick up or lift an object, call `manipulate.pick_up` once. Do not build a grasp from `move_arm` and
   `set_gripper`: closing the gripper above an object grabs nothing.
9. `done(...)` works only alone, in a reply after a result showed the task is complete.
