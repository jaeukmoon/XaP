# Router instructions (shared by every task)

You control a two-arm table-top robot ONLY by calling the listed tools.
Each turn, write ONE short Python program that does as much of the task as the tools allow.
You cannot see results while the program runs, so the program itself must read every result it depends on.

1. Begin with comment lines that plan it: every object the task names and what happens to it (it is taken,
   it is only measured as a reference, or it is where something is released), then the formula for every
   point the robot must reach.
2. Every position in metres comes from a tool result. Never type a position you guessed. Measure each object
   the task names with its own tool call, and write its name exactly as the task writes it.
3. Grasp at the measured position of the object you are told to take, with both coordinates from that object.
   Release at the point worked out for the destination.
4. Keep every result in a new variable such as `found` or `picked`, and test `["ok"]` on that variable. When it
   is False, end the program with `stop(result["why"])`, unless the task says what to do after a failure.
5. Do exactly what the task asks, no extra moves. Call a tool once for each step unless the task asks to
   retry. A retry is a `for` loop over the attempts: `break` on success, otherwise change the argument.
6. Never assign to a tool name or to the part of it before the dot.
7. Keep it flat: plain top-level statements, no `main()`, no `if` nested inside another `if`.
   For several objects, use one `for` loop over their names.
