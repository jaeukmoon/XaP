## CHANGES

- Added one described-object pickup call that handles hover, fresh head and active wrist localisation, descent, closure and vertical lift.
- Practice showed that closing at hover left the gripper empty, and some initial sightings shifted between views. Descend only after matching fresh RGB observations and check for a held object and visual motion before reporting completion.
