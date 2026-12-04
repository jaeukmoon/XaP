Per-task router profiles live in `tasks/<task>/router.json` with keys `note` and `tools`.
Only train tasks of the active split may have one; the static check rejects any other.
