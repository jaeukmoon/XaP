"""Automatic adoption: a proposal replaces the library only if it passes static checks and does
not get worse on fresh gate episodes of the train tasks."""
from dataclasses import asdict, dataclass

from .backends import success_by_task


@dataclass
class Verdict:
    accepted: bool
    reason: str
    baseline: dict
    candidate: dict

    def to_json(self):
        return asdict(self)


def compare(baseline_results, candidate_results, max_task_drop=1, require_gain=False):
    base, cand = success_by_task(baseline_results), success_by_task(candidate_results)
    if set(base) != set(cand):
        return Verdict(False, "baseline and candidate were run on different tasks", base, cand)
    if any(base[task][1] != cand[task][1] for task in base):
        return Verdict(False, "baseline and candidate have different episode counts", base, cand)
    base_total = sum(w for w, _ in base.values())
    cand_total = sum(w for w, _ in cand.values())
    drops = {task: base[task][0] - cand[task][0] for task in base if base[task][0] - cand[task][0] > max_task_drop}
    if drops:
        return Verdict(False, f"tasks dropped by more than {max_task_drop}: {drops}", base, cand)
    if cand_total < base_total or (require_gain and cand_total == base_total):
        return Verdict(False, f"total successes {cand_total} vs baseline {base_total}", base, cand)
    return Verdict(True, f"total successes {cand_total} vs baseline {base_total}", base, cand)
