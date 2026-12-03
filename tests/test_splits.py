from pathlib import Path

import pytest

from rsl import splits
from rsl.catalog import all_tasks, load_catalog


def test_catalog_has_42_tasks_in_five_dimensions():
    catalog = load_catalog()
    assert len(all_tasks(catalog)) == 42
    assert {k: len(v) for k, v in catalog.items()} == {
        "generalization": 12, "memory": 6, "precision": 8, "long_horizon": 8, "open": 8}


def test_stratified_split_covers_every_category_and_is_reproducible():
    a = splits.stratified("s", 0.3, seed=0)
    b = splits.stratified("s", 0.3, seed=0)
    assert a.train == b.train and a.test == b.test
    assert sorted(a.train + a.test) == sorted(all_tasks())
    for members in load_catalog().values():
        assert any(t in a.test for t in members) and any(t in a.train for t in members)
    assert splits.stratified("s", 0.3, seed=1).test != a.test


def test_holdout_category_tests_one_dimension():
    split = splits.holdout_category("h", "memory")
    assert sorted(split.test) == sorted(load_catalog()["memory"])
    assert len(split.train) == 36


def test_invalid_splits_fail_closed(tmp_path):
    with pytest.raises(ValueError, match="both"):
        splits.explicit("x", ["make_kong"], ["make_kong"])
    with pytest.raises(ValueError, match="Unknown"):
        splits.explicit("x", ["not_a_task"], ["make_kong"])
    split = splits.explicit("x", ["make_kong"], ["swap_blocks"])
    split.corpora["gate"] = split.corpora["learn"]
    with pytest.raises(ValueError, match="layouts overlap"):
        split.validate()


def test_reserve_diagnostic_and_excluded_are_checked():
    split = splits.explicit("x", ["make_kong"], ["swap_blocks", "cover_blocks"])
    split.reserve, split.diagnostic, split.excluded = ["build_tower"], ["hang_mugs"], ["make_toast"]
    split.validate()
    split.reserve = ["make_kong"]
    with pytest.raises(ValueError, match="train and reserve"):
        split.validate()
    split.reserve, split.diagnostic = [], ["cover_blocks"]
    with pytest.raises(ValueError, match="test and diagnostic"):
        split.validate()


def test_diagnostic_tasks_count_as_held_out_for_leakage(tmp_path):
    from rsl.library import check
    split = splits.explicit("x", ["make_kong"], ["swap_blocks"])
    split.diagnostic = ["fold_clothes"]
    assert split.validate().held_out == ["swap_blocks", "fold_clothes"]
    for part in ("harness", "skills", "tasks"):
        (tmp_path / part).mkdir()
    (tmp_path / "harness" / "LESSONS.md").write_text("fold_clothes needs two hands\n")
    assert any("fold_clothes" in p for p in check(tmp_path, split.train, split.held_out))


def test_agentic_v2_split_covers_all_42_tasks():
    split = splits.load_split(Path(__file__).resolve().parents[1] / "splits" / "agentic-v2.yaml")
    assert set(split.corpora.values()) == {"robodojo-seed0"}
    assert split.gate_layout_start == 5
    groups = split.train + split.test + split.diagnostic + split.excluded
    assert sorted(groups) == sorted(all_tasks())
    assert (len(split.train), len(split.test), len(split.diagnostic), len(split.excluded)) == (24, 10, 2, 6)
    assert set(split.diagnostic) == {"hang_mugs", "fold_clothes"}


def test_split_round_trips_through_yaml(tmp_path):
    split = splits.stratified("s", 0.25, seed=3)
    split.save(tmp_path / "s.yaml")
    loaded = splits.load_split(tmp_path / "s.yaml")
    assert loaded == split
