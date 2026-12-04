from pathlib import Path

from rsl.library import version


def test_published_library_hashes():
    root = Path(__file__).resolve().parents[1] / "bundles" / "pickup"
    for name, expected in {
        "untrained": "a82828565b6b",
        "sol-repeated-pickup": "cadef3749dac",
        "sol-regrasp": "f910b59c8ff6",
        "historical-pickup": "fa220f061653",
    }.items():
        assert version(root / name) == expected
