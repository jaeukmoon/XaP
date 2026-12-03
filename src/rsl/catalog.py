"""The fixed RoboDojo task catalog."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CATALOG_PATH = ROOT / "catalog" / "robodojo42.yaml"


def load_catalog(path=CATALOG_PATH):
    """Return {category: [task, ...]} and fail closed on duplicates or a wrong task count."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    tasks = [task for members in data.values() for task in members]
    if len(tasks) != len(set(tasks)):
        raise ValueError("Catalog lists a task twice")
    if len(tasks) != 42:
        raise ValueError(f"Expected 42 RoboDojo tasks, found {len(tasks)}")
    return data


def all_tasks(catalog=None):
    catalog = catalog or load_catalog()
    return [task for members in catalog.values() for task in members]


def category_of(task, catalog=None):
    catalog = catalog or load_catalog()
    for category, members in catalog.items():
        if task in members:
            return category
    raise KeyError(f"Unknown RoboDojo task: {task}")
