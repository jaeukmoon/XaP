"""The learned artifact: shared skills, a shared markdown harness, and per-task router profiles.

Layout of a library directory:
  harness/*.md          shared instructions every router episode reads (system prompt, lessons)
  skills/*.py           shared skills on the public Robot API; each returns {ok, measured, why}
  tasks/<task>/router.json   per-task tool list and short note for the router (train tasks only)
"""
import ast
import hashlib
import json
from pathlib import Path
import py_compile
import re
import shutil

PARTS = ("harness", "skills", "tasks")
PROFILE_KEYS = ("note", "tools")


def files(root):
    root = Path(root)
    return sorted(p for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts)


def version(root):
    """Content hash over relative paths and bytes; identical libraries share a version."""
    digest = hashlib.sha256()
    # Published snapshots use Windows path order. Reproduce it on case-sensitive hosts.
    paths = files(root)
    for path in sorted(paths, key=lambda p: tuple(part.casefold() for part in p.relative_to(root).parts)):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()[:12]


def snapshot(source, destination, allowed_tasks):
    """Copy the library with only the allowed tasks' profiles. The destination must not exist."""
    source, destination = Path(source), Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    for part in ("harness", "skills"):
        shutil.copytree(source / part, destination / part, ignore=shutil.ignore_patterns("__pycache__"))
    (destination / "tasks").mkdir(parents=True)
    for path in (source / "tasks").iterdir():
        if path.is_file():
            shutil.copy2(path, destination / "tasks" / path.name)
    for task in allowed_tasks:
        if (source / "tasks" / task).is_dir():
            shutil.copytree(source / "tasks" / task, destination / "tasks" / task)
    return destination


# Skills reach the robot only through the public Robot API, so the same library can run on another
# runtime (for example an adapter over AMP) without edits.
FORBIDDEN_IMPORTS = {"rsl", "socket", "subprocess", "msgpack", "urllib", "requests", "http", "ctypes",
                     "multiprocessing", "pickle"}


def portability_problems(path, relative):
    """Direct backend access in one skill file: private attributes of `robot` or transport imports."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except SyntaxError:
        return []  # reported by the compile check
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr.startswith("_") and not node.attr.startswith("__"):
            base = node.value
            while isinstance(base, (ast.Attribute, ast.Call, ast.Subscript)):
                base = base.func if isinstance(base, ast.Call) else base.value
            if isinstance(base, ast.Name) and base.id == "robot":
                found.append(f"{relative}:{node.lineno} uses private attribute .{node.attr}; use the public Robot API")
        names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                 else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
        for name in names:
            if name.split(".")[0] in FORBIDDEN_IMPORTS:
                found.append(f"{relative}:{node.lineno} imports {name}; skills must not talk to the backend directly")
    return found


# Size limits, in the spirit of a memory index: growth has to pay for itself. The reviewer decides what
# to merge or retire; this check only refuses a library that is over the limit. Nothing is lost by
# retiring: every accepted library is kept under the run directory.
MAX_ROUTER_TOOLS = 10      # a small router chooses reliably only among a few tools
MAX_HARNESS_CHARS = 6000   # every router turn reads all of harness/*.md


def router_tools(root):
    """Names the router can call: public top-level functions in skills/*.py whose first parameter is robot."""
    names = []
    for path in sorted((Path(root) / "skills").glob("*.py")):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError:
            continue  # reported by the compile check
        names += [f"{path.stem}.{node.name}" for node in tree.body
                  if isinstance(node, ast.FunctionDef) and not node.name.startswith("_")
                  and node.args.args and node.args.args[0].arg == "robot"]
    return names


def size_problems(root):
    tools = router_tools(root)
    harness = sum(len(path.read_text(encoding="utf-8", errors="replace"))
                  for path in (Path(root) / "harness").glob("*.md"))
    found = []
    if len(tools) > MAX_ROUTER_TOOLS:
        found.append(f"the router would see {len(tools)} tools (limit {MAX_ROUTER_TOOLS}): merge skills that overlap, "
                     f"or start a name with an underscore so that only other skills can call it")
    if harness > MAX_HARNESS_CHARS:
        found.append(f"harness/*.md is {harness} characters (limit {MAX_HARNESS_CHARS}); every router turn reads all "
                     f"of it: merge or drop lessons")
    return found


def check(root, train, test):
    """Static checks a proposal must pass before any simulation. Returns a list of problems."""
    root = Path(root)
    problems = size_problems(root) if (root / "skills").is_dir() and (root / "harness").is_dir() else []
    for part in PARTS:
        if not (root / part).is_dir():
            problems.append(f"missing directory {part}/")
    for path in files(root):
        relative = path.relative_to(root)
        if relative.parts[0] not in PARTS:
            problems.append(f"file outside the library parts: {relative.as_posix()}")
        if path.suffix == ".py":
            try:
                py_compile.compile(str(path), doraise=True, cfile=str(root / ".pycheck.pyc"))
            except py_compile.PyCompileError as exc:
                problems.append(f"{relative.as_posix()} does not compile: {exc.msg.strip().splitlines()[-1]}")
            if relative.parts[0] == "skills":
                problems += portability_problems(path, relative.as_posix())
        if path.suffix in (".py", ".md", ".json", ".txt", ".yaml"):
            text = path.read_text(encoding="utf-8", errors="replace")
            named = [task for task in test if re.search(rf"\b{re.escape(task)}\b", text)]
            if named:
                problems.append(f"{relative.as_posix()} names held-out tasks {named}")
    (root / ".pycheck.pyc").unlink(missing_ok=True)
    tasks_dir = root / "tasks"
    if tasks_dir.is_dir():
        for task_dir in sorted(p for p in tasks_dir.iterdir() if p.is_dir()):
            if task_dir.name not in train:
                problems.append(f"profile for a task outside the train split: {task_dir.name}")
                continue
            profile = task_dir / "router.json"
            if not profile.is_file():
                problems.append(f"tasks/{task_dir.name} has no router.json")
                continue
            try:
                data = json.loads(profile.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                problems.append(f"tasks/{task_dir.name}/router.json is not JSON: {exc}")
                continue
            missing = [key for key in PROFILE_KEYS if key not in data]
            if missing or not isinstance(data.get("tools"), dict):
                problems.append(f"tasks/{task_dir.name}/router.json needs {list(PROFILE_KEYS)} with tools as an object")
    return problems


def changed_files(before, after):
    """Relative paths added, removed or modified between two library directories."""
    before, after = Path(before), Path(after)
    old = {p.relative_to(before).as_posix(): p.read_bytes() for p in files(before)}
    new = {p.relative_to(after).as_posix(): p.read_bytes() for p in files(after)}
    return sorted(k for k in old.keys() | new.keys() if old.get(k) != new.get(k))
