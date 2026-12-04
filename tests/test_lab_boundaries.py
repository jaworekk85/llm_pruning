"""The reusable core must not depend on any project application (AGENTS.md, rules 1-2)."""
import ast
from pathlib import Path

CORE = Path(__file__).resolve().parents[1] / "src" / "llm_pruning"
PROJECT_MARKERS = ("icml2027", "iccv", "ijcai", "ijcnn")


def test_core_never_imports_experiments_or_names_a_project():
    problems = []
    for path in sorted(CORE.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            problems += [f"{path.name}: imports {n}" for n in names if n.split(".")[0] in {"experiments", "configs"}]
        text = path.read_text(encoding="utf-8").lower()
        problems += [f"{path.name}: mentions {m}" for m in PROJECT_MARKERS if m in text]
    assert not problems, "Core depends on a project application:\n" + "\n".join(problems)
