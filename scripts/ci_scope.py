"""Select conservative PR checks from the actual merge checkout, defaulting to full CI."""

import json
import os
from pathlib import Path
import re
import subprocess

from scripts.check_lean_test_vectors import GENERATORS
from scripts.run_math_reference_ci import REGEN, parts
from tests.conftest import math_reference_files


ROOT = Path(__file__).resolve().parents[1]
FULL = dict(full=True, docs=True, math=True, lean=True, proof=True)
CATALOG = "tests/test_waveform_definitions.py"
# The PhenomD authority also produces theorems, so edits there require full CI.
VECTOR_SCRIPTS = {
    f"scripts/{name}.py" for name in GENERATORS
    if name.startswith(("lean_phenom", "lean_xas_")) and name != "lean_phenomd_authority"
} | {"scripts/check_lean_test_vectors.py", "scripts/phenom_test_vectors.py"}


def vector_tests(inventory, paths):
    """D and HM share a carrier. XAS uses its own tables and the common reader."""
    shared = "scripts/phenom_test_vectors.py" in paths
    prefixes = ["tests/test_lean_waveform_authority", "tests/test_lean_xas_hm_authority"]
    if shared or any("phenomd" in path or "phenomhm" in path for path in paths):
        prefixes.extend(("tests/test_imrphenomd", "tests/test_imrphenomhm", "tests/test_phenomd_",
                         "tests/test_phenomhm_", "tests/test_lean_phenom", "tests/test_lean_hm_"))
    if shared or any("xas" in path for path in paths):
        prefixes.extend(("tests/test_imrphenomxas", "tests/test_lean_xas_"))
    return {REGEN} | {f for f in inventory if f.startswith(tuple(prefixes))}


def consumers(edited, inventory):
    """Follow test helper imports, including imports inside Python snippets."""
    if not edited:
        return set()
    sources = {p.relative_to(ROOT).as_posix(): p.read_text()
               for p in (ROOT / "tests").rglob("*.py")
               if p.name not in {"test_ci_scope.py", "test_forgejo_scope.py"}}
    result = set(edited)
    pending = list(result)
    while pending:
        stem = Path(pending.pop()).stem
        for name, text in sources.items():
            if name not in result and stem in text:
                if name not in inventory:
                    return None  # A binary oracle or other suite also uses this helper.
                result.add(name)
                pending.append(name)
    return result


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def green_parent(event):
    """Only reuse a successful check of the same PR on top of the current base."""
    before = event.get("before", "")
    pr = event["pull_request"]
    if (event["action"] != "synchronize" or not re.fullmatch("[a-f0-9]{40}", before)
            or pr["head"]["repo"]["id"] != event["repository"]["id"]):
        return False
    try:
        # A force push, base advance or shallow history needs the entire PR diff.
        git("merge-base", "--is-ancestor", pr["base"]["sha"], before)
        git("merge-base", "--is-ancestor", before, pr["head"]["sha"])
        repo = event["repository"]["full_name"]
        result = subprocess.check_output([
            "gh", "api", f"repos/{repo}/actions/workflows/ci.yml/runs?event=pull_request&head_sha={before}",
        ], timeout=15)
        for run in json.loads(result)["workflow_runs"]:
            if (run["head_sha"] == before and run["head_repository"]["id"] == event["repository"]["id"]
                    and any(p["id"] == pr["id"] for p in run["pull_requests"])):
                return run["conclusion"] == "success" and run["status"] == "completed"
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError):
        print("Previous successful CI could not be established. Checking the entire PR.")
    return False


def changed_files(event):
    pr = event["pull_request"]
    base = pr["base"]["sha"]
    # Check both parents of GitHub's merge commit before trusting the event.
    parents = git("rev-parse", "HEAD^1", "HEAD^2").decode().splitlines()
    if parents != [base, pr["head"]["sha"]]:
        return set()
    incremental = green_parent(event)
    start = event["before"] if incremental else base
    label = "previous successful PR head" if incremental else "base of the entire PR"
    print(f"Comparing the merge tree with the {label} ({start}).")
    return changed_since(start)


def changed_since(start):
    """Compare committed trees without relying on event lists truncated by a forge."""
    diff = git("diff", "--name-status", "--no-renames", "-z", start, "HEAD", "--")
    parts = diff.decode().split("\0")[:-1]
    # A rename is a delete plus an add. A deleted file can hide a dependency.
    if any(status not in ("A", "M") for status in parts[::2]):
        return set()
    return set(parts[1::2])


def select(paths):
    """Only known leaf edits can narrow the checks. Union all affected groups."""
    if not paths:
        return FULL
    inventory = set(math_reference_files(ROOT, with_lean=True))
    docs = proof = False
    vectors = set()
    selected = set()
    for path in sorted(paths):
        if path in {CATALOG, "tests/test_math_reference_gate.py"}:
            return FULL  # Shared with the installation matrix or the gate itself.
        if path in inventory and re.fullmatch(r"tests/test_[a-zA-Z0-9_]+\.py", path):
            selected.add(path)
        elif path == "mkdocs.yml" or re.fullmatch(r"docs/(?:(?:api|guides|tutorials)/)?[^/]+\.md", path):
            docs = True
        elif re.fullmatch(r"docs/math/[^/]+\.md", path):
            docs = True
            selected.add(CATALOG)
            # Some specifications and coefficient tables are executable inputs.
            selected.update(f for f in inventory if Path(path).name in (ROOT / f).read_text())
        elif re.fullmatch(r"formal/verification/[^/]+\.lean", path):
            proof = True
        elif (path in VECTOR_SCRIPTS
              or re.fullmatch(r"tests/data/lean_phenom/phenom(d|hm|xas)\w*\.json", path)):
            vectors.add(path)
        else:
            print(f"Full CI for {path!r}")
            return FULL

    dependents = consumers(selected & paths, inventory)
    if dependents is None:
        return FULL
    selected.update(dependents)
    if vectors:
        selected.update(vector_tests(inventory, vectors))
    lean = proof or any(f.startswith("tests/test_lean_") or f.endswith("_lean.py") for f in selected)
    return dict(full=False, docs=docs, math=proof or bool(selected), lean=lean, proof=proof,
                package=proof or bool(vectors), files=sorted(selected))


def main():
    plan = FULL
    if os.environ["GITHUB_EVENT_NAME"] == "pull_request":
        try:
            event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
            plan = select(changed_files(event))
        except (KeyError, TypeError, ValueError, OSError, subprocess.SubprocessError) as exc:
            print(f"Unable to determine the changed files. Running full CI. {exc}")
    print(json.dumps(plan, indent=2))
    with open(os.environ["GITHUB_OUTPUT"], "a") as output:
        print(f"plan={json.dumps(plan)}", file=output)
        print(f"parts={json.dumps(parts(plan))}", file=output)


if __name__ == "__main__":
    main()
