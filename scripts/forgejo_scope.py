"""Schedule reference and CUDA jobs for the trusted Forgejo mirror."""

import json
import os
import re
import subprocess
import sys

from scripts import ci_scope as scope


TOPIC = "codex/lean-derivative-soundness"
CUDA_INPUTS = {
    scope.REGEN,
    "tests/test_imrphenomd_remnant_math_reference.py",
    "tests/test_imrphenomxas_waveform_math_reference.py",
}


def green_parent(base, before, history):
    """Only reuse a successful push to this workflow on the same branch."""
    if not re.fullmatch("[a-f0-9]{40}", before):
        return False
    try:
        runs = json.loads(history)["workflow_runs"]
        matching = [
            run["status"] for run in runs
            if run["workflow_id"] == "ci.yml" and run["commit_sha"] == before
            and run["prettyref"] == TOPIC and run["event"] == "push"
        ]
        if not matching or any(status != "success" for status in matching):
            return False
        scope.git("merge-base", "--is-ancestor", base, before)
        scope.git("merge-base", "--is-ancestor", before, "HEAD")
        return True
    except (KeyError, TypeError, ValueError, OSError, subprocess.SubprocessError):
        return False


def select(env, history):
    if env.get("FORGEJO_EVENT_NAME") != "push" or env.get("FORGEJO_REF") != f"refs/heads/{TOPIC}":
        return scope.FULL
    try:
        if scope.git("rev-parse", "HEAD").decode().strip() != env["FORGEJO_SHA"]:
            return scope.FULL
        base = scope.git("rev-parse", "--verify", "refs/remotes/forgejo/main").decode().strip()
        scope.git("merge-base", "--is-ancestor", base, "HEAD")
        before = env.get("BEFORE", "")
        if green_parent(base, before, history):
            start = before
            print(f"Comparing with successful Forgejo push {start}.")
        else:
            start = base
            print(f"No verified green parent. Checking the entire branch against main {start}.")
        return scope.select(scope.changed_since(start))
    except (KeyError, TypeError, ValueError, OSError, subprocess.SubprocessError):
        print("Cannot verify checkout or ancestry. Running all checks.")
        return scope.FULL


def jobs(plan):
    # Documentation-only pushes check generated tables. GitHub builds the site.
    parts = scope.parts(plan, forgejo=True) if plan["math"] else ["tables"]
    tasks = [dict(part=part, runner="diffgw-cpu") for part in parts]
    if plan["full"] or CUDA_INPUTS.intersection(plan["files"]):
        tasks.append(dict(part="cuda", runner="diffgw-cuda"))
    return tasks


def main():
    plan = select(os.environ, sys.stdin.read())
    outputs = {"plan": plan, "tasks": jobs(plan)}
    print(json.dumps(outputs, indent=2))
    with open(os.environ["FORGEJO_OUTPUT"], "a") as output:
        for key, value in outputs.items():
            print(f"{key}={json.dumps(value)}", file=output)


if __name__ == "__main__":
    main()
