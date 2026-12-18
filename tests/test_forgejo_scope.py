"""Check the private mirror's branch history and reference matrix without credentials."""

import io
import json
import subprocess

import pytest

from scripts import ci_scope as scope
from scripts import forgejo_scope as mirror
from scripts.run_math_reference_ci import FORGEJO_PARTS, bind_forgejo_worker, commands


HEAD, BEFORE, BASE = "a" * 40, "b" * 40, "c" * 40
ENV = dict(FORGEJO_EVENT_NAME="push", FORGEJO_REF=f"refs/heads/{mirror.TOPIC}",
           FORGEJO_SHA=HEAD, BEFORE=BEFORE)
GREEN = dict(workflow_id="ci.yml", prettyref=mirror.TOPIC, event="push",
             commit_sha=BEFORE, status="success")


def history(*runs):
    return json.dumps({"workflow_runs": runs})


def names(plan):
    return [job["part"] for job in mirror.jobs(plan)]


def test_forgejo_affinity_uses_disjoint_available_cpu_blocks(monkeypatch):
    cores = set(range(8, 64))
    blocks = []
    monkeypatch.setattr("os.sched_getaffinity", lambda pid: cores, raising=False)
    monkeypatch.setattr("os.sched_setaffinity", lambda pid, cpus: blocks.append(cpus), raising=False)
    for job in mirror.jobs(scope.FULL):
        bind_forgejo_worker(job["part"])
    assert len(blocks) == len(FORGEJO_PARTS)
    assert all(len(block) == 4 and set(block) <= cores for block in blocks)
    assert len(set().union(*blocks)) == 4 * len(blocks)
    cores = {1, 2}
    bind_forgejo_worker("cpu-1")
    assert len(blocks) == len(FORGEJO_PARTS)


@pytest.mark.parametrize("env", [
    {}, dict(ENV, FORGEJO_EVENT_NAME="workflow_dispatch"),
    dict(ENV, FORGEJO_REF="refs/heads/main"), dict(ENV, FORGEJO_REF="refs/heads/other"),
])
def test_only_allowlisted_topic_push_can_narrow(env):
    assert mirror.select(env, history(GREEN)) == scope.FULL
    assert names(scope.FULL) == ["proofs", "preflight", *FORGEJO_PARTS, "cuda"]


@pytest.mark.parametrize("runs", [
    "", "invalid", "{}", history(), history(dict(GREEN, commit_sha=HEAD)),
    history(dict(GREEN, workflow_id="other.yml")), history(dict(GREEN, prettyref="other")),
    history(dict(GREEN, event="workflow_dispatch")), history(dict(GREEN, status="running")),
    history(dict(GREEN, status="cancelled")), history(GREEN, dict(GREEN, status="failure")),
])
def test_unverified_parent_includes_outstanding_edits(monkeypatch, runs):
    def fake_git(*args):
        if args[0] == "rev-parse":
            return (HEAD if args[-1] == "HEAD" else BASE).encode()
        if args[0] == "merge-base":
            return b""
        assert args == ("diff", "--name-status", "--no-renames", "-z", BASE, "HEAD", "--")
        return b"M\0src/shared.py\0M\0docs/installation.md\0"

    monkeypatch.setattr(scope, "git", fake_git)
    assert mirror.select(ENV, runs) == scope.FULL


def test_push_history_and_ancestry(tmp_path, monkeypatch):
    def git(*args):
        return subprocess.check_output(["git", "-c", "user.name=CI", "-c", "user.email=ci@example.org",
                                        *args], cwd=tmp_path)

    def commit(name):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text("test")
        git("add", name)
        git("commit", "-qm", name)
        return git("rev-parse", "HEAD").decode().strip()

    monkeypatch.setattr(scope, "git", git)
    git("init", "-q")
    base = commit("start")
    before = commit("shared.py")
    head = commit("docs/installation.md")
    env = dict(ENV, BEFORE=before, FORGEJO_SHA=head)
    runs = history(dict(GREEN, commit_sha=before))
    assert mirror.select(env, runs) == scope.FULL  # missing main
    git("update-ref", "refs/remotes/forgejo/main", base)
    assert names(mirror.select(env, runs)) == ["tables"]
    assert mirror.select(env, "") == scope.FULL
    assert mirror.select(dict(env, FORGEJO_SHA=before), runs) == scope.FULL
    git("checkout", "-q", "--detach", base)
    other = commit("docs/guide.md")
    assert names(mirror.select(dict(env, FORGEJO_SHA=other), runs)) == ["tables"]
    git("update-ref", "refs/remotes/forgejo/main", head)
    assert mirror.select(dict(env, FORGEJO_SHA=other), runs) == scope.FULL


def test_pr_rules_and_cuda_consumers():
    proof = scope.select({"formal/verification/Example.lean"})
    assert names(proof) == ["all"]
    assert ["-S", "-m", "scripts.check_derivative_proof"] in list(commands(proof, "all"))
    docs = scope.select({"docs/installation.md"})
    assert names(docs) == ["tables"]
    isolate = scope.select({"tests/test_xhm_32_spheroidal_alignment_math_reference.py"})
    assert names(isolate) == ["all"]
    assert "--require-selected-reference" in list(commands(isolate, "all"))[-1]
    assert names(scope.select({"tests/test_cuda_waveforms.py"}))[-1] == "cuda"
    for path in ("scripts/lean_phenomd_waveform_vectors.py",
                 "tests/test_imrphenomxas_waveform_math_reference.py",
                 "tests/test_imrphenomd_remnant_math_reference.py"):
        plan = scope.select({path})
        assert not plan["full"]
        assert names(plan) == [*scope.parts(plan, forgejo=True), "cuda"]
        assert mirror.jobs(plan)[-1]["runner"] == "diffgw-cuda"


def test_matrix_outputs(monkeypatch, tmp_path):
    monkeypatch.setenv("FORGEJO_EVENT_NAME", "workflow_dispatch")
    monkeypatch.setenv("FORGEJO_OUTPUT", str(tmp_path / "out"))
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    mirror.main()
    outputs = dict(line.split("=", 1) for line in (tmp_path / "out").read_text().splitlines())
    assert json.loads(outputs["plan"]) == scope.FULL
    assert json.loads(outputs["tasks"]) == mirror.jobs(scope.FULL)
