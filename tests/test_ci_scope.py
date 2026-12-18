"""Test PR scheduling without credentials, backends or the Lean toolchain."""

import json
import subprocess

import pytest

from scripts import ci_scope as scope
from scripts.run_math_reference_ci import CPU_PARTS, FORGEJO_PARTS, commands, partition, parts


XHM = "tests/test_xhm_32_spheroidal_alignment_math_reference.py"
PREVIOUS = "b" * 40
BASE = "a" * 40
HEAD = "c" * 40


def event():
    return {
        "action": "synchronize", "before": PREVIOUS, "repository": {"id": 1, "full_name": "a/b"},
        "pull_request": {"id": 2, "base": {"sha": BASE}, "head": {"sha": HEAD, "repo": {"id": 1}}},
    }


@pytest.mark.parametrize("path", [
    "src/torchwave/approximants/imrphenom_d.py", "src/diffgw_core/constants.py",
    "formal/PhenomHMCarrier.lean", "formal/verification/lakefile.toml", "pyproject.toml",
    "tests/conftest.py", "tests/math_reference_files.txt", "tests/test_math_reference_gate.py",
    "tests/test_waveform_definitions.py", "scripts/ci_scope.py", ".github/workflows/ci.yml",
    "tests/test_nrtidalv2_phase_math_reference.py",  # Also imported by LAL tests.
    "scripts/lean_phenomd_authority.py", "scripts/lean_phenom_families.py",
    "tests/test_unregistered.py", "docs/math/data/calibration.json", "unknown",
])
def test_shared_or_unknown_change_overrides_leaf_edits(path):
    assert scope.select({"docs/installation.md", XHM, path}) == scope.FULL


def test_docs_and_executable_specifications():
    docs = scope.select({"docs/installation.md", "mkdocs.yml"})
    assert docs["docs"] and not docs["math"] and not docs["full"]
    spec = scope.select({"docs/math/imrphenomxas.md"})
    assert spec["docs"] and spec["math"]
    assert scope.CATALOG in spec["files"]
    assert "tests/test_imrphenomxas_waveform_math_reference.py" in spec["files"]
    assert ["-m", "diffgw_reference.artifacts", "--check"] in list(commands(spec))


def test_isolated_test_and_shared_helper():
    plan = scope.select({XHM})
    assert plan["files"] == [XHM]
    assert not any(plan[key] for key in ("full", "proof", "lean", "package", "docs"))
    assert list(commands(plan)) == [
        ["-m", "pytest", XHM, "--require-selected-reference", "--reference-device=cpu", "-ra"]
    ]
    plan = scope.select({"tests/test_imrphenomhm_amplitude_ratio_math_reference.py"})
    assert "tests/test_imrphenomhm_amplitude_ratio_43_math_reference.py" in plan["files"]


def test_proof_only_and_mixed_edits():
    proof = "formal/verification/PhenomJoinProof.lean"
    plan = scope.select({proof})
    assert plan["proof"] and plan["lean"] and plan["package"] and not plan["files"]
    assert list(commands(plan)) == [
        ["-S", "-m", "scripts.check_derivative_proof"],
        ["-m", "pytest", "tests/test_release_distributions.py", "-ra"],
    ]
    mixed = scope.select({proof, XHM, "docs/installation.md"})
    assert mixed["proof"] and mixed["docs"] and mixed["files"] == [XHM]


@pytest.mark.parametrize("path", [
    "tests/data/lean_phenom/phenomhm_boundaries.json",
    "scripts/lean_phenomd_waveform_vectors.py",
])
def test_vectors_require_regeneration_packaging_and_shared_consumers(path):
    plan = scope.select({path})
    assert plan["lean"] and plan["package"] and not plan["proof"]
    assert {scope.REGEN, "tests/test_lean_phenomhm_carrier.py",
            "tests/test_imrphenomd_remnant_math_reference.py"} <= set(plan["files"])
    assert "tests/test_imrphenomxas_waveform_math_reference.py" not in plan["files"]
    assert XHM not in plan["files"]
    assert "--with-lean" in list(commands(plan))[-1]


def test_vector_registry_and_shared_reader_have_different_consumers():
    assert scope.REGEN in scope.select({"scripts/check_lean_test_vectors.py"})["files"]
    xas = "tests/test_imrphenomxas_waveform_math_reference.py"
    hm = "tests/test_lean_phenomhm_carrier.py"
    shared = scope.select({"scripts/phenom_test_vectors.py"})
    assert {xas, hm} <= set(shared["files"])
    plan = scope.select({"scripts/lean_xas_calibration.py"})
    assert xas in plan["files"] and hm not in plan["files"]


@pytest.mark.parametrize("event_name", ["workflow_dispatch", "push"])
def test_full_gate_on_main_and_manual_runs(monkeypatch, tmp_path, event_name):
    monkeypatch.setenv("GITHUB_EVENT_NAME", event_name)
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "out"))
    scope.main()
    plan = json.loads((tmp_path / "out").read_text().splitlines()[0].removeprefix("plan="))
    assert plan == scope.FULL
    matrix = (tmp_path / "out").read_text().splitlines()[1]
    assert json.loads(matrix.removeprefix("parts=")) == ["proofs", "preflight", *CPU_PARTS]
    steps = list(commands(plan))
    assert ["-S", "-m", "scripts.check_derivative_proof"] in steps
    assert ["-S", "-m", "scripts.check_lean_test_vectors"] not in steps
    assert steps[-1].count(scope.REGEN) == 1
    assert "--require-math-reference" in steps[-1]
    assert set(scope.math_reference_files(scope.ROOT, with_lean=True)) <= set(steps[-1])


def test_reject_empty_or_unrecognized_file_lists():
    with pytest.raises(ValueError):
        list(commands(dict(scope.select({XHM}), files=[])))
    with pytest.raises(ValueError):
        list(commands(dict(scope.select({XHM}), files=["tests/test_ci_scope.py"])))


def test_missing_git_history_falls_back_to_full_ci(tmp_path, monkeypatch):
    def unavailable(*args):
        raise subprocess.CalledProcessError(128, args)

    monkeypatch.setattr(scope, "git", unavailable)
    (tmp_path / "event").write_text(json.dumps(event()))
    monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(tmp_path / "event"))
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "out"))
    scope.main()
    assert json.loads((tmp_path / "out").read_text().splitlines()[0].removeprefix("plan=")) == scope.FULL


@pytest.mark.parametrize("scenario", [
    "success", "failure", "cancelled", "wrong-pr", "base-advanced", "force-push",
    "unauthorized", "missing-before", "fork", "opened", "wrong-parents", "deleted",
])
def test_previous_head_needs_success_and_ancestry(monkeypatch, scenario):
    payload = event()
    if scenario == "missing-before":
        del payload["before"]
    if scenario == "fork":
        payload["pull_request"]["head"]["repo"]["id"] = 3
    if scenario == "opened":
        payload["action"] = "opened"

    def fake_git(*args):
        if args[0] == "rev-parse":
            return b"wrong" if scenario == "wrong-parents" else f"{BASE}\n{HEAD}\n".encode()
        if args[0] == "merge-base":
            if ((scenario == "base-advanced" and args[-2] == BASE) or
                    (scenario == "force-push" and args[-2] == PREVIOUS)):
                raise subprocess.CalledProcessError(1, args)
            return b""
        assert args[0] == "diff" and "-z" in args and "--no-renames" in args
        if scenario == "deleted":
            return b"D\0old\0A\0new\0"
        return f"M\0{XHM}\0".encode() if PREVIOUS in args else b"M\0src/shared.py\0"

    def fake_api(args, timeout):
        assert args[:2] == ["gh", "api"] and PREVIOUS in args[-1]
        if scenario == "unauthorized":
            raise subprocess.CalledProcessError(1, args)
        return json.dumps({"workflow_runs": [{
            "status": "completed", "conclusion": scenario if scenario in ("failure", "cancelled") else "success",
            "head_sha": PREVIOUS, "head_repository": {"id": 1},
            "pull_requests": [{"id": 3 if scenario == "wrong-pr" else 2}],
        }]})

    monkeypatch.setattr(scope, "git", fake_git)
    monkeypatch.setattr(scope.subprocess, "check_output", fake_api)
    plan = scope.select(scope.changed_files(payload))
    assert plan["full"] == (scenario != "success")


@pytest.mark.parametrize("forgejo", [False, True])
@pytest.mark.parametrize("plan", [
    scope.FULL,
    scope.select({"scripts/lean_phenomd_waveform_vectors.py"}),
    scope.select({"formal/verification/Example.lean", "scripts/phenom_test_vectors.py"}),
])
def test_parallel_jobs_cover_the_serial_checks_once(plan, forgejo):
    serial = list(commands(plan))
    assert serial[-1][:2] == ["-m", "pytest"]
    parallel = [cmd for job in parts(plan, forgejo=forgejo)
                for cmd in commands(plan, job, forgejo=forgejo)]
    jobs = [cmd for cmd in parallel if "--require-selected-reference" in cmd]
    assert len(jobs) == len(FORGEJO_PARTS if forgejo else CPU_PARTS)
    assert sorted(cmd for cmd in parallel if cmd not in jobs) == sorted(serial[:-1])
    assert all("--with-lean" in cmd and "--reference-device=cpu" in cmd for cmd in jobs)
    paths = [path for cmd in jobs for path in cmd[2:] if path.startswith("tests/")]
    expected = scope.math_reference_files(scope.ROOT, with_lean=True) if plan["full"] else plan["files"]
    assert sorted(paths) == sorted(expected)
    assert partition(expected, forgejo=forgejo) == partition(reversed(expected), forgejo=forgejo)


def test_small_pr_and_invalid_job():
    plan = scope.select({XHM})
    assert parts(plan) == parts(plan, forgejo=True) == ["all"]
    with pytest.raises(ValueError, match="Unexpected job"):
        list(commands(plan, "cpu-1"))
    with pytest.raises(ValueError, match="Unexpected job"):
        list(commands(scope.FULL, FORGEJO_PARTS[-1]))


def test_full_gate_rejects_missing_vector_regeneration(monkeypatch):
    from scripts import run_math_reference_ci as driver

    monkeypatch.setattr(driver, "math_reference_files", lambda root, with_lean: [XHM])
    with pytest.raises(ValueError, match="Missing required Lean regeneration"):
        list(commands(scope.FULL))


@pytest.mark.parametrize("forgejo", [False, True])
def test_parallel_numerical_checks_still_work_without_lean(forgejo):
    plan = dict(full=True, lean=False, proof=False)
    jobs = parts(plan, forgejo=forgejo)
    assert jobs == ["preflight", *(FORGEJO_PARTS if forgejo else CPU_PARTS)]
    steps = [cmd for part in jobs for cmd in commands(plan, part, forgejo=forgejo)]
    assert not any("--with-lean" in cmd for cmd in steps)
    paths = [p for cmd in steps for p in cmd if p.startswith("tests/")]
    assert sorted(paths) == scope.math_reference_files(scope.ROOT, with_lean=False)


def test_split_hm_checks_follow_shared_helpers_and_vectors():
    published = "tests/test_imrphenomhm_waveform_math_reference.py"
    orbital = "tests/test_imrphenomhm_waveform_orbital_math_reference.py"
    spa = "tests/test_imrphenomhm_waveform_spa_math_reference.py"
    bindings = "tests/test_imrphenomhm_waveform_bindings_math_reference.py"
    carrier = {f"tests/test_lean_phenomhm_{name}.py" for name in ("carrier", "derivatives", "joins")}
    boundaries = "tests/test_phenomhm_boundaries_math_reference.py"
    assert set(scope.select({published})["files"]) == {published, orbital, spa, bindings}
    assert set(scope.select({orbital})["files"]) == {orbital, bindings}
    plan = scope.select({"scripts/lean_phenomhm_waveform_vectors.py"})
    assert {published, orbital, spa, bindings, *carrier, boundaries} <= set(plan["files"])
    for forgejo in (False, True):
        jobs = partition(scope.math_reference_files(scope.ROOT, with_lean=True), forgejo=forgejo)
        assert all(len(carrier.intersection(files)) <= 1 for files in jobs.values())
        expensive = {boundaries, "tests/test_lean_phenomhm_joins.py", "tests/test_lean_phenomhm_derivatives.py"}
        assert all(len(expensive.intersection(files)) <= 1 for files in jobs.values())


def test_regeneration_does_not_share_a_worker_with_slow_hm_checks():
    slow = {scope.REGEN, "tests/test_imrphenomhm_waveform_spa_math_reference.py",
            "tests/test_lean_phenomhm_carrier.py"}
    files = scope.math_reference_files(scope.ROOT, with_lean=True)
    for forgejo in (False, True):
        groups = partition(files, forgejo=forgejo)
        assert all(len(slow.intersection(group)) <= 1 for group in groups.values())
