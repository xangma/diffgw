# Releasing diffGW

Use a clean checkout of the intended commit. Update the version in
[`src/diffgw/__init__.py`](src/diffgw/__init__.py), review the
[release notes and compatibility matrix](docs/releases/0.1.0rc1.md) and
confirm that both CPU and CUDA checks finished successfully. A package
version and its files should identify one build on each index.

## Check the package locally

Use Python 3.12 or 3.13 in a fresh environment with Bash and tar available.
Start with a new output directory. The commands below build a wheel from
the source archive, check metadata and exercise the wheel in three isolated
environments. The checks extract their test script from the archive and run
outside the checkout.

```sh
python -m venv .venv-release
. .venv-release/bin/activate
python -m pip install build packaging twine
python -m build --outdir dist
python -m twine check --strict dist/*
version=$(python scripts/check_release.py dist)
bash scripts/check_release_wheel.sh dist "$version"
```

The PyTorch and JAX checks each reject an installed copy of the other
backend. The reference check rejects both backends. To repeat a single
check, add `torch`, `jax` or `reference` after the version. The checks need
no Lean installation. See [optional verification](docs/lean.md) to rebuild
the exported definitions.

## Rehearse on TestPyPI

Choose one upload method for a version. Keep the original distributions
until their downloaded copies have been verified.

**GitHub Actions.** Configure a [trusted publisher](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/)
in the [TestPyPI account](https://test.pypi.org/manage/account/publishing/).
Use project `diffgw`, owner `xangma`, repository `diffgw`, workflow
`publish.yml` and environment `testpypi`. Restrict this environment to
`main` in the repository settings. Once the workflow is on `main`, select
**Actions → Publish distributions → Run workflow** on that branch. The job
builds its own pair, exercises the three installs, publishes to TestPyPI,
downloads the files again, verifies their hashes and repeats the installs.

**Local rehearsal.** Use a [TestPyPI account and token](https://packaging.python.org/en/latest/guides/using-testpypi/)
with the owner-only `[testpypi]` entry in `~/.pypirc`. Verify that the
repository is `https://test.pypi.org/legacy/`. Keep credentials out of
commands, Git and CI logs. With the local build above, run

```sh
python -m twine upload --repository testpypi dist/*
python scripts/check_testpypi.py dist downloaded
bash scripts/check_release_wheel.sh downloaded "$version"
```

The download check requires a new output directory. It compares both the
index metadata and the file bytes with the original SHA-256 digests.
Install dependencies from their usual package sources, never by combining
the test and production indexes. If verification fails, inspect the pair
before proceeding. If the version is already present, verify the existing
files against the original build. Use a new version for changed files.

## Publish to PyPI

Publishing a GitHub release **uploads to production PyPI**. Configure a
separate [PyPI trusted publisher](https://pypi.org/manage/account/publishing/)
for `xangma/diffgw`, workflow `publish.yml` and environment `pypi`.
Restrict the GitHub environment to release tags and configure required
reviewers where available. Keep the publishing jobs isolated from build
scripts. Only those jobs receive an OIDC identity.

1. Confirm approval for production. Use a reviewed commit on `main` with
   the intended version, documentation and test results.
2. Prepare a draft release with an exact `v` prefix and package version.
   For `0.1.0rc1`, use `v0.1.0rc1` and mark it **pre-release**.
3. Review the target commit, tag and prerelease flag. Publishing the
   release starts [the workflow](.github/workflows/publish.yml). A tag
   push alone does not start it once this workflow is in place.
4. Verify the published filenames and hashes against the distributions
   artifact from **that production run**. Each run produces a fresh build.
   Check the package page and the documentation links before announcing it.
