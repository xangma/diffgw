# Releasing diffGW

Use a clean checkout of the intended commit. Update the version in
[`src/diffgw/__init__.py`](src/diffgw/__init__.py), review the
[release notes](docs/releases/0.1.0rc2.md) and
[compatibility matrix](docs/releases/0.1.0rc1.md#compatibility-matrix), then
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

## Check Trusted Publishing

Each index needs its own GitHub Actions publisher. Enter owner `xangma`,
repository `diffgw` and workflow filename `publish.yml` on both. Set the
environment name exactly as shown. Check the corresponding
[GitHub environment rules](https://github.com/xangma/diffgw/settings/environments)
before enabling either publisher.

| Index and publisher settings | Environment | Allowed ref | Required reviewer |
| --- | --- | --- | --- |
| [TestPyPI project](https://test.pypi.org/manage/project/diffgw/settings/publishing/) | `testpypi` | Branch `main` | None |
| [PyPI account, before first upload](https://pypi.org/manage/account/publishing/) | `pypi` | Tags matching `v*` | `xangma` |

On TestPyPI, [add the publisher to the existing project](https://docs.pypi.org/trusted-publishers/adding-a-publisher/).
On PyPI, create a [pending publisher](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/)
for project `diffgw`. The first successful upload creates the project.
After that, manage its publisher from the project's **Publishing** page.
The [workflow](.github/workflows/publish.yml) grants `id-token: write` only
to the two upload jobs, which use the same artifact ID as the install checks.
No index password or API token is needed in GitHub.

## Rehearse on TestPyPI

Use one upload method per version. The
[0.1.0rc1 rehearsal](https://test.pypi.org/project/diffgw/0.1.0rc1/#files)
used a local upload. For `0.1.0rc2`, use GitHub Actions. Before dispatching,
check that `main` points to the reviewed commit and that the version is
absent from [TestPyPI](https://test.pypi.org/project/diffgw/#history).

On `main`, select **Actions → Publish distributions →
Run workflow**. This performs a real TestPyPI upload. The workflow builds
its own pair, exercises the three installs, publishes to TestPyPI, downloads
the files again, verifies their hashes and repeats the installs.

### Repeat verification

If the files are already on TestPyPI, skip the
upload. For an Actions run, extract its original `distributions-<attempt>`
artifact into an empty `dist/` directory. For a local upload, use the
original pair. Run the following from the checkout of the uploaded commit
with a new download directory.

```sh
version=$(python scripts/check_release.py dist)
python scripts/check_testpypi.py dist downloaded
bash scripts/check_release_wheel.sh downloaded "$version"
```

The check compares both the index metadata and the downloaded bytes with
the original SHA-256 digests. Install dependencies from their usual package
sources. Keep the test and production indexes separate. Inspect failures
before proceeding and use a new version for changed files.

### Local rehearsal

Use a [TestPyPI account and token](https://packaging.python.org/en/latest/guides/using-testpypi/)
with the owner-only `[testpypi]` entry in `~/.pypirc`. Verify that the
repository is `https://test.pypi.org/legacy/`. Keep credentials out of
commands, Git and CI logs. For a new version using this method, run the
upload once and then follow the verification steps above.

```sh
python -m twine upload --repository testpypi dist/*
```

## Publish to PyPI

Publishing a GitHub release, including a prerelease, starts the
**production PyPI workflow**. Pushing a tag alone does not start it.

1. Use a reviewed commit on `main` with the intended version,
   documentation and test results.
2. Prepare a draft release with an exact `v` prefix and package version.
   For `0.1.0rc2`, use `v0.1.0rc2`, mark it **pre-release** and set the
   target to the exact commit used for the TestPyPI rehearsal.
3. Obtain approval for production. Review the target commit, tag and
   prerelease flag before publishing the GitHub release. The workflow
   checks that the commit is on `main` and the tag matches the version
   built from that commit.
4. Check the build and all three install results. In the workflow run,
   review the pending deployment to `pypi`. Approve it only when ready
   to upload the distributions to PyPI.
5. Verify the published filenames and hashes against the distributions
   artifact from **that production run**. Each run produces a fresh build.
   Check the package page and the documentation links before announcing it.
