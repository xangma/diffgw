# Private Forgejo checks

GitHub hosts the source repository, PR reviews, packaging, documentation and
binary-oracle jobs. The private Forgejo copy runs the reference suite and a
CUDA check on trusted pushes. The workflow does not accept pull request events.

## Running the checks

Build on Linux x86-64 with Docker, uv, elan and the toolchain pinned in
`formal/lean-toolchain`. The CUDA target needs a compatible NVIDIA driver and
NVIDIA Container Toolkit on the runner. A normal diffGW installation needs
none of this infrastructure.

```sh
elan toolchain install "$(cat formal/lean-toolchain)"
ci/forgejo/build-images.sh
release=$(cut -d: -f2 formal/lean-toolchain)
docker run --rm -v "$PWD:/work:ro" -w /work --gpus device=0 \
  -e PYTHONPATH=src -e PYTHONDONTWRITEBYTECODE=1 -e PYTEST_ADDOPTS=-pno:cacheprovider \
  "diffgw-ci:cuda-$release" ci/forgejo/test-cuda.sh
```

Use dedicated repository runners. With the current pin their labels are

| Runner label and local Docker image | Capacity | Work |
| --- | ---: | --- |
| `diffgw-cpu:docker://diffgw-ci:cpu-v4.36.0` | 6 | Lean proofs, preflight checks and four CPU test groups |
| `diffgw-cuda:docker://diffgw-ci:cuda-v4.36.0` | 1 | PyTorch followed by JAX on one NVIDIA GPU |

Rebuild the images after dependency or toolchain changes. Update both label
tags when the Lean pin changes. Keep `force_pull` off, privileged mode off,
`docker_host: "-"` and `valid_volumes: []`. Give GPU access only to the CUDA
runner. Use a private network for the runner and restrict repository write
access to trusted maintainers. A workflow can execute code on the runner.

The workflow fetches the triggering commit with the temporary job token and
checks its hash. Each CPU container runs one part of the same command as
GitHub. For instance, reproduce the second group from a checkout with the
reference dependencies and Lean installed using

```sh
python -m scripts.run_math_reference_ci --with-lean --part cpu-2
```

The CUDA job runs the backends in separate processes. It checks for at least
1536 MiB free before each process, disables JAX preallocation and fails if
either backend cannot produce double-precision results on CUDA. This check
covers selected models. The complete numerical qualification still runs on CPU.

## Keeping GitHub primary

Use a separate bare repository for the sync service. Configure `github` for
read-only access and `forgejo` for pushes to the private copy. Run the reviewed
script from outside the bare repository, with the bare repository as its
working directory. For example, with `FORGEJO_REMOTE` set to the private SSH URL

```sh
sync="$PWD/ci/forgejo/sync-branches.sh"
git init --bare -b main upstream.git
git -C upstream.git remote add github https://github.com/xangma/diffgw.git
git -C upstream.git remote set-url --push github DISABLED
git -C upstream.git remote add forgejo "$FORGEJO_REMOTE"
(cd upstream.git && "$sync" main)
```

Schedule this command with a user timer. The default copies only `main`.
Pass additional reviewed branch names explicitly to include them. Keep the
push list in `.forgejo/workflows/ci.yml` limited to trusted branches. The
script does not copy tags, delete branches or force a push. If either side
diverges, inspect the history before resuming. A removed topic branch stays archived on Forgejo. Do not run a sync script
automatically from the checkout being mirrored.
