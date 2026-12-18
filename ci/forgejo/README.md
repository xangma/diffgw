# Private Forgejo checks

GitHub hosts the source repository, PR reviews, packaging, documentation and
binary-oracle jobs. The private Forgejo copy runs the reference suite and a
CUDA check on trusted pushes. The workflow does not accept pull request events.

Pushes to `main` and manual runs always run the full matrix. On the trusted
topic branch, the selector first verifies the commit and its ancestry. It
can reuse a successful push of the same workflow on the previous head.
Otherwise it checks the cumulative changes from `main`. Missing history,
deletions and unrecognized files trigger the full matrix. A guide edit alone
checks the generated tables. Changes to the shared waveform inputs also run
CUDA. The selector uses the temporary job token to read run history.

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
| `diffgw-cpu:docker://diffgw-ci:cpu-v4.36.0` | 14 | Lean proofs, preflight checks and twelve CPU test groups |
| `diffgw-cuda:docker://diffgw-ci:cuda-v4.36.0` | 1 | PyTorch followed by JAX on one NVIDIA GPU |

The CPU runner limits each container to six CPUs and 12 GiB of memory.
When at least 48 CPUs are visible on Linux, `--forgejo` gives each numerical
group a separate block of four CPUs so JAX sizes its thread pools accordingly.
Smaller hosts retain their existing CPU affinity. Proofs and preflight checks
use the container limits.

The CPU image prepares mathlib with
`python -S -m scripts.check_derivative_proof --dependencies-only`.
This command only prepares dependencies. The proof job still builds
`AuditDerivativeProof` in the checkout. It reuses the image's packages when
the Lean pin, both Lake configurations and the dependency manifest match.
Missing imports are fetched as needed, and changed pins cause a fresh setup.
Each job writes to its private Docker layer.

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
python -m scripts.run_math_reference_ci --with-lean --forgejo --part cpu-2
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
diverges, inspect the history before resuming. A removed topic branch stays
archived on Forgejo. Keep the scheduled script outside the mirrored checkout.
