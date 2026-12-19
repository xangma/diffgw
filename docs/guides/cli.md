# Command-line tools

<a id="12-command-line-tools"></a>

Starting in 0.1.0, [`diffgw-data`](#torchwave-data) works with the base
package. [Install the PyTorch extra](../installation.md#install-from-pypi)
for the other four tools, including JAX comparisons in `diffgw-bench`.
RC2 requires PyTorch for all five tools.

Both the `diffgw-` and `torchwave-` command names call the same entry
points. For example, `diffgw-bench --help` and `torchwave-bench --help`
list the same options.

<a id="torchwave-bench"></a>

## `diffgw-bench`

Measure local waveform throughput. The first command runs a small CPU
benchmark. The other examples cover additional backends and workloads.

```sh
diffgw-bench --models IMRPhenomD --device cpu --batch-sizes 1,10
```

Install both `torch` and `jax` for `--backend all`. The optional
`--compare-lal` baseline requires a separate LALSimulation installation.

```sh
# Compare eager PyTorch, compiled PyTorch and JAX JIT
diffgw-bench --models IMRPhenomD --backend all --batch-sizes 1,10,100

# Compile PyTorch with dynamic shapes
diffgw-bench --models TaylorF2,IMRPhenomD --compile --dynamic --batch-sizes 1,10,50,100

# Measure forward and backward passes
diffgw-bench --models IMRPhenomD --backend torch --batch-sizes 100 --backward

# Export a Markdown table with a LALSimulation baseline
diffgw-bench --models TaylorF2,IMRPhenomD,IMRPhenomXAS --compare-lal --markdown-out benchmark.md
```

<a id="torchwave-profile"></a>

## `diffgw-profile`

Inspect CPU and operator profiles and memory allocation, or export a
Chrome trace. Run profiling separately from timing measurements.

```sh
diffgw-profile --model IMRPhenomD --mode all --top-k 15
diffgw-profile --model TaylorF2 --trace-out trace_f2.json
```

<a id="torchwave-data"></a>

## `diffgw-data`

Inspect [external datasets](../external-data.md) without downloading
them. The data guide covers `fetch`, `verify` and custom cache locations.

```sh
diffgw-data list
diffgw-data info seobnrv4-rom-v3
```

<a id="torchwave-generate-qnm"></a>

## `diffgw-generate-qnm`

For table generation, install `qnm-generation` alongside `torch` to
include high-precision arithmetic. The following command solves the
Leaver continued-fraction eigenproblem for the $(2,2,0)$ Kerr mode.

```sh
diffgw-generate-qnm --output-dir ./qnm_data --modes 2,2,0
```

<a id="torchwave-generate-london-qnm"></a>

## `diffgw-generate-london-qnm`

Reconstruct the London quasinormal mode polynomial fits on diffGW's
[61-point training grid](../math/imrphenomhm-qnm-n61-offgrid.md).
This grid is a reconstruction assumption. Specify separate locations
for the report and raw solver outputs.

```sh
diffgw-generate-london-qnm --output-dir ./london_qnm --raw-dir ./london_qnm_raw
```

## Controlled benchmarking protocol

To reproduce published results, use `scripts/compare_packages.py` with the
[dated campaign's commands and environment](../package_benchmarks.md#reproduction-and-receipts).
For a new experiment, follow the [benchmark methodology](../benchmarking_protocol.md).

### Running a multi-backend benchmark campaign

The [runner guide](../benchmarking_protocol.md#choose-a-runner) distinguishes the
maintained package comparison, local CLI experiments and legacy campaigns.
The older `run_benchmark_campaign.py` can use JAXWave or self-consistency as its
reference. Its `gate_passed` flag alone does not establish LAL agreement.

### Generating figures

Use the [published campaign's plot instructions](../package_benchmarks.md#regenerating-the-plots)
for maintained CPU/GPU figures. `plot_benchmark_results.py` reads the separate
[legacy receipt format](../benchmarking_protocol.md#legacy-campaigns).
