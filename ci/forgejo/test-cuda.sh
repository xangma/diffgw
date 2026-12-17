#!/usr/bin/env bash
# Give each backend a fresh process and release its CUDA context before the next.
set -euo pipefail
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_CLIENT_MEM_FRACTION=0.04
nvidia-smi --query-gpu=name,driver_version,memory.free --format=csv
for backend in torch jax; do
    free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
    if (( free < 1536 )); then
        echo "Insufficient free GPU memory for $backend ($free MiB)" >&2
        exit 1
    fi
    python -m pytest -q --reference-device=cuda -k "$backend" \
        tests/test_cuda_waveforms.py \
        tests/test_imrphenomd_remnant_math_reference.py::test_kerr_knot_and_switch_values \
        tests/test_imrphenomd_remnant_math_reference.py::test_kerr_knot_and_side_slopes \
        tests/test_imrphenomxas_waveform_math_reference.py::test_full_complex_polarizations
done
