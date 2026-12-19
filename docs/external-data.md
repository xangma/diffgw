# External waveform data

The [first waveform](tutorials/01_quickstart_and_parity.md) needs no
external data. The MIT license covers diffGW's original code. The
datasets below retain their own upstream terms. The wheel and source
archive exclude these files. Installation and normal waveform evaluation
never download them.

## SEOBNRv4 reduced-order model

`SEOBNR_ROM` and `SEOBNRv4_ROM` use native PyTorch or JAX evaluators with
the upstream authors' basis and interpolation tables. Direct construction
of `SEOBNR_ROM` also selects this evaluator. The former unvalidated
surrogate and `seobnrv5rom` alias have been removed.

The `rom-official` extra supplies `h5py`. In 0.1.0 the data tools and file
lookup work independently of the tensor backend. Choose the extras for
your [installation](installation.md).

| Evaluator | 0.1.0 | 0.1.0rc2 |
| --- | --- | --- |
| PyTorch | `[torch,rom-official]` | `[torch,rom-official]` |
| JAX | `[jax,rom-official]` | `[torch,jax,rom-official]` |

RC2 imports PyTorch for file lookup even when you provide a path.
The cache directory, environment variables and file digest are unchanged.

### Download and verify the tables

Review the terms on [Zenodo record 14999310](https://zenodo.org/records/14999310)
for the SEOBNRv4ROM v3 dataset. The project makes no legal clearance claim.
The first two commands only inspect the registry.

```sh
diffgw-data list
diffgw-data info seobnrv4-rom-v3
```

To download the file (about 333 MB) to the default user cache, run

```sh
diffgw-data fetch seobnrv4-rom-v3
diffgw-data verify seobnrv4-rom-v3
```

The loader checks the pinned SHA-256 digest before reading the tables.
A missing or corrupt file produces an error.

### Choose a dataset location

Without an explicit path, the loader checks `TORCHWAVE_DATA_PATH`, then
`LAL_DATA_PATH`, then `$XDG_CACHE_HOME/torchwave/waveform-data`. The cache
defaults to `~/.cache/torchwave/waveform-data` when `XDG_CACHE_HOME` is unset.

For a custom cache, choose a writable directory outside the source
checkout and installed package. On macOS or Linux, run

```sh
export TORCHWAVE_DATA_PATH="$HOME/waveform-data"
diffgw-data fetch seobnrv4-rom-v3 --directory "$TORCHWAVE_DATA_PATH"
diffgw-data verify seobnrv4-rom-v3
```

To restrict lookup to a specific file or directory, pass it to
`OfficialSEOBNRv4ROM(model_path=...)`. An explicit path disables the
environment and cache search.

## XHM calibration data

No complete standalone XHM 122022 supplementary dataset is registered, so this
workflow cannot yet supply its missing calibration data. Download support does
not change the numerical parity results or replace missing waveform drivers.
The paper-era arXiv v2 archive inventory and the absence of an authoritative
`122022` release mapping are recorded in the
[XHM/XPHM release-qualification receipt](validation/xhm_xphm_release_qualification_20260925.json).

## IMRPhenomHM validation data

The optional independent IMRPhenomHM physical holdout uses the official
[SXS:BBH:2265v3.0 record](https://doi.org/10.26138/SXS:BBH:2265v3.0).
Its six exact source-file identities, conditioning, and fixed gates are in the
[precommitted protocol](validation/imrphenomhm_sxs_2265_protocol_20260927.md).
The `scripts/prepare_imrphenomhm_sxs_nr_holdout.py` script downloads
and verifies Lev3/Lev2 N2 strain to a user-selected directory outside the
repository, then writes a derived fixture beside the raw files. It is not a
runtime dependency and no SXS waveform array is packaged with diffgw.
The independent second case uses
[SXS:BBH:3631v3.0](https://doi.org/10.26138/SXS:BBH:3631v3.0), with its own
[precommitted protocol](validation/imrphenomhm_sxs_3631_protocol_20260927.md),
[red receipt](validation/imrphenomhm_sxs_3631_receipt_20260927.md),
`scripts/prepare_imrphenomhm_sxs_3631_nr_holdout.py`, and strict external-data
test. Both cases currently fail physical six-mode gates.
The separate [SXS:BBH:3619v3.0](https://doi.org/10.26138/SXS:BBH:3619v3.0)
projected-strain holdout has a [frozen protocol](validation/imrphenomhm_sxs_3619_projection_protocol_20260927.md),
[red receipt](validation/imrphenomhm_sxs_3619_projection_receipt_20260927.md),
external-data preparation script, and strict test. Its model matches pass, but
its predeclared Lev2–Lev3 resolution screen fails, so it supplies no physical
qualification. Its raw and derived SXS arrays also remain outside Git.
The later [SXS:BBH:3630v3.0](https://doi.org/10.26138/SXS:BBH:3630v3.0)
projection holdout has its own [frozen protocol](validation/imrphenomhm_sxs_3630_projection_protocol_20260927.md),
[red receipt](validation/imrphenomhm_sxs_3630_projection_receipt_20260927.md),
preparation script, and strict test. Its predeclared common time/orbital-phase
Lev2–Lev3 screen passes, but one model/NR amplitude gate fails. Its raw and
derived arrays also remain outside Git.
