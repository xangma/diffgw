"""Tests for time-domain waveform generation and conditioning (get_td_waveform).

Literature citations:
- Allen et al. (2012), Phys. Rev. D 85, 122006 (arXiv:gr-qc/0509116)
- McKechan, Robinson, Sathyaprakash (2010), Class. Quantum Grav. 27, 084020 (arXiv:1003.2939)
"""

import torch

from torchwave.waveforms import get_td_waveform, get_fd_waveform


def test_td_waveform_generation():
    """Verify basic get_td_waveform generation returning real tensors."""
    hp, hc = get_td_waveform(
        approximant="IMRPhenomD",
        mass1=30.0,
        mass2=25.0,
        chi1=0.2,
        chi2=-0.1,
        delta_t=1.0 / 2048.0,
        f_lower=20.0,
        distance=100.0,
    )

    assert hp.is_floating_point() and not hp.is_complex()
    assert hc.is_floating_point() and not hc.is_complex()
    assert hp.shape == hc.shape
    assert hp.dim() == 1
    assert torch.all(torch.isfinite(hp))
    assert torch.all(torch.isfinite(hc))
    assert torch.any(hp.abs() > 0.0)


def test_td_waveform_parseval_energy_conservation():
    """Compare continuous energy with the actual input spectrum on known bins."""
    delta_t, duration = 1 / 1024, 0.25
    params = dict(approximant="IMRPhenomD", mass1=35.0, mass2=30.0, distance=100.0)
    polarizations = get_td_waveform(
        **params, delta_t=delta_t, duration=duration, f_lower=20.0, f_final=200.0,
        center_coalescence=False,
    )
    # 20 Hz is zero at the start of the taper; every bin from 24 through
    # 200 Hz has unit taper. DC and Nyquist are outside the requested band.
    df = 1 / duration
    bins = torch.arange(24.0, 201.0, df, dtype=torch.float64)
    spectra = get_fd_waveform(**params, sample_frequencies=bins)
    for strain, spectrum in zip(polarizations, spectra):
        energy_td = delta_t * strain.square().sum()
        energy_fd = 2 * df * spectrum.abs().square().sum()
        assert energy_fd > 0
        torch.testing.assert_close(energy_td, energy_fd, rtol=1e-12, atol=0.0)


def test_td_waveform_coalescence_centering():
    """Verify waveform peak is positioned near the end of the time series (coalescence centering)."""
    delta_t = 1.0 / 2048.0
    hp, hc = get_td_waveform(
        approximant="IMRPhenomD",
        mass1=30.0,
        mass2=30.0,
        delta_t=delta_t,
        f_lower=25.0,
        distance=100.0,
    )

    peak_idx = torch.argmax(hp.abs()).item()
    n_total = hp.shape[-1]

    # Peak should occur in the last 10% of the buffer (near T - t_pad)
    assert peak_idx > int(0.70 * n_total), f"Peak at index {peak_idx} out of {n_total}"


def test_td_waveform_batching_parity():
    """Verify batched get_td_waveform matches unbatched evaluation."""
    m1 = torch.tensor([30.0, 40.0], dtype=torch.float64)
    m2 = torch.tensor([25.0, 20.0], dtype=torch.float64)
    c1 = torch.tensor([0.1, -0.2], dtype=torch.float64)
    c2 = torch.tensor([-0.1, 0.1], dtype=torch.float64)

    hp_b, hc_b = get_td_waveform(
        approximant="IMRPhenomD",
        mass1=m1,
        mass2=m2,
        chi1=c1,
        chi2=c2,
        delta_t=1.0 / 2048.0,
        f_lower=25.0,
        distance=100.0,
    )

    assert hp_b.dim() == 2
    assert hp_b.shape[0] == 2

    for i in range(2):
        hp_s, hc_s = get_td_waveform(
            approximant="IMRPhenomD",
            mass1=m1[i],
            mass2=m2[i],
            chi1=c1[i],
            chi2=c2[i],
            delta_t=1.0 / 2048.0,
            f_lower=25.0,
            distance=100.0,
        )
        assert torch.allclose(hp_b[i], hp_s, rtol=1e-8, atol=1e-25)
        assert torch.allclose(hc_b[i], hc_s, rtol=1e-8, atol=1e-25)


def test_td_waveform_autograd():
    """Verify autograd produces finite non-zero gradients through get_td_waveform."""
    m1 = torch.tensor(35.0, dtype=torch.float64, requires_grad=True)
    m2 = torch.tensor(25.0, dtype=torch.float64, requires_grad=True)
    c1 = torch.tensor(0.1, dtype=torch.float64, requires_grad=True)
    c2 = torch.tensor(-0.1, dtype=torch.float64, requires_grad=True)

    hp, hc = get_td_waveform(
        approximant="IMRPhenomD",
        mass1=m1,
        mass2=m2,
        chi1=c1,
        chi2=c2,
        delta_t=1.0 / 1024.0,
        f_lower=30.0,
        distance=100.0,
    )

    loss = (hp ** 2.0).sum()
    loss.backward()

    for p, name in [(m1, "m1"), (m2, "m2"), (c1, "c1"), (c2, "c2")]:
        assert p.grad is not None, f"Gradient for {name} is None"
        assert torch.isfinite(p.grad), f"Gradient for {name} is not finite: {p.grad}"
        assert p.grad.item() != 0.0, f"Gradient for {name} is zero"
