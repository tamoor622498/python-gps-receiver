"""Serial code-delay and Doppler search for all GPS L1 C/A PRNs."""

# Besides PRN 24, gpssim.bin contains 05, 10, 12, 13, 14, 15, 18, 20, 23, and 28.

from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from math import ceil
from os import cpu_count
from pathlib import Path

import numpy as np
from scipy.signal import correlate, resample_poly

from helper_functions import *
from prn_codes import PRN_CODES


def search_prn(chips: np.ndarray, iq: np.ndarray, dopplers: range) -> tuple[range, np.ndarray]:
    # Sample the PRN at the resampled I/Q rate.
    code = resample_prn(chips, CA_CHIP_RATE_HZ * 2)
    t = np.arange(len(code)) / (CA_CHIP_RATE_HZ * 2)

    delays = range(len(code))
    scores = np.zeros((len(dopplers), len(delays)))
    for row, j in enumerate(dopplers):
        carrier = np.exp(1j * 2 * np.pi * j * t)
        for i in delays:
            # Apply the trial code delay.
            delayed_code = np.roll(code, i)
            # Shift the local code to the trial Doppler.
            reference = delayed_code * carrier

            correlation = np.abs(correlate(iq, reference, mode="valid", method="fft"))
            scores[row, i] = correlation[np.argmax(correlation)]

    return delays, scores


def plot_detection(
    prn: int,
    delays: range,
    dopplers: range,
    scores: np.ndarray,
    output_dir: Path,
) -> int | None:
    peak = np.max(scores)
    background = np.mean(scores)
    threshold_factor = 6.0  # Example starting value; calibrate with your data.
    if peak > threshold_factor * background:
        plot_surface_with_peak(
            delays,
            dopplers,
            scores,
            output_dir / f"prn_{prn:02d}.png",
            xlabel="Code delay (samples)",
            ylabel="Doppler (Hz)",
            zlabel="Correlation magnitude",
            title=f"PRN {prn:02d} code and Doppler search",
        )
        return prn
    return None


def search_and_plot(prn: int, iq: np.ndarray, dopplers: range, output_dir: Path) -> int | None:
    delays, scores = search_prn(PRN_CODES[prn - 1], iq, dopplers)
    return plot_detection(prn, delays, dopplers, scores, output_dir)


def main() -> None:
    # Read one millisecond of I/Q.
    N = round(PLUTO_SAMPLE_RATE_HZ * 0.001)
    iq = read_iq("gps-sdr-sim/gpssim-2026-11-27.bin", num_samples=N)

    iq = resample_poly(iq, up=1023, down=1300)

    dopplers = range(-7000, 7001, 500)
    prns = range(1, len(PRN_CODES) + 1)
    output_dir = Path("code_search")
    output_dir.mkdir(exist_ok=True)

    workers = cpu_count() or 1
    with ProcessPoolExecutor() as pool:
        if len(prns) >= workers:
            results = pool.map(search_and_plot, prns, repeat(iq), repeat(dopplers), repeat(output_dir))
        else:
            # With few PRNs, give workers separate groups of Doppler bins.
            bins_per_job = ceil(len(dopplers) * len(prns) / workers)
            chunks = [
                dopplers[start : start + bins_per_job]
                for start in range(0, len(dopplers), bins_per_job)
            ]
            searches = {
                prn: [pool.submit(search_prn, PRN_CODES[prn - 1], iq, chunk) for chunk in chunks]
                for prn in prns
            }

            plots = []
            for prn, jobs in searches.items():
                parts = [job.result() for job in jobs]
                delays = parts[0][0]
                scores = np.concatenate([part_scores for _, part_scores in parts], axis=0)
                plots.append(pool.submit(plot_detection, prn, delays, dopplers, scores, output_dir))
            results = (plot.result() for plot in plots)

        for prn in results:
            if prn is not None:
                print(prn)


if __name__ == "__main__":
    main()
