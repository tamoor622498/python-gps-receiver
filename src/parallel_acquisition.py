"""Parallel code-delay and Doppler search for all GPS L1 C/A PRNs."""

# Besides PRN 24, gpssim.bin contains 05, 10, 12, 13, 14, 15, 18, 20, 23, and 28.

from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from helper_functions import *
from prn_codes import PRN_CODES


def main() -> None:
    # Read one millisecond of I/Q.
    N = round(PLUTO_SAMPLE_RATE_HZ * 0.001)
    iq = read_iq("gps-sdr-sim/gpssim-2026-11-27.bin", num_samples=N)

    iq = resample_poly(iq, up=1023, down=1300)

    dopplers = range(-10000, 10001, 500)
    output_dir = Path("code_search")
    output_dir.mkdir(exist_ok=True)

    for prn, chips in enumerate(PRN_CODES, start=1):
        # Sample the PRN at the resampled I/Q rate.
        code = resample_prn(chips, CA_CHIP_RATE_HZ * 2)
        t = np.arange(len(code)) / (CA_CHIP_RATE_HZ * 2)

        delays = range(len(code))
        scores = np.zeros((len(dopplers), len(delays)))
        code_fft_conj = np.fft.fft(code).conj()
        for row, j in enumerate(dopplers):
            carrier = np.exp(-1j * 2 * np.pi * j * t)
            mixed_fft = np.fft.fft(iq * carrier)
            # Circular correlation evaluates every code delay at once.
            scores[row] = np.abs(np.fft.ifft(mixed_fft * code_fft_conj))

        peak = np.max(scores)
        background = np.mean(scores)

        threshold_factor = 6.0  # Example starting value; calibrate with your data.
        if (peak > threshold_factor * background):
            peak_row, peak_column = np.unravel_index(
                np.argmax(scores), scores.shape
            )
            print(f"PRN: {prn}")
            print(f"Code delay: {delays[peak_column]} samples")
            print(f"Doppler: {dopplers[peak_row]} Hz")
            print(f"Sample rate: {CA_CHIP_RATE_HZ * 2} samples/s")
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


if __name__ == "__main__":
    main()
