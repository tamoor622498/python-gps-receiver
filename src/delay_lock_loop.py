"""Simple Delay Lock Loop."""

# Besides PRN 24, gpssim.bin contains 05, 10, 12, 13, 14, 15, 18, 20, 23, and 28.

from pathlib import Path

import numpy as np
from scipy.signal import resample_poly, correlate
import matplotlib.pyplot as plt

from helper_functions import *
from prn_codes import PRN_CODES


def main() -> None:
    # PRN values found from acq
    prn = 24
    code_delay_samples = 794
    doppler_hz = 1500
    sample_rate_hz = 2046000

    # Read one millisecond of IQ and resample.
    N = round(PLUTO_SAMPLE_RATE_HZ * 0.001)
    iq = read_iq("gps-sdr-sim/gpssim-2026-11-27.bin", num_samples=N)
    iq = resample_poly(iq, up=1023, down=1300)

    # Grab PRN code and resample to two samples per chip
    chips = PRN_CODES[prn - 1]
    code = resample_prn(chips, sample_rate_hz)

    # Remove the course dopler from iq to push code into baseband
    # Only applying correction for PRN 24
    # Make a carrier at -1500mhz and muliply in freq to move back
    t = np.arange(len(iq)) / sample_rate_hz
    carrier = np.exp(-1j * 2 * np.pi * doppler_hz * t)
    #Dopler corrected and correctly sampled IQ
    iq_baseband = iq * carrier

    # Roll code to currently expected correct value
    # We are using a early/late loop, this will sit at the center of early and late
    prompt_code = np.roll(code, code_delay_samples)
    # Grab one early code
    early_code = np.roll(code, code_delay_samples - 1)
    # Grab one late code
    late_code  = np.roll(code, code_delay_samples + 1)

    # How much does the code match with the IQ?
    prompt = correlate(iq_baseband, prompt_code, mode="valid", method="direct")[0]

    early = correlate(iq_baseband, early_code, mode="valid", method="direct")[0]

    late = correlate(iq_baseband, late_code, mode="valid", method="direct")[0]

    print("Early magnitude:", np.abs(early))
    print("Prompt magnitude:", np.abs(prompt))
    print("Late magnitude:", np.abs(late))

    E = np.abs(early)
    L = np.abs(late)

    error = (L - E) / (L + E)

    print("DLL error:", error)

    gain = 0.5
    delay_estimate = float(code_delay_samples)

    correction_samples = gain * error
    delay_estimate += correction_samples

    print("Correction:", correction_samples, "samples")
    print("Updated delay:", delay_estimate, "samples")

    sample_positions = np.arange(len(code))

    prompt_code = np.interp(
        sample_positions - delay_estimate,
        sample_positions,
        code,
        period=len(code),
    )
    prompt = correlate(
    iq_baseband, prompt_code, mode="valid", method="direct"
    )[0]

    print("Updated Prompt magnitude:", np.abs(prompt))

    early_code = np.interp(
        sample_positions - (delay_estimate - 1.0),
        sample_positions,
        code,
        period=len(code),
    )

    late_code = np.interp(
        sample_positions - (delay_estimate + 1.0),
        sample_positions,
        code,
        period=len(code),
    )

    early = correlate(
        iq_baseband, early_code, mode="valid", method="direct"
    )[0]

    late = correlate(
        iq_baseband, late_code, mode="valid", method="direct"
    )[0]

    E = np.abs(early)
    L = np.abs(late)
    updated_error = (L - E) / (L + E)

    print("Updated Early magnitude:", E)
    print("Updated Late magnitude:", L)
    print("Updated DLL error:", updated_error)

    # Read a longer section from the beginning of the same recording.
    duration_ms = 1000
    num_samples = round(PLUTO_SAMPLE_RATE_HZ * duration_ms / 1000)

    longer_iq = read_iq(
        "gps-sdr-sim/gpssim-2026-11-27.bin",
        num_samples=num_samples,
    )
    longer_iq = resample_poly(longer_iq, up=1023, down=1300)

    samples_per_ms = len(code)

    # Include the error that produced your first correction.
    error_history = [error]
    times_ms = [1.0]
    # NEW: Record the delay after the first correction.
    delay_history = [delay_estimate]

    # Continue from the second millisecond.
    # delay_estimate already contains your first correction.
    for start in range(
        samples_per_ms,
        len(longer_iq) - samples_per_ms + 1,
        samples_per_ms,
    ):
        block = longer_iq[start:start + samples_per_ms]

        # Remove Doppler with a continuous time reference.
        t = (start + sample_positions) / sample_rate_hz
        carrier = np.exp(-1j * 2 * np.pi * doppler_hz * t)
        block_baseband = block * carrier

        magnitudes = []

        for offset in (-1.0, 1.0):
            local_code = np.interp(
                sample_positions - (delay_estimate + offset),
                sample_positions,
                code,
                period=len(code),
            )

            value = correlate(
                block_baseband,
                local_code,
                mode="valid",
                method="direct",
            )[0]

            magnitudes.append(np.abs(value))

        E, L = magnitudes

        if E + L == 0:
            raise RuntimeError("Early and Late are both zero")

        error = (L - E) / (L + E)

        error_history.append(error)
        times_ms.append(
            1000 * (start + samples_per_ms) / sample_rate_hz
        )

        delay_estimate += gain * error
        # NEW: Record the delay after each correction.
        delay_history.append(delay_estimate)

    plt.figure(figsize=(9, 4))
    plt.plot(times_ms, error_history)
    plt.axhline(0, color="black", linewidth=0.8)
    plt.xlabel("Elapsed time at correction (ms)")
    plt.ylabel("DLL error: (Late - Early) / (Late + Early)")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("dll_error.png", dpi=160)
    plt.close()

    # NEW: Plot the delay estimate after each correction.
    plt.figure(figsize=(9, 4))
    plt.plot(times_ms, delay_history)
    plt.xlabel("Elapsed time at correction (ms)")
    plt.ylabel("Estimated code delay (samples)")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("dll_delay.png", dpi=160)
    plt.close()

    print("Final delay:", delay_estimate, "samples")


if __name__ == "__main__":
    main()
