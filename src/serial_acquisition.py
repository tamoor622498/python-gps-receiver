# Implaments a serial acquisition search for PRNs.
# Ideally, this is the slowest way of finding a PRN
# Besides PRN 24, gpssim.bin contains 05, 10, 12, 13, 14, 15, 18, 20, 23, and 28.

from prn_codes import PRN_CODES
from helper_functions import *
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import correlate, correlation_lags

def main() -> None:
    # Grab one sec of the IQ
    N = round(PLUTO_SAMPLE_RATE_HZ*0.005)
    iq = read_iq("gps-sdr-sim/gpssim.bin", num_samples=N)
    # plot_fft(samples=iq, image_path="test", sample_rate_hz=PLUTO_SAMPLE_RATE_HZ)

    # Get a PRN code (PRN_NUMB -1)
    chips = PRN_CODES[24 -1]
    # resample for iq rate
    code = resample_prn(chips, PLUTO_SAMPLE_RATE_HZ)

    # Apply code delay (since corr power is low if not lined up)
    delayed_code = np.roll(code, 1008)

    # Shift the local code to +1500 Hz.
    t = np.arange(len(code)) / PLUTO_SAMPLE_RATE_HZ
    reference = delayed_code * np.exp(1j * 2 * np.pi * 1500 * t)

    correlation = correlate(iq, reference, mode="full", method="direct")
    lags = correlation_lags(len(iq), len(reference), mode="full")

    plot_correlation(correlation, lags, "correlation.png")

if __name__ == "__main__":
    main()