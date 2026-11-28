"""GPS L1 C/A codes and I/Q tools for acquisition."""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from numpy.typing import ArrayLike
from scipy.signal import find_peaks

if __package__:
    from .prn_codes import PRN_CODES as PRN_CODES
else:
    from prn_codes import PRN_CODES as PRN_CODES


GPS_L1_FREQUENCY_HZ = 1_575_420_000
CA_CHIP_RATE_HZ = 1_023_000
CA_CODE_LENGTH = 1023
CA_CODE_PERIOD_S = CA_CODE_LENGTH / CA_CHIP_RATE_HZ

# Sample rates used by the project's Pluto-format and RTL-SDR-format files.
PLUTO_SAMPLE_RATE_HZ = 2_600_000
RTL_SDR_SAMPLE_RATE_HZ = 2_400_000


def resample_prn(chips: ArrayLike, sample_rate_hz: float) -> np.ndarray:
    """Sample GPS L1 C/A chips at the I/Q sample rate, starting at chip zero."""
    chips = np.asarray(chips)
    if chips.ndim != 1:
        raise ValueError("chips must be a one-dimensional array")
    if not np.isfinite(sample_rate_hz) or sample_rate_hz <= 0:
        raise ValueError("sample_rate_hz must be finite and positive")

    # Round each boundary up to the first sample at or after that chip begins.
    chip_boundaries = np.arange(chips.size + 1)
    sample_boundaries = np.ceil(chip_boundaries * sample_rate_hz / CA_CHIP_RATE_HZ)

    # Adjacent boundaries give the number of samples that hold each chip value.
    repeats = np.diff(sample_boundaries.astype(int))
    return np.repeat(chips, repeats)


def read_iq(
    path: str | Path, sample_format: str = "sc16", num_samples: int | None = None
) -> np.ndarray:
    """Read interleaved I/Q as complex64 samples in raw sample units.

    Use sc16 for signed little-endian 16-bit data, sc8 for signed 8-bit
    data, or cu8 for unsigned 8-bit data centered at 128. num_samples
    limits the number of complex samples read. None reads the entire file.
    """
    formats = {
        "sc16": np.dtype("<i2"),
        "sc8": np.dtype("i1"),
        "cu8": np.dtype("u1"),
    }
    dtype = formats.get(sample_format)
    if dtype is None:
        raise ValueError("sample_format must be 'sc16', 'sc8', or 'cu8'")
    if num_samples is not None and num_samples < 0:
        raise ValueError("num_samples must be nonnegative")

    bytes_per_sample = 2 * dtype.itemsize
    byte_count = -1 if num_samples is None else num_samples * bytes_per_sample
    raw = np.fromfile(path, dtype=np.uint8, count=byte_count)
    if raw.size % bytes_per_sample:
        raise ValueError("I/Q file ends with an incomplete complex sample")

    pairs = raw.view(dtype).reshape(-1, 2)
    samples = np.empty(len(pairs), dtype=np.complex64)
    samples.real = pairs[:, 0]
    samples.imag = pairs[:, 1]
    if sample_format == "cu8":
        samples -= 128 + 128j
    return samples


def plot_with_peak(
    x: ArrayLike,
    y: ArrayLike,
    image_path: str | Path,
    *,
    xlabel: str = "x",
    ylabel: str = "y",
    title: str = "",
) -> None:
    """Save a line plot and label the first point with the highest finite y value."""
    x = np.asarray(x)
    y = np.asarray(y)
    if x.ndim != 1 or x.shape != y.shape:
        raise ValueError("x and y must be one-dimensional arrays of the same length")
    if np.iscomplexobj(x) or np.iscomplexobj(y):
        raise ValueError("x and y must contain real values")

    valid_points = np.flatnonzero(np.isfinite(x) & np.isfinite(y))
    if valid_points.size == 0:
        raise ValueError("x and y must contain at least one finite point")
    peak = valid_points[np.argmax(y[valid_points])]
    peak_x, peak_y = x[peak], y[peak]

    figure = Figure()
    axes = figure.subplots()
    axes.plot(x, y)
    axes.annotate(
        f"x = {peak_x:,.8g}\ny = {peak_y:,.8g}",
        xy=(peak_x, peak_y),
        xytext=(24, -14),
        textcoords="offset points",
        arrowprops={"arrowstyle": "->"},
    )
    axes.set(xlabel=xlabel, ylabel=ylabel, title=title)
    axes.grid()
    figure.savefig(image_path, dpi=150, bbox_inches="tight")


def plot_surface_with_peak(
    x: ArrayLike,
    y: ArrayLike,
    z: ArrayLike,
    image_path: str | Path,
    *,
    xlabel: str = "x",
    ylabel: str = "y",
    zlabel: str = "z",
    title: str = "",
) -> None:
    """Save a 3D surface with its maximum marked. Rows of z correspond to y."""
    x = np.asarray(x)
    y = np.asarray(y)
    z = np.asarray(z)
    if x.ndim != 1 or y.ndim != 1 or z.shape != (y.size, x.size) or z.size == 0:
        raise ValueError("z must have shape (len(y), len(x)) for nonempty 1-D axes")
    if any(np.iscomplexobj(values) or not np.isfinite(values).all() for values in (x, y, z)):
        raise ValueError("x, y, and z must contain finite real values")

    grid_x, grid_y = np.meshgrid(x, y)
    row, col = np.unravel_index(np.argmax(z), z.shape)
    peak_x, peak_y, peak_z = x[col], y[row], z[row, col]

    figure = Figure(figsize=(9, 6))
    axes = figure.add_subplot(projection="3d")
    axes.plot_surface(grid_x, grid_y, z, cmap="viridis", rstride=1, cstride=1)
    axes.scatter(
        peak_x,
        peak_y,
        peak_z,
        color="tab:red",
        label=f"Peak\nx = {peak_x:,.8g}, y = {peak_y:,.8g}\nz = {peak_z:,.8g}",
    )
    axes.set(xlabel=xlabel, ylabel=ylabel, title=title)
    axes.set_zlabel(zlabel, labelpad=14)
    axes.legend(loc="upper left")
    figure.savefig(image_path, dpi=150, bbox_inches="tight")


def plot_fft(
    samples: ArrayLike,
    image_path: str | Path,
    *,
    sample_rate_hz: float | None = None,
) -> None:
    """Save the FFT magnitude of a one-dimensional sample array as an image."""
    samples = np.asarray(samples)
    if samples.ndim != 1 or samples.size == 0:
        raise ValueError("samples must be a nonempty one-dimensional array")

    sample_spacing = 1.0
    frequency_label = "Frequency (cycles/sample)"
    if sample_rate_hz is not None:
        if not np.isfinite(sample_rate_hz) or sample_rate_hz <= 0:
            raise ValueError("sample_rate_hz must be finite and positive")
        sample_spacing = 1 / sample_rate_hz
        frequency_label = "Frequency (Hz)"

    frequencies = np.fft.fftfreq(samples.size, d=sample_spacing)
    spectrum = np.fft.fft(samples)

    figure = Figure(figsize=(9, 4), layout="constrained")
    axes = figure.subplots()
    axes.plot(np.fft.fftshift(frequencies), np.abs(np.fft.fftshift(spectrum)))
    axes.set(xlabel=frequency_label, ylabel="FFT magnitude")
    axes.grid(alpha=0.3)
    figure.savefig(image_path, dpi=150)


def plot_correlation(
    correlation: ArrayLike, lags: ArrayLike, image_path: str | Path
) -> None:
    """Save correlation magnitude versus lag and label prominent peaks."""
    correlation = np.asarray(correlation)
    lags = np.asarray(lags)
    if correlation.ndim != 1 or correlation.size == 0 or lags.shape != correlation.shape:
        raise ValueError("correlation and lags must be nonempty 1-D arrays of the same length")

    magnitude = np.abs(correlation)
    peaks, _ = find_peaks(magnitude, prominence=0.25 * magnitude.max())

    figure = Figure(figsize=(9, 4), layout="constrained")
    axes = figure.subplots()
    axes.plot(lags, magnitude)
    for peak in peaks:
        lag = lags[peak]
        height = magnitude[peak]
        axes.annotate(
            f"{lag:,} samples\n{height:,.0f}",
            (lag, height),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    axes.margins(y=0.15)
    axes.set(xlabel="Lag (samples)", ylabel="Correlation magnitude")
    axes.grid(alpha=0.3)
    figure.savefig(image_path, dpi=150)
