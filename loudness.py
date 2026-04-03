"""
loudness.py
-----------
Measures the integrated loudness of audio in LUFS (Loudness Units Full Scale),
following the ITU-R BS.1770-4 standard via the pyloudnorm library.

LUFS (also known as LKFS) is the industry standard for loudness normalisation
in broadcast, streaming, and music production. It accounts for human auditory
perception better than simple RMS or peak measurements.

pyloudnorm implements the full BS.1770-4 algorithm including:
  - K-weighting filter (pre-filter + RLB weighting)
  - Gating (blocks below -70 LUFS absolute and -10 LUFS relative are excluded)
  - Integrated loudness measurement over the entire signal

Minimum measurement duration for a meaningful integrated LUFS reading is
around 0.4 seconds, but 5-10 seconds gives a reliable stable number.
"""

from __future__ import annotations

import logging
import numpy as np

try:
    import pyloudnorm as pyln
    _PYLOUDNORM_AVAILABLE = True
except ImportError:
    _PYLOUDNORM_AVAILABLE = False

logger = logging.getLogger(__name__)

# ITU-R BS.1770 defines "digital silence" gating threshold at -70 LUFS.
# Signals quieter than this are not considered valid measurements.
SILENCE_THRESHOLD_LUFS = -70.0


# ---------------------------------------------------------------------------
# Public measurement functions
# ---------------------------------------------------------------------------

def measure_lufs(audio: np.ndarray, sample_rate: int) -> float:
    """
    Measure the integrated loudness of an audio signal in LUFS.

    Uses the ITU-R BS.1770-4 algorithm (K-weighted, gated).

    Args:
        audio: float32 or float64 array of shape (n_samples,) or
               (n_samples, channels).
        sample_rate: Sample rate of the audio in Hz.

    Returns:
        Integrated loudness in LUFS. Returns -inf for silence / signals that
        are entirely below the gating threshold.

    Raises:
        ImportError: If pyloudnorm is not installed.
        ValueError: If the audio array is empty or has an unsupported shape.
    """
    if not _PYLOUDNORM_AVAILABLE:
        raise ImportError(
            "pyloudnorm is required for LUFS measurement.\n"
            "Install it with: pip install pyloudnorm"
        )

    audio = _validate_audio(audio)

    meter = pyln.Meter(sample_rate)  # BS.1770-4 meter

    # pyloudnorm expects (n_samples, channels) for multi-channel or
    # (n_samples,) for mono
    if audio.ndim == 1:
        loudness = meter.integrated_loudness(audio)
    else:
        loudness = meter.integrated_loudness(audio)

    if np.isinf(loudness) and loudness < 0:
        logger.debug("Signal is below gating threshold (effectively silence)")
    else:
        logger.debug("Integrated loudness: %.2f LUFS", loudness)

    return float(loudness)


def measure_rms_dbfs(audio: np.ndarray) -> float:
    """
    Measure the RMS level of an audio signal in dBFS.

    Args:
        audio: Audio array (any shape).

    Returns:
        RMS level in dBFS. Returns -inf for silence.
    """
    flat = audio.flatten()
    rms = np.sqrt(np.mean(flat.astype(np.float64) ** 2))
    if rms == 0:
        return float("-inf")
    return float(20.0 * np.log10(rms))


def measure_peak_dbfs(audio: np.ndarray) -> float:
    """
    Measure the true peak level of an audio signal in dBFS.

    Args:
        audio: Audio array (any shape).

    Returns:
        Peak level in dBFS.
    """
    peak = np.max(np.abs(audio.flatten().astype(np.float64)))
    if peak == 0:
        return float("-inf")
    return float(20.0 * np.log10(peak))


def is_silent(audio: np.ndarray, threshold_dbfs: float = -60.0) -> bool:
    """
    Check whether a recording is effectively silent.

    Used to detect cases where the Helix is not connected or the patch
    has no signal (e.g. output muted, gate fully closed).

    Args:
        audio: Audio array.
        threshold_dbfs: Signals below this RMS level are considered silent.

    Returns:
        True if the signal is below threshold_dbfs RMS.
    """
    return measure_rms_dbfs(audio) < threshold_dbfs


def compute_level_adjustment(
    measured_lufs: float,
    target_lufs: float,
    current_level_db: float,
    level_min_db: float = -20.0,
    level_max_db: float = 20.0,
) -> tuple[float, bool]:
    """
    Calculate the new output level needed to hit the target loudness.

    The adjustment assumes a linear relationship between the output level
    parameter (in dB) and the perceived loudness — valid as long as no
    dynamic processing (compression, limiting) is in the signal path
    between the Output block and the measurement point.

    Args:
        measured_lufs: Measured integrated loudness in LUFS.
        target_lufs: Desired integrated loudness in LUFS.
        current_level_db: Current Output block level in dB.
        level_min_db: Minimum allowed level (Helix lower bound, default -20 dB).
        level_max_db: Maximum allowed level (Helix upper bound, default +20 dB).

    Returns:
        Tuple of (new_level_db, was_clamped):
            - new_level_db: The recommended new Output block level in dB.
            - was_clamped: True if the value hit the min/max boundary,
                           meaning the loudness target may not be fully achievable.
    """
    if np.isinf(measured_lufs):
        logger.warning(
            "Cannot compute adjustment — measured LUFS is -inf (silence). "
            "Check that the Helix is producing signal."
        )
        return current_level_db, False

    delta_db = target_lufs - measured_lufs
    new_level = current_level_db + delta_db

    clamped = False
    if new_level < level_min_db:
        logger.warning(
            "Required level %.2f dB is below minimum %.2f dB — clamping.",
            new_level, level_min_db,
        )
        new_level = level_min_db
        clamped = True
    elif new_level > level_max_db:
        logger.warning(
            "Required level %.2f dB exceeds maximum %.2f dB — clamping.",
            new_level, level_max_db,
        )
        new_level = level_max_db
        clamped = True

    logger.debug(
        "Level adjustment: %.2f LUFS measured → %.2f LUFS target, "
        "delta=%.2f dB, %+.2f dB → %+.2f dB",
        measured_lufs, target_lufs, delta_db, current_level_db, new_level,
    )
    return round(new_level, 4), clamped


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _validate_audio(audio: np.ndarray) -> np.ndarray:
    """Validate and normalise the shape / dtype of an audio array."""
    if audio is None or audio.size == 0:
        raise ValueError("Audio array is empty.")

    audio = np.asarray(audio, dtype=np.float64)

    if audio.ndim > 2:
        raise ValueError(
            f"Unsupported audio shape {audio.shape}. "
            "Expected (n_samples,) or (n_samples, channels)."
        )

    # Some sounddevice recordings have channels as last axis — ensure it's so
    if audio.ndim == 2 and audio.shape[0] < audio.shape[1]:
        # Looks like (channels, samples) — transpose
        logger.debug("Transposing audio from (channels, samples) to (samples, channels)")
        audio = audio.T

    return audio
