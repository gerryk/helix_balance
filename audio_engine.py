"""
audio_engine.py
---------------
Handles audio playback and recording via the Helix USB audio interface.

The Helix appears on the host computer as a standard USB audio device.
Playback sends signal INTO the Helix (its instrument input), and recording
captures the processed output coming BACK from the Helix.

We use sounddevice for full-duplex (simultaneous play + record) operation,
and generate pink noise as the test signal — a spectrally-balanced choice
that exercises the full audio path at a known, consistent level.

NOTE: If your patches have a Noise Gate block, set its threshold low enough
that it opens with the pink noise test signal (default generated at -12 dBFS RMS).
"""

from __future__ import annotations

import logging
import numpy as np
from typing import Optional

try:
    import sounddevice as sd
    _SD_AVAILABLE = True
except ImportError:
    _SD_AVAILABLE = False
    sd = None  # type: ignore

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Device discovery
# ---------------------------------------------------------------------------

def _require_sd() -> None:
    """Raise ImportError if sounddevice is not installed."""
    if not _SD_AVAILABLE:
        raise ImportError(
            "sounddevice is required for audio playback/recording.\n"
            "Install it with: pip install sounddevice"
        )


def list_audio_devices() -> list[dict]:
    """Return a list of all available audio devices as dicts."""
    _require_sd()
    devices = sd.query_devices()
    result = []
    for i, dev in enumerate(devices):
        result.append({
            "index": i,
            "name": dev["name"],
            "max_input_channels": dev["max_input_channels"],
            "max_output_channels": dev["max_output_channels"],
            "default_samplerate": dev["default_samplerate"],
            "hostapi": sd.query_hostapis(dev["hostapi"])["name"],
        })
    return result


def find_device_index(name_substring: str, kind: str = "both") -> Optional[int]:
    """
    Find an audio device index by substring match on its name.

    Args:
        name_substring: Case-insensitive substring to match in the device name.
        kind: "input", "output", or "both" — filter by device capability.

    Returns:
        Device index, or None if not found.
    """
    _require_sd()
    for dev in list_audio_devices():
        if name_substring.lower() not in dev["name"].lower():
            continue
        if kind == "input" and dev["max_input_channels"] == 0:
            continue
        if kind == "output" and dev["max_output_channels"] == 0:
            continue
        logger.debug("Matched audio device: [%d] %s", dev["index"], dev["name"])
        return dev["index"]
    return None


# ---------------------------------------------------------------------------
# Test signal generation
# ---------------------------------------------------------------------------

def generate_pink_noise(
    duration_seconds: float,
    sample_rate: int,
    channels: int,
    level_dbfs: float = -12.0,
    fade_ms: float = 50.0,
) -> np.ndarray:
    """
    Generate pink noise (1/f spectrum) as a test signal.

    Pink noise is preferred over white noise for audio measurements because its
    spectrum approximates natural and musical material — equal energy per octave.

    The signal is normalised to the requested RMS level in dBFS and faded in/out
    to avoid clicks when starting/stopping playback.

    Args:
        duration_seconds: Length of generated signal.
        sample_rate: Sample rate in Hz.
        channels: Number of channels (1 = mono, 2 = stereo).
        level_dbfs: Target RMS level in dBFS (negative value). Default -12 dBFS
                    is loud enough to open typical Noise Gate blocks.
        fade_ms: Fade-in / fade-out duration in milliseconds.

    Returns:
        numpy float32 array of shape (n_samples, channels).
    """
    n_samples = int(duration_seconds * sample_rate)

    # Voss-McCartney algorithm for pink noise — simple and efficient
    # We generate one mono channel then copy / decorrelate for multi-channel
    pink_mono = _voss_pink_noise(n_samples)

    # Normalise to the requested RMS level
    rms = np.sqrt(np.mean(pink_mono ** 2))
    if rms > 0:
        target_rms = 10 ** (level_dbfs / 20.0)
        pink_mono *= target_rms / rms

    # Hard-clip safety (should never trigger at -12 dBFS but just in case)
    pink_mono = np.clip(pink_mono, -1.0, 1.0)

    # Apply fade-in / fade-out
    fade_samples = int(fade_ms * sample_rate / 1000)
    if fade_samples > 0 and n_samples > 2 * fade_samples:
        fade_in = np.linspace(0.0, 1.0, fade_samples)
        fade_out = np.linspace(1.0, 0.0, fade_samples)
        pink_mono[:fade_samples] *= fade_in
        pink_mono[-fade_samples:] *= fade_out

    # Build multi-channel array; decorrelate stereo channels slightly
    if channels == 1:
        signal = pink_mono[:, np.newaxis].astype(np.float32)
    else:
        # Right channel: roll by ~5 ms to decorrelate without phase issues
        roll_samples = max(1, int(0.005 * sample_rate))
        right = np.roll(pink_mono, roll_samples)
        signal = np.stack([pink_mono, right], axis=1).astype(np.float32)
        # Add remaining channels as copies of the first
        if channels > 2:
            extras = [pink_mono[:, np.newaxis]] * (channels - 2)
            signal = np.concatenate([signal] + extras, axis=1).astype(np.float32)

    logger.debug(
        "Generated %.1fs pink noise @ %.1f dBFS RMS, %d ch, %d Hz",
        duration_seconds, level_dbfs, channels, sample_rate,
    )
    return signal


def _voss_pink_noise(n_samples: int) -> np.ndarray:
    """
    Voss-McCartney pink noise algorithm.
    Produces a normalised (0 mean, unit variance) pink noise array.
    """
    n_rows = 16  # more rows → better 1/f approximation
    array = np.zeros((n_samples, n_rows))
    for i in range(n_rows):
        # Each row updates at a different power-of-two rate
        step = 2 ** i
        indices = np.arange(0, n_samples, step)
        values = np.random.randn(len(indices))
        for j, idx in enumerate(indices):
            end = min(idx + step, n_samples)
            array[idx:end, i] = values[j]

    pink = array.sum(axis=1)
    # Normalise
    std = pink.std()
    if std > 0:
        pink /= std
    return pink


def generate_sine_sweep(
    duration_seconds: float,
    sample_rate: int,
    channels: int,
    f_start: float = 20.0,
    f_end: float = 20000.0,
    level_dbfs: float = -12.0,
) -> np.ndarray:
    """
    Generate a logarithmic sine sweep from f_start to f_end Hz.

    Useful as an alternative test signal that avoids triggering compressors
    in the same way pink noise might.
    """
    n_samples = int(duration_seconds * sample_rate)
    t = np.linspace(0, duration_seconds, n_samples)

    # Log-frequency sweep
    k = duration_seconds / np.log(f_end / f_start)
    phase = 2 * np.pi * f_start * k * (np.exp(t / k) - 1)
    mono = np.sin(phase).astype(np.float64)

    # Scale to target level (peak, not RMS, since sine RMS = peak/√2)
    target_peak = 10 ** (level_dbfs / 20.0)
    mono *= target_peak

    mono = np.clip(mono, -1.0, 1.0).astype(np.float32)

    if channels == 1:
        return mono[:, np.newaxis]
    return np.tile(mono[:, np.newaxis], (1, channels))


# ---------------------------------------------------------------------------
# Full-duplex playback + recording
# ---------------------------------------------------------------------------

class AudioEngine:
    """
    Full-duplex audio I/O via a named device (e.g. 'Helix').

    Usage:
        engine = AudioEngine(config['audio'])
        test_signal = generate_pink_noise(10, 48000, 2)
        recording = engine.play_and_record(test_signal)
    """

    def __init__(self, config: dict):
        """
        Args:
            config: The 'audio' section of the main config dict, containing:
                - device_name (str): substring to match in device name
                - sample_rate (int): e.g. 48000
                - channels (int): e.g. 2
        """
        self.device_name: str = config.get("device_name", "Helix")
        self.sample_rate: int = int(config.get("sample_rate", 48000))
        self.channels: int = int(config.get("channels", 2))
        self._device_index: Optional[int] = None

    # -- Device management ---------------------------------------------------

    def find_device(self) -> int:
        """
        Locate the Helix audio device index.

        Returns:
            Device index for use with sounddevice.

        Raises:
            ImportError: If sounddevice is not installed.
            RuntimeError: If the device cannot be found.
        """
        _require_sd()
        idx = find_device_index(self.device_name, kind="both")
        if idx is None:
            available = [d["name"] for d in list_audio_devices()]
            raise RuntimeError(
                f"Audio device matching '{self.device_name}' not found.\n"
                f"Available devices:\n"
                + "\n".join(f"  [{i}] {n}" for i, n in enumerate(available))
            )
        self._device_index = idx
        logger.info("Using audio device: [%d] %s", idx,
                    sd.query_devices(idx)["name"])
        return idx

    # -- Playback + recording ------------------------------------------------

    def play_and_record(self, signal: np.ndarray) -> np.ndarray:
        """
        Play `signal` through the Helix and simultaneously record its output.

        The playback and recording share the same time window so that we
        capture exactly what the Helix does to the test signal.

        Args:
            signal: float32 array of shape (n_samples, channels) to play.

        Returns:
            Recorded audio: float32 array of shape (n_samples, channels).
        """
        device_idx = self._device_index or self.find_device()

        dev_info = sd.query_devices(device_idx)
        play_channels = min(self.channels, dev_info["max_output_channels"])
        rec_channels = min(self.channels, dev_info["max_input_channels"])

        if play_channels == 0:
            raise RuntimeError(
                f"Device '{dev_info['name']}' has no output channels."
            )
        if rec_channels == 0:
            raise RuntimeError(
                f"Device '{dev_info['name']}' has no input channels."
            )

        # Trim signal to match available output channels
        if signal.ndim == 1:
            signal = signal[:, np.newaxis]
        signal_trimmed = signal[:, :play_channels]

        logger.info(
            "Playing %d samples (%.2fs) @ %d Hz, %d out / %d in channels",
            len(signal_trimmed), len(signal_trimmed) / self.sample_rate,
            self.sample_rate, play_channels, rec_channels,
        )

        try:
            recording = sd.playrec(
                signal_trimmed,
                samplerate=self.sample_rate,
                input_mapping=list(range(1, rec_channels + 1)),
                output_mapping=list(range(1, play_channels + 1)),
                device=device_idx,
                dtype="float32",
                blocking=True,
            )
        except sd.PortAudioError as exc:
            raise RuntimeError(
                f"Audio I/O error on device '{dev_info['name']}': {exc}\n"
                "Check that the Helix is connected, powered on, and not "
                "in use by another application."
            ) from exc

        logger.info("Recording complete — %d samples captured", len(recording))
        return recording

    def record_only(self, duration_seconds: float) -> np.ndarray:
        """
        Record from the Helix without playing anything.

        Useful for capturing ambient noise floor or a live instrument.
        """
        device_idx = self._device_index or self.find_device()
        dev_info = sd.query_devices(device_idx)
        rec_channels = min(self.channels, dev_info["max_input_channels"])

        n_samples = int(duration_seconds * self.sample_rate)
        recording = sd.rec(
            n_samples,
            samplerate=self.sample_rate,
            channels=rec_channels,
            device=device_idx,
            dtype="float32",
            blocking=True,
        )
        return recording
