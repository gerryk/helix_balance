"""
midi_control.py
---------------
Sends MIDI messages to a connected Line 6 Helix over USB.

The Helix exposes a class-compliant USB MIDI port alongside its USB audio
interface. No additional driver is needed on macOS/Linux; on Windows, the
Line 6 Helix ASIO driver provides the MIDI port.

MIDI addressing on the Helix
-----------------------------
The Helix has 8 Setlists, each with 32 Presets (0-indexed), giving 256
addressable presets per device.

To select a preset:
  1. Send Bank Select MSB (CC 0) — always 0 on the Helix
  2. Send Bank Select LSB (CC 32) — the setlist index (0-7)
  3. Send Program Change — the preset index within the setlist (0-31)

The Helix responds on MIDI channel 1 (index 0) by default, but this can be
changed in Global Settings → MIDI/Tempo on the device.

This module uses `mido` (with the `python-rtmidi` backend) for cross-platform
MIDI support.
"""

from __future__ import annotations

import logging
import re
import time
from pathlib import Path
from typing import Optional

try:
    import mido
    _MIDO_AVAILABLE = True
except ImportError:
    _MIDO_AVAILABLE = False

logger = logging.getLogger(__name__)

# Default delay (seconds) to wait after a Program Change before measuring.
# The Helix typically loads a preset in < 0.5s, but a 1.5s buffer is safer.
DEFAULT_PC_DELAY = 1.5

# Helix setlist count and preset-per-setlist count
HELIX_SETLISTS = 8
HELIX_PRESETS_PER_SETLIST = 32


# ---------------------------------------------------------------------------
# Port discovery
# ---------------------------------------------------------------------------

def list_midi_ports() -> dict[str, list[str]]:
    """
    List available MIDI input and output port names.

    Returns:
        Dict with keys "input" and "output", each a list of port name strings.
    """
    if not _MIDO_AVAILABLE:
        raise ImportError(
            "mido and python-rtmidi are required for MIDI support.\n"
            "Install them with: pip install mido python-rtmidi"
        )
    return {
        "input": mido.get_input_names(),
        "output": mido.get_output_names(),
    }


def find_midi_port(name_substring: str, kind: str = "output") -> Optional[str]:
    """
    Find a MIDI port by a case-insensitive substring match.

    Args:
        name_substring: Substring to search for in port names.
        kind: "input" or "output".

    Returns:
        Full port name string, or None if not found.
    """
    if not _MIDO_AVAILABLE:
        return None

    ports = mido.get_output_names() if kind == "output" else mido.get_input_names()
    sub = name_substring.lower()
    for port in ports:
        if sub in port.lower():
            logger.debug("Matched MIDI %s port: '%s'", kind, port)
            return port
    return None


# ---------------------------------------------------------------------------
# Controller class
# ---------------------------------------------------------------------------

class MidiController:
    """
    Sends MIDI messages to the Helix over USB.

    Usage:
        ctrl = MidiController(config['midi'])
        ctrl.connect()
        ctrl.select_preset(setlist=0, preset=4)   # Setlist 1, Preset 5
        ctrl.close()

    Or use as a context manager:
        with MidiController(config['midi']) as ctrl:
            ctrl.select_preset(setlist=1, preset=0)
    """

    def __init__(self, config: dict):
        """
        Args:
            config: The 'midi' section of the main config, containing:
                - port_name (str): Substring to match in MIDI port names.
                - channel (int): MIDI channel, 0-indexed (default 0 = channel 1).
                - program_change_delay (float): Seconds to wait after a PC message.
        """
        self.port_name_hint: str = config.get("port_name", "Helix")
        self.channel: int = int(config.get("channel", 0))
        self.pc_delay: float = float(config.get("program_change_delay", DEFAULT_PC_DELAY))
        self._port = None
        self._connected_port_name: Optional[str] = None

    # -- Connection ----------------------------------------------------------

    def connect(self) -> str:
        """
        Open the MIDI output port.

        Returns:
            The full name of the opened port.

        Raises:
            ImportError: If mido / python-rtmidi are not installed.
            RuntimeError: If no matching port is found.
        """
        if not _MIDO_AVAILABLE:
            raise ImportError(
                "mido and python-rtmidi are required.\n"
                "Install with: pip install mido python-rtmidi"
            )

        port_name = find_midi_port(self.port_name_hint, kind="output")
        if port_name is None:
            available = mido.get_output_names()
            raise RuntimeError(
                f"MIDI port matching '{self.port_name_hint}' not found.\n"
                f"Available output ports:\n"
                + "\n".join(f"  {p}" for p in available)
            )

        self._port = mido.open_output(port_name)
        self._connected_port_name = port_name
        logger.info("MIDI connected: '%s'", port_name)
        return port_name

    def close(self) -> None:
        """Close the MIDI output port."""
        if self._port is not None:
            self._port.close()
            self._port = None
            logger.debug("MIDI port closed")

    def is_connected(self) -> bool:
        return self._port is not None and not self._port.closed

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *args):
        self.close()

    # -- Preset selection ----------------------------------------------------

    def select_preset(
        self,
        setlist: int,
        preset: int,
        wait: bool = True,
    ) -> None:
        """
        Select a Helix preset by setlist and preset number (both 0-indexed).

        Sends: Bank Select MSB (0) → Bank Select LSB (setlist) → Program Change (preset).

        Args:
            setlist: Setlist index 0-7 (Setlist 1 = 0, …, Setlist 8 = 7).
            preset: Preset index 0-31 within the setlist.
            wait: If True, sleep for self.pc_delay seconds after the PC message
                  to give the Helix time to load the preset.

        Raises:
            ValueError: If setlist or preset indices are out of range.
            RuntimeError: If MIDI port is not connected.
        """
        if not (0 <= setlist < HELIX_SETLISTS):
            raise ValueError(
                f"setlist must be 0-{HELIX_SETLISTS - 1}, got {setlist}"
            )
        if not (0 <= preset < HELIX_PRESETS_PER_SETLIST):
            raise ValueError(
                f"preset must be 0-{HELIX_PRESETS_PER_SETLIST - 1}, got {preset}"
            )

        self._ensure_connected()

        # Bank Select MSB = 0
        self._send(mido.Message("control_change", channel=self.channel, control=0, value=0))
        # Bank Select LSB = setlist index
        self._send(mido.Message("control_change", channel=self.channel, control=32, value=setlist))
        # Program Change = preset index
        self._send(mido.Message("program_change", channel=self.channel, program=preset))

        logger.info(
            "MIDI: selected setlist %d, preset %d (human: Setlist %d, Preset %02d)",
            setlist, preset, setlist + 1, preset + 1,
        )

        if wait:
            logger.debug("Waiting %.1fs for preset to load…", self.pc_delay)
            time.sleep(self.pc_delay)

    def select_preset_by_number(
        self,
        preset_number: int,
        wait: bool = True,
    ) -> None:
        """
        Select a preset by its global number (0-255 across all setlists).

        Preset 0 = Setlist 1, Preset 01A
        Preset 31 = Setlist 1, Preset 32D
        Preset 32 = Setlist 2, Preset 01A
        ...

        Args:
            preset_number: 0-255.
        """
        if not (0 <= preset_number < HELIX_SETLISTS * HELIX_PRESETS_PER_SETLIST):
            raise ValueError(
                f"preset_number must be 0-{HELIX_SETLISTS * HELIX_PRESETS_PER_SETLIST - 1}"
            )
        setlist = preset_number // HELIX_PRESETS_PER_SETLIST
        preset = preset_number % HELIX_PRESETS_PER_SETLIST
        self.select_preset(setlist, preset, wait=wait)

    # -- Snapshot selection --------------------------------------------------

    def select_snapshot(self, snapshot: int) -> None:
        """
        Select a snapshot within the current preset (0-7).

        The Helix uses CC 69 for snapshot selection.

        Args:
            snapshot: Snapshot index 0-7.
        """
        if not (0 <= snapshot <= 7):
            raise ValueError(f"snapshot must be 0-7, got {snapshot}")
        self._ensure_connected()
        self._send(mido.Message("control_change", channel=self.channel, control=69, value=snapshot))
        logger.debug("MIDI: selected snapshot %d", snapshot)

    # -- Utilities -----------------------------------------------------------

    def send_cc(self, control: int, value: int) -> None:
        """Send a raw Control Change message."""
        self._ensure_connected()
        self._send(mido.Message("control_change", channel=self.channel,
                                control=control, value=value))

    def _send(self, message: "mido.Message") -> None:
        """Send a mido message, with debug logging."""
        logger.debug("MIDI → %s", message)
        self._port.send(message)

    def _ensure_connected(self) -> None:
        if not self.is_connected():
            raise RuntimeError(
                "MIDI port is not open. Call connect() first, "
                "or use MidiController as a context manager."
            )


# ---------------------------------------------------------------------------
# Utility: parse preset number from filename
# ---------------------------------------------------------------------------

def preset_number_from_filename(filename: str) -> Optional[int]:
    """
    Try to extract a preset number from a patch filename.

    Helix Edit exports patches with names like:
      "001A My Patch.hlx"    → preset 0 (setlist 0, slot 0)
      "032D Another Patch.hlx" → preset 31

    Returns:
        0-indexed preset number, or None if parsing fails.
    """
    stem = Path(filename).stem
    # Match leading 3-digit number with optional letter (e.g. "001A", "032D")
    match = re.match(r'^(\d{3})([A-Da-d]?)', stem)
    if not match:
        return None

    number_str = match.group(1)
    letter_str = match.group(2).upper()

    # 001-032 → preset 0-31, but Helix uses 1-based display
    display_num = int(number_str)
    if not (1 <= display_num <= 32):
        return None

    # Letter A/B/C/D maps to setlist group if the file is from a full backup,
    # but for individual .hlx files we only have the preset number.
    # We return the 0-indexed position within a setlist.
    return display_num - 1


def setlist_and_preset_from_filename(filename: str) -> Optional[tuple[int, int]]:
    """
    Try to parse setlist and preset number from an exported filename.

    Helix Edit setlist export names patches as:
      "Setlist 1 - 001A Name.hlx"

    Returns:
        (setlist_index, preset_index) tuple (both 0-indexed), or None.
    """
    stem = Path(filename).stem

    # Try "Setlist N - NNNx Name" pattern
    match = re.search(r'[Ss]etlist\s+(\d+)\s*[-_]\s*(\d{3})', stem)
    if match:
        setlist = int(match.group(1)) - 1
        preset = int(match.group(2)) - 1
        if 0 <= setlist < HELIX_SETLISTS and 0 <= preset < HELIX_PRESETS_PER_SETLIST:
            return setlist, preset

    return None
