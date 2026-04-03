"""
hlx_editor.py
-------------
Reads and modifies Line 6 Helix patch files (.hlx).

.hlx files are plain JSON. Their structure (as of firmware 3.x) is:

    {
      "data": {
        "meta": { "name": "Patch Name", ... },
        "tone": {
          "dsp0": {
            "block0": { "@type": "HD2_AppDspUnitDistortion", ... },
            ...
            "outputA": {
              "@type": "HD2_AppDspUnitOutput",
              "@enabled": true,
              "Level": 0.0,
              "Pan": 0.5
            },
            "outputB": { ... }          (present if the path is split)
          },
          "dsp1": { ... }               (present on Helix floor/rack; absent on HX Stomp)
        }
      }
    }

The "Level" parameter on the Output block is in dB, ranging from -20.0 to
+20.0 dB (stored as a floating point number in that range).

Because Line 6 has not published a formal spec, this editor uses a resilient
search strategy:
  1. Walk every key/value in the JSON tree.
  2. Identify blocks whose "@type" matches any known output block type string.
  3. Read / write the "Level" key (configurable in case of firmware variation).

If the structure of your .hlx file differs, increase the logging level to
DEBUG to see exactly what blocks were found and what was modified.
"""

from __future__ import annotations

import copy
import json
import logging
import shutil
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

# Known @type strings for output blocks across Helix firmware versions.
# The list is checked with str.startswith() so partial prefixes work.
DEFAULT_OUTPUT_BLOCK_TYPES: list[str] = [
    "HD2_AppDspUnitOutput",
    "HD2_AppDspUnitOutputSend",
    "HD2_AppDspUnitOutputUs",   # USB send variant
]

# The JSON key that stores the output level in dB.
DEFAULT_LEVEL_KEY = "Level"

# Hard limits from the Helix firmware (dB).
LEVEL_MIN_DB = -20.0
LEVEL_MAX_DB = 20.0


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class OutputBlock:
    """Represents a single Output block found in a patch."""
    path: list[str]           # JSON key path to reach this block, e.g. ["data","tone","dsp0","outputA"]
    block_type: str            # The "@type" string
    level_db: float            # Current "Level" value in dB
    enabled: bool              # "@enabled" state


@dataclass
class PatchInfo:
    """Summary of a loaded patch."""
    name: str
    file_path: Path
    output_blocks: list[OutputBlock] = field(default_factory=list)

    @property
    def output_level_db(self) -> Optional[float]:
        """
        Return the level of the first enabled output block, or None if
        no output blocks were found.
        """
        for blk in self.output_blocks:
            if blk.enabled:
                return blk.level_db
        # Fall back to any block
        if self.output_blocks:
            return self.output_blocks[0].level_db
        return None


# ---------------------------------------------------------------------------
# Main editor class
# ---------------------------------------------------------------------------

class HLXEditor:
    """
    Load, inspect, and modify a single .hlx patch file.

    Typical usage:
        editor = HLXEditor(Path("my_patch.hlx"))
        info = editor.load()
        print(f"Current level: {info.output_level_db:.1f} dB")

        editor.set_output_level(-3.0)
        editor.save()   # backs up original by default
    """

    def __init__(
        self,
        path: Path,
        output_block_types: Optional[list[str]] = None,
        level_key: str = DEFAULT_LEVEL_KEY,
        level_min: float = LEVEL_MIN_DB,
        level_max: float = LEVEL_MAX_DB,
    ):
        self.path = Path(path)
        self.output_block_types = output_block_types or DEFAULT_OUTPUT_BLOCK_TYPES
        self.level_key = level_key
        self.level_min = level_min
        self.level_max = level_max

        self._data: Optional[dict] = None      # Parsed JSON
        self._output_blocks: list[OutputBlock] = []

    # -- Loading -------------------------------------------------------------

    def load(self) -> PatchInfo:
        """
        Parse the .hlx file and find all output blocks.

        Returns:
            PatchInfo with the patch name and discovered output blocks.

        Raises:
            FileNotFoundError: If the .hlx file does not exist.
            json.JSONDecodeError: If the file is not valid JSON.
        """
        if not self.path.exists():
            raise FileNotFoundError(f"Patch file not found: {self.path}")

        with open(self.path, "r", encoding="utf-8") as fh:
            self._data = json.load(fh)

        self._output_blocks = self._find_output_blocks(self._data)

        if not self._output_blocks:
            logger.warning(
                "No output blocks found in '%s'. "
                "Searched for types: %s",
                self.path.name, self.output_block_types,
            )
        else:
            for blk in self._output_blocks:
                logger.debug(
                    "Output block @ %s: type=%s, level=%.2f dB, enabled=%s",
                    " → ".join(blk.path), blk.block_type, blk.level_db, blk.enabled,
                )

        name = self._get_patch_name()
        return PatchInfo(
            name=name,
            file_path=self.path,
            output_blocks=self._output_blocks,
        )

    def _get_patch_name(self) -> str:
        """Extract the patch name from the JSON metadata."""
        try:
            return self._data["data"]["meta"]["name"]
        except (KeyError, TypeError):
            return self.path.stem

    # -- Block discovery -----------------------------------------------------

    def _find_output_blocks(self, data: Any, current_path: Optional[list[str]] = None) -> list[OutputBlock]:
        """
        Recursively walk the JSON tree looking for output blocks.

        A block is identified as an output block when its "@type" value
        starts with one of the strings in self.output_block_types.
        """
        if current_path is None:
            current_path = []

        results: list[OutputBlock] = []

        if isinstance(data, dict):
            block_type = data.get("@type", "")
            if self._is_output_block_type(block_type):
                level = self._extract_level(data)
                enabled = bool(data.get("@enabled", True))
                results.append(OutputBlock(
                    path=list(current_path),
                    block_type=block_type,
                    level_db=level,
                    enabled=enabled,
                ))
            else:
                # Continue searching children
                for key, value in data.items():
                    results.extend(
                        self._find_output_blocks(value, current_path + [key])
                    )

        elif isinstance(data, list):
            for i, item in enumerate(data):
                results.extend(
                    self._find_output_blocks(item, current_path + [str(i)])
                )

        return results

    def _is_output_block_type(self, type_string: str) -> bool:
        """Check if a @type string matches any known output block type."""
        if not type_string:
            return False
        return any(
            type_string.startswith(t) for t in self.output_block_types
        )

    def _extract_level(self, block: dict) -> float:
        """
        Extract the level in dB from a block dict.

        The level key is configurable (default "Level"). If not present,
        returns 0.0 (unity gain).
        """
        raw = block.get(self.level_key)
        if raw is None:
            logger.debug(
                "Output block has no '%s' key; assuming 0.0 dB. "
                "Block keys: %s",
                self.level_key, list(block.keys()),
            )
            return 0.0

        try:
            return float(raw)
        except (TypeError, ValueError):
            logger.warning(
                "Could not parse level value '%s' as float; assuming 0.0 dB",
                raw,
            )
            return 0.0

    # -- Level manipulation --------------------------------------------------

    def get_output_level(self) -> Optional[float]:
        """
        Return the current level of the primary (first enabled) output block.

        Returns:
            Level in dB, or None if no output blocks were found.
        """
        self._ensure_loaded()
        for blk in self._output_blocks:
            if blk.enabled:
                return blk.level_db
        if self._output_blocks:
            return self._output_blocks[0].level_db
        return None

    def set_output_level(self, level_db: float, all_outputs: bool = True) -> int:
        """
        Set the output level on all (or just the first enabled) output block(s).

        Args:
            level_db: New level in dB. Will be clamped to [level_min, level_max].
            all_outputs: If True, update all output blocks. If False, update
                         only the first enabled one.

        Returns:
            Number of blocks updated.

        Raises:
            RuntimeError: If the patch has not been loaded yet.
        """
        self._ensure_loaded()

        clamped = max(self.level_min, min(self.level_max, level_db))
        if abs(clamped - level_db) > 0.001:
            logger.warning(
                "Level %.2f dB clamped to %.2f dB (range %.1f to %.1f)",
                level_db, clamped, self.level_min, self.level_max,
            )

        updated = 0
        for blk in self._output_blocks:
            if not all_outputs and not blk.enabled:
                continue
            if not all_outputs and updated > 0:
                break

            self._set_block_level(blk.path, clamped)
            blk.level_db = clamped
            updated += 1

        logger.debug("Updated %d output block(s) to %.4f dB", updated, clamped)
        return updated

    def adjust_output_level(self, delta_db: float, all_outputs: bool = True) -> tuple[float, int]:
        """
        Adjust the output level by a delta in dB.

        Args:
            delta_db: Amount to add to the current level (negative = quieter).
            all_outputs: Apply to all output blocks if True.

        Returns:
            Tuple of (new_level_db, blocks_updated).
        """
        self._ensure_loaded()
        current = self.get_output_level() or 0.0
        new_level = current + delta_db
        updated = self.set_output_level(new_level, all_outputs=all_outputs)
        return new_level, updated

    def _set_block_level(self, path: list[str], level_db: float) -> None:
        """Navigate to a block by its key path and set the level value."""
        node = self._data
        for key in path:
            if isinstance(node, list):
                node = node[int(key)]
            else:
                node = node[key]
        node[self.level_key] = round(float(level_db), 6)

    # -- Saving --------------------------------------------------------------

    def save(
        self,
        path: Optional[Path] = None,
        backup: bool = True,
        indent: int = 2,
    ) -> Path:
        """
        Write the (possibly modified) patch back to disk.

        Args:
            path: Destination path. If None, overwrites the original file.
            backup: If True, copy the original to <name>.hlx.bak before
                    overwriting. The backup gets a timestamp suffix to avoid
                    clobbering previous backups.
            indent: JSON indentation level (default 2 spaces).

        Returns:
            Path to the file that was written.
        """
        self._ensure_loaded()

        dest = Path(path) if path else self.path

        if backup and dest.exists() and dest == self.path:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_path = dest.with_suffix(f".hlx.bak_{ts}")
            shutil.copy2(dest, backup_path)
            logger.info("Backup saved: %s", backup_path.name)

        with open(dest, "w", encoding="utf-8") as fh:
            json.dump(self._data, fh, indent=indent, ensure_ascii=False)

        logger.info("Saved: %s", dest.name)
        return dest

    # -- Diagnostics ---------------------------------------------------------

    def describe(self) -> str:
        """Return a human-readable description of the patch's output configuration."""
        self._ensure_loaded()
        name = self._get_patch_name()
        lines = [f"Patch: {name}  ({self.path.name})"]
        if not self._output_blocks:
            lines.append("  ⚠  No output blocks found")
        for i, blk in enumerate(self._output_blocks):
            path_str = " → ".join(blk.path)
            enabled_str = "enabled" if blk.enabled else "disabled"
            lines.append(
                f"  Output {i+1}: {blk.block_type}  "
                f"[{path_str}]  "
                f"Level={blk.level_db:+.2f} dB  ({enabled_str})"
            )
        return "\n".join(lines)

    def get_raw_data(self) -> dict:
        """Return a deep copy of the raw parsed JSON data."""
        self._ensure_loaded()
        return copy.deepcopy(self._data)

    # -- Utilities -----------------------------------------------------------

    def _ensure_loaded(self) -> None:
        """Raise RuntimeError if the patch has not been loaded."""
        if self._data is None:
            raise RuntimeError(
                f"Patch not loaded. Call .load() first. (File: {self.path})"
            )


# ---------------------------------------------------------------------------
# Convenience functions for scripting
# ---------------------------------------------------------------------------

def read_patch_level(hlx_path: Path, **kwargs) -> Optional[float]:
    """Quick one-liner to read the output level of a patch."""
    editor = HLXEditor(hlx_path, **kwargs)
    editor.load()
    return editor.get_output_level()


def set_patch_level(
    hlx_path: Path,
    level_db: float,
    backup: bool = True,
    **kwargs,
) -> float:
    """
    Quick one-liner to set the output level of a patch and save it.

    Returns the clamped level that was actually written.
    """
    editor = HLXEditor(hlx_path, **kwargs)
    editor.load()
    editor.set_output_level(level_db)
    editor.save(backup=backup)
    return editor.get_output_level()


def adjust_patch_level(
    hlx_path: Path,
    delta_db: float,
    backup: bool = True,
    **kwargs,
) -> float:
    """
    Quick one-liner to adjust the output level of a patch by delta_db and save.

    Returns the new level in dB.
    """
    editor = HLXEditor(hlx_path, **kwargs)
    editor.load()
    new_level, _ = editor.adjust_output_level(delta_db)
    editor.save(backup=backup)
    return new_level
