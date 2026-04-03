"""
batch_processor.py
------------------
Orchestrates the full measure-and-adjust workflow across a folder of .hlx files.

Workflow
--------
For each .hlx file in the target directory:

  1. [Optional] Load the patch on the Helix via MIDI Program Change.
     (If --no-midi is used, the tool pauses and prompts the user to load
      the patch manually and press Enter to continue.)

  2. Play a test signal (pink noise by default) through the Helix USB
     audio interface.

  3. Record the processed output back from the Helix.

  4. Measure the integrated loudness of the recording in LUFS.

  5. Calculate the required level adjustment to hit the target LUFS.

  6. Edit the .hlx file's Output block Level parameter.
     (In --dry-run mode, only report what would be changed.)

  7. [Optional] Re-load the patch and perform a second measurement to
     verify the adjustment.

The results are collected into a list of PatchResult objects for display
and/or saving to a CSV report.
"""

from __future__ import annotations

import csv
import logging
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

import numpy as np

from audio_engine import AudioEngine, generate_pink_noise, generate_sine_sweep
from loudness import measure_lufs, measure_rms_dbfs, measure_peak_dbfs, is_silent, compute_level_adjustment
from hlx_editor import HLXEditor
from midi_control import MidiController, find_midi_port, preset_number_from_filename

logger = logging.getLogger(__name__)

# Rich is used for formatted terminal output. We degrade gracefully if absent.
try:
    from rich.console import Console
    from rich.table import Table
    from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn
    from rich import print as rprint
    _RICH_AVAILABLE = True
    console = Console()
except ImportError:
    _RICH_AVAILABLE = False
    console = None


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------

@dataclass
class PatchResult:
    """Holds the measurement and adjustment result for one patch."""
    file_name: str
    patch_name: str
    measured_lufs: float          # Before adjustment
    target_lufs: float
    old_level_db: float           # Output block level before change
    new_level_db: float           # Output block level after change (may equal old if dry_run)
    delta_db: float               # Difference applied
    was_clamped: bool             # True if hit ±20 dB boundary
    verified_lufs: Optional[float] = None   # Second measurement after adjustment
    error: Optional[str] = None  # Error message if something went wrong
    skipped: bool = False         # True if patch was skipped (e.g. no audio)

    @property
    def success(self) -> bool:
        return self.error is None and not self.skipped

    @property
    def achieved_lufs(self) -> float:
        """Best loudness estimate after adjustment."""
        return self.verified_lufs if self.verified_lufs is not None else (
            self.measured_lufs + self.delta_db
        )


# ---------------------------------------------------------------------------
# Batch processor
# ---------------------------------------------------------------------------

class BatchProcessor:
    """
    Processes all .hlx files in a directory.

    Args:
        config: Full config dict (audio, measurement, midi, hlx sections).
        patch_dir: Directory containing .hlx files.
        dry_run: If True, report changes without writing any files.
        use_midi: If True, use MIDI Program Change to auto-load patches.
        backup: Back up .hlx files before editing.
        verify: Perform a second measurement after each adjustment to confirm.
        interactive: Pause and prompt user before each patch (for manual loading).
    """

    def __init__(
        self,
        config: dict,
        patch_dir: Path,
        dry_run: bool = False,
        use_midi: bool = True,
        backup: bool = True,
        verify: bool = False,
        interactive: bool = True,
    ):
        self.config = config
        self.patch_dir = Path(patch_dir)
        self.dry_run = dry_run
        self.use_midi = use_midi
        self.backup = backup
        self.verify = verify
        self.interactive = interactive

        self.target_lufs: float = float(config["measurement"]["target_lufs"])
        self.test_signal_type: str = config["measurement"].get("test_signal", "pink_noise")
        self.duration: float = float(config["measurement"]["duration_seconds"])
        self.level_min: float = float(config["hlx"].get("level_min", -20.0))
        self.level_max: float = float(config["hlx"].get("level_max", 20.0))

        # Lazy-initialised
        self._audio: Optional[AudioEngine] = None
        self._midi: Optional[MidiController] = None

    # -- Entry points --------------------------------------------------------

    def run(self) -> list[PatchResult]:
        """
        Full pipeline: measure each patch, then adjust .hlx files.

        Returns:
            List of PatchResult, one per .hlx file.
        """
        patches = self._discover_patches()
        if not patches:
            logger.warning("No .hlx files found in %s", self.patch_dir)
            return []

        results = []
        self._init_audio()
        if self.use_midi:
            self._try_init_midi()

        try:
            for i, hlx_path in enumerate(patches):
                _print(f"\n[bold cyan]── Patch {i+1}/{len(patches)}: {hlx_path.name}[/bold cyan]")
                result = self._process_patch(hlx_path, index=i)
                results.append(result)
        finally:
            if self._midi:
                self._midi.close()

        return results

    def measure_all(self) -> list[PatchResult]:
        """
        Measure loudness of all patches without editing any files.

        Useful for a dry survey before committing to changes.
        """
        original_dry_run = self.dry_run
        self.dry_run = True
        results = self.run()
        self.dry_run = original_dry_run
        return results

    def adjust_all(self) -> list[PatchResult]:
        """
        Adjust all patches to the target LUFS. Same as run() but makes the
        intent explicit in code.
        """
        return self.run()

    # -- Per-patch pipeline --------------------------------------------------

    def _process_patch(self, hlx_path: Path, index: int = 0) -> PatchResult:
        """Run the full pipeline for one patch file."""
        # 1. Load patch info from file
        editor = HLXEditor(
            hlx_path,
            output_block_types=self.config["hlx"].get(
                "output_block_types",
                ["HD2_AppDspUnitOutput", "HD2_AppDspUnitOutputSend"],
            ),
            level_key=self.config["hlx"].get("level_parameter", "Level"),
            level_min=self.level_min,
            level_max=self.level_max,
        )

        try:
            patch_info = editor.load()
        except Exception as exc:
            logger.error("Failed to load %s: %s", hlx_path.name, exc)
            return PatchResult(
                file_name=hlx_path.name,
                patch_name=hlx_path.stem,
                measured_lufs=float("-inf"),
                target_lufs=self.target_lufs,
                old_level_db=0.0,
                new_level_db=0.0,
                delta_db=0.0,
                was_clamped=False,
                error=str(exc),
            )

        current_level = patch_info.output_level_db
        if current_level is None:
            logger.warning("No output block found in %s — skipping", hlx_path.name)
            return PatchResult(
                file_name=hlx_path.name,
                patch_name=patch_info.name,
                measured_lufs=float("-inf"),
                target_lufs=self.target_lufs,
                old_level_db=0.0,
                new_level_db=0.0,
                delta_db=0.0,
                was_clamped=False,
                skipped=True,
                error="No output block found",
            )

        _print(f"  Patch name : [bold]{patch_info.name}[/bold]")
        _print(f"  Current level : {current_level:+.2f} dB")

        # 2. Load patch on Helix (MIDI or manual prompt)
        load_ok = self._load_patch_on_helix(hlx_path, index)
        if not load_ok:
            return PatchResult(
                file_name=hlx_path.name,
                patch_name=patch_info.name,
                measured_lufs=float("-inf"),
                target_lufs=self.target_lufs,
                old_level_db=current_level,
                new_level_db=current_level,
                delta_db=0.0,
                was_clamped=False,
                skipped=True,
                error="User skipped patch",
            )

        # 3. Measure loudness
        measured_lufs = self._measure_patch()
        if measured_lufs is None:
            return PatchResult(
                file_name=hlx_path.name,
                patch_name=patch_info.name,
                measured_lufs=float("-inf"),
                target_lufs=self.target_lufs,
                old_level_db=current_level,
                new_level_db=current_level,
                delta_db=0.0,
                was_clamped=False,
                skipped=True,
                error="Measurement failed (silence or error)",
            )

        _print(f"  Measured LUFS : {measured_lufs:.2f} LUFS")
        _print(f"  Target LUFS   : {self.target_lufs:.2f} LUFS")

        # 4. Calculate required adjustment
        new_level, was_clamped = compute_level_adjustment(
            measured_lufs=measured_lufs,
            target_lufs=self.target_lufs,
            current_level_db=current_level,
            level_min_db=self.level_min,
            level_max_db=self.level_max,
        )
        delta = new_level - current_level
        _print(f"  Adjustment    : {delta:+.2f} dB  →  {new_level:+.2f} dB", end="")
        if was_clamped:
            _print(" [yellow](clamped)[/yellow]")
        else:
            _print("")

        # 5. Edit .hlx file
        verified_lufs = None
        if not self.dry_run:
            editor.set_output_level(new_level)
            editor.save(backup=self.backup)
            _print("  [green]✔ File updated[/green]")

            # 6. Optional verification pass
            if self.verify:
                self._reload_patch_on_helix(hlx_path, index)
                verified_lufs = self._measure_patch()
                if verified_lufs is not None:
                    diff = verified_lufs - self.target_lufs
                    _print(f"  Verified LUFS : {verified_lufs:.2f} LUFS  (Δ {diff:+.2f} LUFS from target)")
        else:
            _print("  [dim](dry run — no file written)[/dim]")

        return PatchResult(
            file_name=hlx_path.name,
            patch_name=patch_info.name,
            measured_lufs=measured_lufs,
            target_lufs=self.target_lufs,
            old_level_db=current_level,
            new_level_db=new_level if not self.dry_run else current_level,
            delta_db=delta,
            was_clamped=was_clamped,
            verified_lufs=verified_lufs,
        )

    # -- Measurement ---------------------------------------------------------

    def _measure_patch(self) -> Optional[float]:
        """
        Play test signal, record output, measure LUFS.

        Returns:
            Integrated LUFS, or None if the recording is silent / failed.
        """
        # Generate test signal
        if self.test_signal_type == "sine_sweep":
            signal = generate_sine_sweep(
                self.duration, self._audio.sample_rate, self._audio.channels
            )
        else:
            signal = generate_pink_noise(
                self.duration, self._audio.sample_rate, self._audio.channels
            )

        try:
            recording = self._audio.play_and_record(signal)
        except Exception as exc:
            logger.error("Audio I/O error during measurement: %s", exc)
            return None

        if is_silent(recording, threshold_dbfs=-60.0):
            logger.warning(
                "Recording is silent. Check Helix connection, patch output, "
                "and that the USB audio routing is correct."
            )
            return None

        rms = measure_rms_dbfs(recording)
        peak = measure_peak_dbfs(recording)
        logger.debug("Recording stats: RMS=%.1f dBFS, Peak=%.1f dBFS", rms, peak)

        try:
            lufs = measure_lufs(recording, self._audio.sample_rate)
        except Exception as exc:
            logger.error("LUFS measurement failed: %s", exc)
            return None

        return lufs

    # -- Helix patch loading -------------------------------------------------

    def _load_patch_on_helix(self, hlx_path: Path, index: int) -> bool:
        """
        Load the patch on the Helix via MIDI or user prompt.

        Returns:
            True if the patch is (presumably) loaded and ready to measure.
            False if the user chose to skip this patch.
        """
        if self._midi and self._midi.is_connected():
            return self._load_via_midi(hlx_path, index)
        elif self.interactive:
            return self._prompt_manual_load(hlx_path)
        else:
            # Non-interactive, no MIDI — assume the right patch is loaded
            logger.debug(
                "Non-interactive mode, no MIDI: assuming correct patch is active on Helix"
            )
            return True

    def _load_via_midi(self, hlx_path: Path, index: int) -> bool:
        """Send MIDI program change to load this patch."""
        from midi_control import preset_number_from_filename, setlist_and_preset_from_filename

        # Try to decode setlist+preset from filename
        sl_pr = setlist_and_preset_from_filename(hlx_path.name)
        if sl_pr:
            setlist, preset = sl_pr
        else:
            # Fall back to treating the file index as a sequential preset number
            preset_num = preset_number_from_filename(hlx_path.name)
            if preset_num is not None:
                setlist = 0
                preset = preset_num
            else:
                # Last resort: use the iteration index within setlist 0
                setlist = 0
                preset = index % 32
                logger.debug(
                    "Cannot parse preset number from '%s'; using index %d in setlist 0",
                    hlx_path.name, preset,
                )

        try:
            self._midi.select_preset(setlist, preset, wait=True)
            return True
        except Exception as exc:
            logger.error("MIDI error loading patch: %s", exc)
            if self.interactive:
                return self._prompt_manual_load(hlx_path)
            return True  # Still attempt measurement

    def _reload_patch_on_helix(self, hlx_path: Path, index: int) -> None:
        """Reload a patch after editing (for verification pass)."""
        _print("  Reloading patch for verification…")
        if self._midi and self._midi.is_connected():
            self._load_via_midi(hlx_path, index)
        elif self.interactive:
            input("  Please reload the patch on the Helix, then press Enter: ")

    def _prompt_manual_load(self, hlx_path: Path) -> bool:
        """Prompt the user to load the patch manually."""
        _print(f"\n  [yellow]Please load patch: {hlx_path.stem}[/yellow]")
        _print("  Then press [bold]Enter[/bold] to measure, or type [bold]s[/bold] + Enter to skip.")
        try:
            response = input("  > ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return False
        return response != "s"

    # -- Infrastructure ------------------------------------------------------

    def _discover_patches(self) -> list[Path]:
        """Return sorted list of .hlx files in the patch directory."""
        patches = sorted(self.patch_dir.glob("*.hlx"))
        logger.info("Found %d .hlx file(s) in %s", len(patches), self.patch_dir)
        return patches

    def _init_audio(self) -> None:
        """Initialise the AudioEngine (finds device, does not open stream yet)."""
        self._audio = AudioEngine(self.config["audio"])
        try:
            self._audio.find_device()
        except RuntimeError as exc:
            logger.warning(
                "Audio device not found: %s\n"
                "You can still run in --dry-run mode or use --offline.",
                exc,
            )

    def _try_init_midi(self) -> None:
        """Try to initialise MIDI; log a warning if it fails."""
        try:
            self._midi = MidiController(self.config["midi"])
            self._midi.connect()
        except Exception as exc:
            logger.warning(
                "MIDI initialisation failed: %s\n"
                "Falling back to manual patch loading.",
                exc,
            )
            self._midi = None

    # -- Reporting -----------------------------------------------------------

    def print_results(self, results: list[PatchResult]) -> None:
        """Print a formatted summary table of all results."""
        if _RICH_AVAILABLE:
            self._print_rich_table(results)
        else:
            self._print_plain_table(results)

    def save_csv(self, results: list[PatchResult], output_path: Path) -> None:
        """Save results to a CSV file."""
        if not results:
            return
        fieldnames = [
            "file_name", "patch_name", "measured_lufs", "target_lufs",
            "old_level_db", "new_level_db", "delta_db", "was_clamped",
            "verified_lufs", "error", "skipped",
        ]
        with open(output_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for r in results:
                row = asdict(r)
                writer.writerow({k: row.get(k, "") for k in fieldnames})
        logger.info("CSV report saved to %s", output_path)

    def _print_rich_table(self, results: list[PatchResult]) -> None:
        """Print a Rich-formatted results table."""
        table = Table(title=f"Helix Balance Results  (target {self.target_lufs:.1f} LUFS)")
        table.add_column("File", style="cyan", no_wrap=True)
        table.add_column("Patch name")
        table.add_column("Measured", justify="right")
        table.add_column("Old lvl", justify="right")
        table.add_column("New lvl", justify="right")
        table.add_column("Δ dB", justify="right")
        table.add_column("Status")

        for r in results:
            if r.error and not r.skipped:
                status = f"[red]ERROR[/red]"
            elif r.skipped:
                status = "[yellow]SKIPPED[/yellow]"
            elif r.was_clamped:
                status = "[yellow]CLAMPED[/yellow]"
            elif abs(r.delta_db) < 0.1:
                status = "[dim]OK (no change)[/dim]"
            else:
                status = "[green]ADJUSTED[/green]"

            measured_str = f"{r.measured_lufs:.2f} LUFS" if not np.isinf(r.measured_lufs) else "—"
            table.add_row(
                r.file_name,
                r.patch_name,
                measured_str,
                f"{r.old_level_db:+.2f} dB",
                f"{r.new_level_db:+.2f} dB",
                f"{r.delta_db:+.2f}" if r.delta_db != 0 else "—",
                status,
            )

        console.print()
        console.print(table)

        successes = sum(1 for r in results if r.success)
        skipped = sum(1 for r in results if r.skipped)
        errors = sum(1 for r in results if r.error and not r.skipped)
        console.print(
            f"\n[bold]Summary:[/bold] {successes} adjusted, "
            f"{skipped} skipped, {errors} errors "
            f"out of {len(results)} patches."
        )

    def _print_plain_table(self, results: list[PatchResult]) -> None:
        """Plain-text fallback for environments without Rich."""
        print(f"\n{'─'*80}")
        print(f"Helix Balance Results  (target {self.target_lufs:.1f} LUFS)")
        print(f"{'─'*80}")
        header = f"{'File':<30} {'Measured':>12} {'Old lvl':>9} {'New lvl':>9} {'Δ dB':>7}  Status"
        print(header)
        print("─" * 80)
        for r in results:
            measured_str = f"{r.measured_lufs:.2f} LUFS" if not np.isinf(r.measured_lufs) else "     —    "
            status = "ERROR" if (r.error and not r.skipped) else "SKIPPED" if r.skipped else "OK"
            print(
                f"{r.file_name:<30} {measured_str:>12} {r.old_level_db:>+9.2f}"
                f" {r.new_level_db:>+9.2f} {r.delta_db:>+7.2f}  {status}"
            )
        print("─" * 80)


# ---------------------------------------------------------------------------
# Convenience helper for Rich print with graceful fallback
# ---------------------------------------------------------------------------

def _print(msg: str, **kwargs) -> None:
    if _RICH_AVAILABLE and console:
        console.print(msg, **kwargs)
    else:
        # Strip Rich markup for plain output
        import re
        plain = re.sub(r'\[.*?\]', '', msg)
        print(plain, **kwargs)
