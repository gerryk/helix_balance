#!/usr/bin/env python3
"""
helix_balance.py
----------------
Helix Balance — batch loudness normaliser for Line 6 Helix patches.

USAGE OVERVIEW
--------------
  python helix_balance.py run    /path/to/patches   # Full measure + adjust
  python helix_balance.py measure /path/to/patches  # Measure only (dry run)
  python helix_balance.py adjust  /path/to/patches  # Adjust files (no measure)
  python helix_balance.py inspect /path/to/patches  # Print output block info
  python helix_balance.py list-devices              # Show audio devices
  python helix_balance.py list-midi                 # Show MIDI ports

QUICK START
-----------
  1. Connect the Helix via USB.
  2. Install dependencies:
       pip install sounddevice numpy scipy pyloudnorm mido python-rtmidi PyYAML rich
  3. Edit config.yaml (or pass --audio-device / --target-lufs on the command line).
  4. Run:
       python helix_balance.py run /path/to/your/patches/

NOTES ON THE MEASUREMENT SIGNAL
--------------------------------
The tool plays pink noise at -12 dBFS RMS through the Helix and measures the
integrated LUFS of the returned audio. Pink noise is spectrally balanced
(equal energy per octave) and reliably activates the full signal chain.

If your patches contain Noise Gate blocks, make sure the gate threshold is set
low enough to pass the test signal. The -12 dBFS level is specifically chosen
to be above most gate settings.

OFFLINE ADJUSTMENT (no Helix connected)
----------------------------------------
If you know that all your patches are consistently X dB too loud/quiet, you
can apply a fixed offset without any audio measurement:

  python helix_balance.py adjust /path/to/patches --delta -3.0

This adjusts every patch's output level by -3 dB without measuring.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import yaml

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()

    # Configure logging
    log_level = logging.DEBUG if args.verbose else logging.WARNING
    logging.basicConfig(
        level=log_level,
        format="%(levelname)s  %(name)s: %(message)s",
        stream=sys.stderr,
    )

    # Load config
    config = _load_config(args.config)

    # Apply CLI overrides
    if args.target_lufs is not None:
        config["measurement"]["target_lufs"] = args.target_lufs
    if args.audio_device:
        config["audio"]["device_name"] = args.audio_device
    if args.midi_port:
        config["midi"]["port_name"] = args.midi_port
    if args.duration:
        config["measurement"]["duration_seconds"] = args.duration
    if args.signal:
        config["measurement"]["test_signal"] = args.signal

    # Dispatch
    cmd = args.command.replace("-", "_")  # e.g. "list-devices" → "list_devices"
    handler = _COMMANDS.get(cmd)
    if handler is None:
        parser.print_help()
        return 1

    return handler(args, config)


# ---------------------------------------------------------------------------
# Command handlers
# ---------------------------------------------------------------------------

def cmd_list_devices(args, config) -> int:
    from audio_engine import list_audio_devices
    try:
        from rich.console import Console
        from rich.table import Table
        console = Console()
        table = Table(title="Available Audio Devices")
        table.add_column("Index", style="cyan", justify="right")
        table.add_column("Name")
        table.add_column("In ch", justify="right", style="green")
        table.add_column("Out ch", justify="right", style="green")
        table.add_column("Default SR", justify="right", style="yellow")
        table.add_column("Host API")
        for d in list_audio_devices():
            table.add_row(
                str(d["index"]), d["name"],
                str(d["max_input_channels"]),
                str(d["max_output_channels"]),
                str(int(d["default_samplerate"])),
                d["hostapi"],
            )
        console.print(table)
    except ImportError:
        for d in list_audio_devices():
            print(f"[{d['index']:3d}] {d['name']:<50} "
                  f"in:{d['max_input_channels']:2d} out:{d['max_output_channels']:2d} "
                  f"{int(d['default_samplerate'])}Hz")
    return 0


def cmd_list_midi(args, config) -> int:
    from midi_control import list_midi_ports
    try:
        ports = list_midi_ports()
        try:
            from rich.console import Console
            console = Console()
            console.print("\n[bold]MIDI Input ports:[/bold]")
            for p in ports["input"] or ["(none)"]:
                console.print(f"  {p}")
            console.print("\n[bold]MIDI Output ports:[/bold]")
            for p in ports["output"] or ["(none)"]:
                console.print(f"  {p}")
        except ImportError:
            print("Input ports:", ports["input"])
            print("Output ports:", ports["output"])
    except ImportError as exc:
        print(f"MIDI not available: {exc}", file=sys.stderr)
        return 1
    return 0


def cmd_inspect(args, config) -> int:
    """Print output block information for all patches without measuring."""
    patch_dir = _require_patch_dir(args)
    if patch_dir is None:
        return 1

    from hlx_editor import HLXEditor
    patches = sorted(patch_dir.glob("*.hlx"))
    if not patches:
        print(f"No .hlx files found in {patch_dir}")
        return 1

    for hlx_path in patches:
        editor = HLXEditor(
            hlx_path,
            output_block_types=config["hlx"].get("output_block_types"),
            level_key=config["hlx"].get("level_parameter", "Level"),
        )
        try:
            editor.load()
            print(editor.describe())
        except Exception as exc:
            print(f"ERROR reading {hlx_path.name}: {exc}")
        print()
    return 0


def cmd_measure(args, config) -> int:
    """Measure all patches (dry run — no files written)."""
    patch_dir = _require_patch_dir(args)
    if patch_dir is None:
        return 1

    from batch_processor import BatchProcessor
    processor = BatchProcessor(
        config=config,
        patch_dir=patch_dir,
        dry_run=True,
        use_midi=not args.no_midi,
        backup=args.backup,
        verify=False,
        interactive=not args.non_interactive,
    )
    results = processor.run()
    processor.print_results(results)
    if args.csv:
        processor.save_csv(results, Path(args.csv))
    return 0 if all(r.success or r.skipped for r in results) else 1


def cmd_run(args, config) -> int:
    """Measure all patches and adjust output levels to match target LUFS."""
    patch_dir = _require_patch_dir(args)
    if patch_dir is None:
        return 1

    from batch_processor import BatchProcessor
    processor = BatchProcessor(
        config=config,
        patch_dir=patch_dir,
        dry_run=args.dry_run,
        use_midi=not args.no_midi,
        backup=args.backup,
        verify=args.verify,
        interactive=not args.non_interactive,
    )
    results = processor.run()
    processor.print_results(results)
    if args.csv:
        processor.save_csv(results, Path(args.csv))
    return 0 if all(r.success or r.skipped for r in results) else 1


def cmd_adjust(args, config) -> int:
    """
    Adjust all .hlx files.

    If --delta is given, apply a fixed dB offset to every patch without
    any audio measurement (offline mode). Otherwise, equivalent to 'run'.
    """
    patch_dir = _require_patch_dir(args)
    if patch_dir is None:
        return 1

    if args.delta is not None:
        # Offline fixed-delta mode
        return _offline_adjust(args, config, patch_dir)

    # Otherwise fall through to full measure + adjust
    return cmd_run(args, config)


def _offline_adjust(args, config, patch_dir: Path) -> int:
    """Apply a fixed dB offset to every patch without measuring."""
    from hlx_editor import HLXEditor

    patches = sorted(patch_dir.glob("*.hlx"))
    if not patches:
        print(f"No .hlx files found in {patch_dir}")
        return 1

    delta = args.delta
    print(f"Offline adjust: applying {delta:+.2f} dB to {len(patches)} patch(es)…\n")

    for hlx_path in patches:
        editor = HLXEditor(
            hlx_path,
            output_block_types=config["hlx"].get("output_block_types"),
            level_key=config["hlx"].get("level_parameter", "Level"),
            level_min=float(config["hlx"].get("level_min", -20.0)),
            level_max=float(config["hlx"].get("level_max", 20.0)),
        )
        try:
            info = editor.load()
            old = info.output_level_db
            new_level, _ = editor.adjust_output_level(delta)
            if not args.dry_run:
                editor.save(backup=args.backup)
                status = "✔"
            else:
                status = "(dry run)"
            print(f"  {hlx_path.name:<40}  {old:+.2f} dB → {new_level:+.2f} dB  {status}")
        except Exception as exc:
            print(f"  {hlx_path.name:<40}  ERROR: {exc}")

    return 0


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="helix_balance",
        description="Batch loudness normaliser for Line 6 Helix patches",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("NOTES")[0],  # Show usage section only
    )

    parser.add_argument(
        "command",
        choices=["run", "measure", "adjust", "inspect", "list-devices", "list-midi"],
        help=(
            "run: measure + adjust all patches | "
            "measure: measure only (no file changes) | "
            "adjust: adjust files (use --delta for offline mode) | "
            "inspect: show output block info | "
            "list-devices / list-midi: show available hardware"
        ),
    )
    parser.add_argument(
        "patch_dir",
        nargs="?",
        type=Path,
        help="Directory containing .hlx patch files",
    )

    # Config
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config.yaml"),
        metavar="FILE",
        help="Path to config.yaml (default: ./config.yaml)",
    )

    # Measurement
    g_meas = parser.add_argument_group("Measurement options")
    g_meas.add_argument(
        "--target-lufs",
        type=float,
        metavar="LUFS",
        help="Target integrated loudness in LUFS (overrides config; e.g. -18)",
    )
    g_meas.add_argument(
        "--duration",
        type=float,
        metavar="SECS",
        help="Test signal duration in seconds (overrides config; default 10)",
    )
    g_meas.add_argument(
        "--signal",
        choices=["pink_noise", "sine_sweep"],
        help="Test signal type (overrides config)",
    )

    # Audio
    g_audio = parser.add_argument_group("Audio device options")
    g_audio.add_argument(
        "--audio-device",
        type=str,
        metavar="NAME",
        help="Audio device name substring (overrides config; e.g. 'Helix')",
    )

    # MIDI
    g_midi = parser.add_argument_group("MIDI options")
    g_midi.add_argument(
        "--midi-port",
        type=str,
        metavar="NAME",
        help="MIDI output port name substring (overrides config)",
    )
    g_midi.add_argument(
        "--no-midi",
        action="store_true",
        help="Disable MIDI auto-loading (user loads patches manually)",
    )

    # Adjustment
    g_adj = parser.add_argument_group("Adjustment options")
    g_adj.add_argument(
        "--delta",
        type=float,
        metavar="DB",
        help="(adjust command only) Apply a fixed dB offset offline, no measurement",
    )
    g_adj.add_argument(
        "--dry-run",
        action="store_true",
        help="Report changes without writing any .hlx files",
    )
    g_adj.add_argument(
        "--no-backup",
        dest="backup",
        action="store_false",
        default=True,
        help="Do not create .bak copies before editing",
    )
    g_adj.add_argument(
        "--verify",
        action="store_true",
        help="Re-measure each patch after adjustment to confirm the change",
    )

    # Workflow
    g_wf = parser.add_argument_group("Workflow options")
    g_wf.add_argument(
        "--non-interactive",
        action="store_true",
        help=(
            "Do not prompt for manual patch loading. "
            "Assumes the correct patch is already active on the Helix "
            "(useful with --no-midi when processing a single patch at a time)."
        ),
    )
    g_wf.add_argument(
        "--csv",
        type=str,
        metavar="FILE",
        help="Save results to a CSV file",
    )

    # Verbosity
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable debug logging",
    )

    return parser


_COMMANDS = {
    "run": cmd_run,
    "measure": cmd_measure,
    "adjust": cmd_adjust,
    "inspect": cmd_inspect,
    "list_devices": cmd_list_devices,
    "list_midi": cmd_list_midi,
}


def _require_patch_dir(args) -> Path | None:
    if not args.patch_dir:
        print("Error: patch_dir argument is required for this command.", file=sys.stderr)
        return None
    p = Path(args.patch_dir)
    if not p.is_dir():
        print(f"Error: '{p}' is not a directory.", file=sys.stderr)
        return None
    return p


def _load_config(config_path: Path) -> dict:
    defaults: dict = {
        "audio": {
            "device_name": "Helix",
            "sample_rate": 48000,
            "channels": 2,
        },
        "measurement": {
            "target_lufs": -18.0,
            "test_signal": "pink_noise",
            "duration_seconds": 10,
        },
        "midi": {
            "port_name": "Helix",
            "channel": 0,
            "program_change_delay": 1.5,
        },
        "hlx": {
            "output_block_types": [
                "HD2_AppDspUnitOutput",
                "HD2_AppDspUnitOutputSend",
                "HD2_AppDspUnitOutputUs",
            ],
            "level_parameter": "Level",
            "level_min": -20.0,
            "level_max": 20.0,
        },
    }

    if config_path.exists():
        try:
            with open(config_path, "r", encoding="utf-8") as fh:
                user_cfg = yaml.safe_load(fh) or {}
            for section, values in user_cfg.items():
                if section in defaults and isinstance(defaults[section], dict):
                    defaults[section].update(values)
                else:
                    defaults[section] = values
            logging.getLogger(__name__).debug("Loaded config from %s", config_path)
        except Exception as exc:
            print(f"Warning: could not read config file '{config_path}': {exc}",
                  file=sys.stderr)

    return defaults


# ---------------------------------------------------------------------------
# Script entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    sys.exit(main())
