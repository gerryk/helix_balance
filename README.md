# Helix Balance

A Python tool for batch-normalising the output volume of Line 6 Helix patches to a consistent loudness target (LUFS).

---

## The Problem

If you have a collection of Helix patches built up over time — from different sources, different guitars, different moods — their output levels are almost certainly inconsistent. Switching between patches mid-gig or mid-session means constantly riding the volume knob. Helix Balance automates the fix.

---

## How It Works

For each `.hlx` patch file:

1. **Load** — The patch is loaded on the Helix, either automatically via MIDI Program Change or by prompting you to load it manually.
2. **Measure** — A pink noise test signal is played through the Helix USB audio interface. The processed output is recorded simultaneously.
3. **Analyse** — The integrated loudness of the recording is measured in LUFS using the ITU-R BS.1770-4 standard.
4. **Adjust** — The required dB offset is calculated and written to the Output block's `Level` parameter in the `.hlx` file.
5. **Backup** — The original `.hlx` file is backed up with a timestamp before any edit is made.

---

## Requirements

- Python 3.10+
- A Line 6 Helix (Floor, Rack, LT, or Stomp) connected via USB
- The Helix appearing as an audio device and (optionally) a MIDI device on your computer

**On Windows**, install the [Line 6 Helix ASIO driver](https://line6.com/software/) to enable USB audio and MIDI. On macOS and Linux, the Helix is class-compliant and needs no driver.

### Python dependencies

```bash
pip install -r requirements.txt
```

| Package | Purpose |
|---|---|
| `sounddevice` | Full-duplex audio playback + recording via PortAudio |
| `numpy` / `scipy` | Signal generation and processing |
| `pyloudnorm` | ITU-R BS.1770-4 LUFS loudness measurement |
| `mido` + `python-rtmidi` | MIDI Program Change over USB |
| `PyYAML` | Config file parsing |
| `rich` | Formatted terminal output (optional; degrades to plain text) |

---

## Quick Start

```bash
# 1. Check that your Helix audio device is visible
python helix_balance.py list-devices

# 2. Check that your Helix MIDI port is visible (optional)
python helix_balance.py list-midi

# 3. Inspect the output block configuration of your patches (no Helix needed)
python helix_balance.py inspect /path/to/patches

# 4. Do a dry run — measure loudness without changing any files
python helix_balance.py measure /path/to/patches

# 5. Run the full pipeline — measure and adjust all patches
python helix_balance.py run /path/to/patches
```

---

## Commands

| Command | Description |
|---|---|
| `run` | Measure every patch, then adjust `.hlx` files to the target LUFS |
| `measure` | Measure only — no files are written (equivalent to `run --dry-run`) |
| `adjust` | Adjust files; with `--delta` applies a fixed offset without measuring |
| `inspect` | Print output block info for all patches (no Helix connection needed) |
| `list-devices` | List available audio devices |
| `list-midi` | List available MIDI ports |

---

## Options

```
python helix_balance.py run /path/to/patches [OPTIONS]

Measurement:
  --target-lufs LUFS     Target integrated loudness (default: -18.0 LUFS)
  --duration SECS        Test signal duration in seconds (default: 10)
  --signal TYPE          pink_noise (default) or sine_sweep

Audio:
  --audio-device NAME    Substring to match in audio device name (default: "Helix")

MIDI:
  --midi-port NAME       Substring to match in MIDI port name (default: "Helix")
  --no-midi              Disable MIDI; you load each patch manually

Adjustment:
  --delta DB             (adjust only) Apply a fixed dB offset offline, no measurement
  --dry-run              Show what would change without writing any files
  --no-backup            Disable .bak file creation before editing
  --verify               Re-measure each patch after adjustment to confirm

Workflow:
  --non-interactive      No prompts; assumes the correct patch is loaded (single-patch use)
  --csv FILE             Save a results report to a CSV file
  -v / --verbose         Enable debug logging
```

---

## Configuration

Copy and edit `config.yaml` to set your defaults:

```yaml
audio:
  device_name: "Helix"    # Substring match on your audio device name
  sample_rate: 48000
  channels: 2

measurement:
  target_lufs: -18.0      # -18 LUFS suits most instrument/live use cases
  test_signal: "pink_noise"
  duration_seconds: 10

midi:
  port_name: "Helix"
  channel: 0              # 0-indexed: 0 = MIDI Channel 1
  program_change_delay: 1.5

hlx:
  level_parameter: "Level"
  level_min: -20.0
  level_max: 20.0
```

### Choosing a target LUFS

| Target | Suitable for |
|---|---|
| `-14 LUFS` | Streaming-loudness-matched (Spotify, Apple Music) |
| `-18 LUFS` | General instrument / live use — good headroom, consistent feel |
| `-23 LUFS` | EBU R128 broadcast standard |

The default of `-18 LUFS` is a reasonable starting point for live guitar use. If all your patches feel too quiet after normalisation, raise it (e.g. `-16`); if clipping becomes an issue, lower it.

---

## Automatic Patch Loading via MIDI

With `--no-midi` disabled (the default), Helix Balance sends a MIDI Program Change before each measurement so the Helix loads the right patch automatically.

Patch filenames exported by HX Edit follow the convention `001A Patch Name.hlx`, where `001` is the 1-based preset number within a setlist. Helix Balance parses this to derive the correct Program Change value. If the filename doesn't match, it falls back to the sequential position within the folder (preset 0, 1, 2 … in Setlist 1).

To map patches to specific setlists, name your files:

```
Setlist 1 - 001A My Clean Patch.hlx
Setlist 1 - 002A Crunch.hlx
Setlist 2 - 001A Lead.hlx
```

---

## Manual Mode (no MIDI / no Helix during editing)

**Measure without MIDI:**
```bash
python helix_balance.py run /path/to/patches --no-midi
```
The tool will pause before each patch and ask you to load it manually on the Helix, then press Enter.

**Adjust files offline (no Helix connected at all):**
```bash
# Apply a fixed -3 dB offset to every patch, no measurement
python helix_balance.py adjust /path/to/patches --delta -3.0
```
This is useful if you know from a previous measurement session that all your patches are consistently X dB off target.

---

## The Test Signal

Pink noise is used as the default test signal. It has equal energy per octave, which makes it a stable and repeatable reference that exercises the full signal chain at a known level (-12 dBFS RMS).

**Important — Noise Gates:** If a patch has a Noise Gate block, its threshold must be set low enough to open with the test signal. The -12 dBFS level is chosen specifically to clear most default gate settings, but very aggressive gates may still block it. Either temporarily lower the gate threshold before measuring, or bypass the gate block.

**Dynamic processing:** The LUFS measurement assumes a roughly linear relationship between the Output block level and the measured loudness. This holds true as long as no compressors or limiters are placed *after* the Output block. If you have post-output compression (unusual but possible via effects loops), measurements may be less accurate.

---

## The .hlx File Format

Helix patches are stored as plain JSON. Helix Balance looks for blocks with `@type` values that start with `HD2_AppDspUnitOutput` and adjusts their `Level` parameter (a float in dB, range -20 to +20).

```json
{
  "data": {
    "meta": { "name": "My Patch" },
    "tone": {
      "dsp0": {
        "outputA": {
          "@type": "HD2_AppDspUnitOutput",
          "@enabled": true,
          "Level": -3.0,
          "Pan": 0.5
        }
      }
    }
  }
}
```

You can check exactly what was found in your patches at any time without any hardware:

```bash
python helix_balance.py inspect /path/to/patches
```

---

## File Structure

```
helix_balance/
├── helix_balance.py      Main CLI entry point
├── audio_engine.py       Test signal generation, playback, and recording
├── loudness.py           LUFS measurement (ITU-R BS.1770-4)
├── hlx_editor.py         .hlx JSON parser and Output block level editor
├── midi_control.py       MIDI Program Change and port management
├── batch_processor.py    Orchestrates the measure + adjust workflow
├── config.yaml           Default configuration (edit this for your setup)
└── requirements.txt      Python dependencies
```

---

## Troubleshooting

**"Audio device matching 'Helix' not found"**
Run `python helix_balance.py list-devices` and check the exact name the Helix appears under. Pass the matching substring with `--audio-device`.

**"MIDI port matching 'Helix' not found"**
Run `python helix_balance.py list-midi` and check available port names. Pass the correct substring with `--midi-port`, or use `--no-midi` to load patches manually.

**Recording is silent**
- Check the Helix is connected, powered on, and not muted.
- Check that the USB audio routing on the Helix is set to send processed signal (not dry/bypass).
- Check that no other application has exclusive control of the audio device.
- Run `python helix_balance.py list-devices` and verify input *and* output channels are available on the Helix device.

**Measured LUFS is wildly different after adjustment**
This typically means a compressor or dynamic effect is heavily influencing the output level in a non-linear way. Try measuring with the `--signal sine_sweep` option, or measure a longer duration with `--duration 20`.

**"Level X dB clamped to ±20 dB"**
The required adjustment exceeds the Helix Output block's range. The patch was adjusted as far as possible. Consider modifying the patch's gain staging (amp channel volume, cab level) to bring the signal closer to the target before re-running.

---

## Licence

GNU General Public License v2.0 — see [https://www.gnu.org/licenses/old-licenses/gpl-2.0.html](https://www.gnu.org/licenses/old-licenses/gpl-2.0.html) for the full text.
