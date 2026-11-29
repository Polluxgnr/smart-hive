# Smart Hive

[![CI](https://github.com/Polluxgnr/smart-hive/actions/workflows/ci.yml/badge.svg)](https://github.com/Polluxgnr/smart-hive/actions/workflows/ci.yml) [![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-blue.svg)](LICENSE) ![Python 3.10-3.12](https://img.shields.io/badge/python-3.10--3.12-blue.svg)

**A €150 camera at the hive entrance that tells a beekeeper when to open the hive, and spots
hornets hunting in front of it.**

<p align="center"><img src="docs/img/demo.gif" alt="Annotated entrance video: bees tracked at the slot, a hovering European hornet flagged" width="720"></p>
<p align="center"><sub>Real entrance footage with a European hornet cut from a CC0 photo and pasted in (a composite: no openly licensed video of a hornet at a hive entrance exists). It is flagged while hovering and logged without an alert, because it is the native species.</sub></p>

Smart Hive watches the landing board with a Raspberry Pi and a webcam. It counts bees going in
and out, measures pollen inflow, crowding and agitation, and compares every day with **that
hive's own normal**. When something drifts it says so in plain words ("very little pollen
coming in: less brood? queen problem?"). When a hornet hovers in front of the entrance
it records the attack with a photo, and for the Asian hornet (*Vespa velutina*) it sends that
photo to the beekeeper's phone. Telling Asian from European hornets at this resolution is still
the weak link (see [Results](#results)). It runs offline, costs
nothing to operate, and installs with one command.

It was built for the author's grandparents' hives in France, where the Asian hornet is now a
major cause of colony losses.

## Quick start (no hardware needed)

Python 3.10-3.12, about 1.5 GB of disk for PyTorch (CPU build), no GPU.

```bash
git clone https://github.com/Polluxgnr/smart-hive.git
cd smart-hive
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[video]"
python tools/fetch_weights.py      # trained models from the v0.1.0 release, SHA-256 checked
smart-hive demo
```

On Windows, `powershell -ExecutionPolicy Bypass -File install\install_windows.ps1` does all of
this. On a Raspberry Pi, follow the [installation guide](docs/install_en.md)
([version française](docs/install_fr.md)).

## How to use it

### 1. See it work on the bundled samples

```bash
smart-hive demo                 # French interface; add --lang en for English
```

It runs the whole pipeline on the 11 [sample clips](samples/SOURCES.md) (real entrances, dusk,
rain, an empty board, hornet and wasp composites), prints what it found for each clip, and
opens the dashboard in your browser:

```text
[1/11] videos/entrance_guards.mp4 ...
    in=3 out=1 pollen=0 hornet_events=0 (4.3 fps analysed)
...
[10/11] videos/hornet_crabro_hawking.mp4 ...
    in=2 out=2 pollen=0 hornet_events=1 (5.5 fps analysed)
...
Dashboard: .../out/demo/index.html
```

Everything lands in `out/demo/`: `index.html` (the dashboard, with a month of simulated
history for a demo hive and the analysed clips), `videos/*_annotated_web.mp4` (boxes, counts,
hornet banner) and `hive_data/snapshots/` (one photo per hornet event). A run takes 5-10
minutes on a laptop CPU; `--only hornet_crabro entrance_busy` analyses just some clips.

### 2. Analyse your own video

Film the landing board from above (15-25 cm, entrance slot near the top of the image), then:

```bash
cp config.example.yaml config.yaml
smart-hive calibrate --source my_hive.mp4 --out calibration.jpg
```

`calibration.jpg` shows a frame of your video with a 10 % grid and the current zones: green
for the **entrance zone** (a thin band over the slot, where bees vanish in or appear from)
and red for the **hawking zone** (the space in front of the entrance). Edit the coordinates in
`config.yaml` (fractions of the image, `[0, 0]` = top left) until they fit, then:

```bash
smart-hive run --source my_hive.mp4 --annotate
```

It prints the counts and any hornet event, and writes `hive_data/dashboard/index.html`,
`hive_data/videos/` (annotated copy) and `hive_data/snapshots/`. Hourly results accumulate in
`hive_data/smarthive.db`, so several videos of the same hive build up its history.

### 3. Try the daily status and the alerts without a camera

The status logic needs days of history. `simulate` writes realistic hourly data for a hive with
a chosen problem, so you can see what the beekeeper would see:

```bash
smart-hive simulate --scenario queen_loss --days 40
# Simulated 40 days of 'queen_loss' for hive1. Last day: check
#  - open_hive
#  - pollen_share_check
```

Scenarios: `healthy`, `forager_loss`, `queen_loss`, `robbing`, `swarming`, `hornet`. Then
`smart-hive status` prints today's verdict in plain words and `smart-hive dashboard` rebuilds
the page.

### 4. Watch a hive for real

```bash
smart-hive run                  # camera from config.yaml: 0 = USB webcam, picamera = Pi camera
smart-hive serve                # dashboard on http://<this machine>:8080 for phones on the Wi-Fi
```

`run` analyses frames as fast as the CPU allows (set `camera.process_fps`), writes hourly rows,
refreshes the dashboard every few minutes and computes the daily status. On a Raspberry Pi the
installer turns both commands into services that restart after a power cut.

### 5. Get notified on your phone (optional, free)

Install the [ntfy](https://ntfy.sh) app, subscribe to a long, hard-to-guess topic name, and set
it in `config.yaml`:

```yaml
alerts:
  ntfy:
    enabled: true
    topic: "my-hives-7f3k9q2"
```

`smart-hive test-alert` sends a test message (`--dry-run` only prints it). You then get an
Asian-hornet alert with its photo (at most one every 15 minutes per hive) and, in the evening,
the daily status when a hive needs checking. E-mail through your own SMTP server works too;
the password is read from the `SMART_HIVE_SMTP_PASSWORD` environment variable, never from the
file. Nothing is sent anywhere unless you enable a channel.

### Commands

| Command | What it does |
|---|---|
| `smart-hive demo` | analyse the bundled samples and open the dashboard |
| `smart-hive run [--source FILE] [--annotate]` | watch the camera, or analyse a video file |
| `smart-hive calibrate [--source FILE]` | draw the configured zones on a frame |
| `smart-hive simulate --scenario NAME` | write synthetic history to try the status and alerts |
| `smart-hive status [--notify]` | today's verdict in plain words |
| `smart-hive dashboard` / `smart-hive serve` | rebuild / serve the dashboard |
| `smart-hive test-alert [--dry-run]` | check the notification channels |
| `smart-hive export --format openvino` | experimental: export the models for faster CPU inference |

All commands read `config.yaml` from the current folder, or `--config PATH`.
[config.example.yaml](config.example.yaml) documents every setting.

## What it tells the beekeeper

| Signal | Measured as | A drop or rise may mean |
|---|---|---|
| Activity | bees in + out per hour of daylight | weak colony, queen problem, poisoning (unless cold or rain) |
| Forager balance | (out − in) / (out + in) | foragers not coming back: pesticide, predation |
| Pollen inflow | share of incoming bees carrying pollen | less brood being raised: queen problem, dearth |
| Crowding | bees standing still on the board | heat, congestion, swarm preparation |
| Agitation | share of zig-zag tracks | robbing or fighting |
| Hornet pressure | *V. velutina* hawking events per hour | predation, foraging paralysis |

Each signal is judged against a **robust baseline of the same hive** (median and MAD of the
last 21 normal days), not a fixed threshold: a small colony is not "red" every day, and a
strong colony is flagged when *it* changes. A problem must last two days before the status
says "open this hive". Hornets are the exception: any hovering *V. velutina* is reported.

<p align="center"><img src="docs/img/dashboard.png" alt="Dashboard: daily status, traffic against the hive's normal, 30-day history, hornet attacks per day" width="720"></p>
<p align="center"><sub>The offline dashboard after <code>smart-hive demo</code>: a simulated month for a hive under Asian-hornet pressure (French interface; English with <code>language: en</code>).</sub></p>

## How it works

```mermaid
flowchart LR
    CAM[Camera] --> DET[YOLO11n\nbee / vespid]
    DET --> TRK[ByteTrack]
    TRK --> CLS[Crop classifier\nvoted per track]
    TRK --> CNT[Entrance counter\nIN / OUT]
    TRK --> BEH[Behaviour\nstationary, zig-zag]
    CLS --> HOR[Hornet module\nhawking events]
    CNT & BEH & HOR --> DB[(SQLite\nhourly)]
    DB --> ST[Daily status vs\nhive's own baseline]
    HOR --> AL[ntfy / e-mail]
    ST --> AL
    DB --> DASH[Offline dashboard]
```

* **Detection**: YOLO11n fine-tuned on CPU, two classes (bee, vespid).
* **Tracking**: ByteTrack, so each bee is followed across frames.
* **Species and pollen**: a YOLO11n-cls classifier on 96 px crops (bee, bee with pollen,
  *V. velutina*, *V. crabro*, wasp). Probabilities are averaged over the whole track, so one
  blurry frame cannot raise an alert.
* **Counting**: bees vanish into the entrance slot (IN) or appear from it (OUT); a line rule
  with hysteresis is also available.
* **Hornet behaviour, not presence**: an event needs hornet or wasp sightings (classifier
  and detector agreeing) over at least 3 s, in front of the entrance, within a small area and
  moving. A hornet flying past, or bees clustered at the slot, are ignored. European hornets
  (native) and wasps are logged but do not trigger alerts.

Design rationale and trade-offs: [docs/design.md](docs/design.md).

## Results

Measured on data held out from training (hives never seen, hand-checked crops), on a laptop
CPU. Full method and caveats: [docs/report.md](docs/report.md).

| What | Result |
|---|---|
| Bee detection, 3 hives never seen in training | **mAP50 0.82** (precision 0.84, recall 0.71) |
| Species / pollen classifier, held-out crops | **93.7 % accuracy**; pollen recall 0.93 |
| Hovering hornet found (20 composite clips on test hives) | **18 / 20**, none on 10 clips without an insect |
| Asian-hornet alerts | precision 1.0, recall 0.4 (species is the weak link) |
| False Asian-hornet alerts, 7.3 min of real hornet-free footage | **0** |
| Bees in / out vs manual tracks | 50-93 % of OUT on 4 of 5 videos; IN under-counted; fails on one unseen camera |
| Daily status, 40 simulated colonies x 180 days | **0** false "open this hive" days vs **42** false-alarm days with fixed thresholds |
| Speed (YOLO11n 640 px, PyTorch, laptop CPU) | 120 ms per frame detection; 3-5 analysed frames/s end to end |

What works: detecting bees and hornet *attacks*, and turning noisy counts into a calm daily
status. What does not yet: telling Asian from European hornets at entrance resolution, and
counting on a camera geometry far from the training hives. Both need footage from real hives;
that is the next step.

## Prior work

* **VespAI** (O'Shea-Wheller et al., *Communications Biology* 2024, University of Exeter):
  YOLOv5 on a Raspberry Pi that recognises *V. velutina* and *V. crabro* at a bait station.
* **BeeAlarmed** (GitHub): entrance camera flagging pollen, varroa and wasps.
* **Landing-board dataset** (Sledevič et al., 2023-24) and **VnPollenBee** (2024): the data
  that made this project possible.

Smart Hive does not reuse their code. What it adds is the combination: colony-health signals
judged against each hive's own baseline, hornet *behaviour* rather than presence, and a
one-command install with sample data for people who are not programmers.

## Repository

```
src/smarthive/   the package: counting, health, hornet, pipeline, dashboard, alerts, CLI
tools/           data download, dataset building, training, evaluation, sample generation
tests/           pytest: counting, baseline logic, alerts, hornet events, end-to-end pipeline
samples/         redistributable clips and images, with SOURCES.md
docs/            design, report, install guides (EN/FR)
install/         Raspberry Pi and Windows installers, systemd units
```

```bash
pip install -e ".[dev]" && pytest && ruff check .
```

To retrain the models from the public datasets, see [Reproduce](docs/report.md#7-reproduce).

## Privacy and safety

Everything runs on the device. No data leaves it unless you enable ntfy or e-mail in
`config.yaml`; the SMTP password is read from an environment variable and never stored. The
camera points at the hive entrance, not at people.

## Licence

[AGPL-3.0](LICENSE), because the detector is built on Ultralytics YOLO (AGPL-3.0). Sample
files keep their own licences (CC BY 4.0, CC BY-SA 4.0, CC0), listed in
[samples/SOURCES.md](samples/SOURCES.md).
