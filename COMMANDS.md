# Command Reference

All commands run as `python adaptive_traffic.py <subcommand> [flags]` from the repo root. Grouped by what you're trying to do.

## Just want to see it work

```
python adaptive_traffic.py selftest
```
Runs the controller logic's unit tests. No video, no model, no GPU - just confirms the code itself is sound. Good first check after any edit.

```
python adaptive_traffic.py dashboard
```
The main live demo: opens a native window with 4 lane feeds + control panel ("Our Model" tab). Press `s` to switch to the theoretical Fixed-vs-Adaptive comparison tab, `m` to switch back, `q` to quit.

Useful flags:
- `--seed 42` - reproducible pick of which 4 videos become Lane1-4 (only matters if you have more than 4 videos in `DATA/INPUTS`)
- `--videos a.mp4 b.mp4 c.mp4 d.mp4` - force specific lane videos instead of random pick
- `--tick-delay 800` - milliseconds each real detection tick stays on screen (default 1500; lower = faster-feeling playback)
- `--sim-seconds-per-tick 6` - how fast the Simulation tab's clock runs, independent of the real footage (default 4)
- `--base-green 10 --min-green 6 --max-green 25` - the real controller's green-time thresholds (already lowered from `simulate`'s defaults since most of your footage is under a minute long; raise these if you're using longer clips)

## Training/improving ambulance detection

```
python adaptive_traffic.py train-ambulance
```
Trains the binary ambulance/not-ambulance CNN classifier on `DATA/ambulance_dataset/{ambulance,noambulance}`. Produces `ambulance_classifier.pt`.

Useful flags:
- `--epochs 8` - more epochs only help if the false-positive problem is genuinely an undertraining issue, not a data issue (see `harvest-negatives` below first if you're seeing vans/buses/trucks misclassified)
- `--backbone resnet18` (vs default `mobilenet_v2`) - try if accuracy is unsatisfying
- `--unfreeze-backbone` - fine-tunes the whole network instead of just the classifier head; needs more data to avoid overfitting
- `--seed 7` - reproducible train/val split

```
python adaptive_traffic.py harvest-negatives
```
Crops real trucks/buses out of your own footage into `DATA/ambulance_dataset/noambulance/` as hard negatives. Run this, then re-run `train-ambulance`, if the classifier keeps flagging ordinary vans/buses/trucks as ambulances - that's a data problem (not enough hard negatives), not something more epochs fixes.

Useful flags:
- `--classes truck bus` (default) - which vehicle classes to harvest as negatives
- `--max-per-video 200` - cap per video so the dataset doesn't fill with near-duplicate frames
- `--interval 1.0` - seconds between harvested frames

Once trained, point any of `sample`/`intersection`/`simulate`/`dashboard`/`webapp` at it with:
```
--ambulance-model ambulance_classifier.pt --ambulance-threshold 0.8
```
Raise `--ambulance-threshold` toward 0.9 if it's still too trigger-happy; lower toward 0.6 if it's missing real ambulances.

If you're **not** passing `--ambulance-model`, every command below falls back to the color/pattern heuristic (`HeuristicAmbulanceDetector`) - faster and needs no training, but inherently weaker on unusual lighting/liveries than a trained classifier.

## Counting and sampling (no live window)

```
python adaptive_traffic.py sample --video DATA/INPUTS/cars_on_highway_1.mp4
```
Samples one video every `--interval` seconds, counts vehicles, saves annotated frames + a CSV to `DATA/OUTPUTS`.

```
python adaptive_traffic.py intersection --seed 42
```
Picks 4 random videos as a cross-intersection stand-in, grabs one random frame from each, counts vehicles, saves a 2x2 grid image + JSON summary to `DATA/OUTPUTS/intersection`.

## Generating data for a report/plot

```
python adaptive_traffic.py simulate --plot
```
Runs the full adaptive controller against 4 videos over time, headless (no window), logs a CSV timeline to `DATA/OUTPUTS/simulation/light_simulation_log.csv`, and (with `--plot`) saves a timeline chart showing vehicle counts + active axis + ambulance preemptions over time. This is also what calibrates the `webapp` Simulation tab's spawn rates, if you use that instead of `dashboard`.

Useful flags:
- `--seed 42` - reproducible lane pick
- `--base-green 30 --min-green 20 --max-green 75` (defaults here are the "realistic" 20-75s cycle, unlike `dashboard`'s demo-friendly lower defaults)
- `--k 3.0` - how aggressively demand imbalance stretches green time

## Browser version (optional, secondary to `dashboard`)

```
python adaptive_traffic.py webapp
```
Same idea as `dashboard`, served over HTTP at `http://127.0.0.1:5000` instead of a native window: "Our Model" tab streams the live dashboard via MJPEG, "Simulation" tab is the Fixed-vs-Adaptive comparison in the browser. Needs `flask` installed (`pip install -r requirements.txt`).

Useful flags: same `--seed`, `--videos`, `--base-green`/`--min-green`/`--max-green`/`--k`, `--ambulance-model` as `dashboard`, plus:
- `--host 0.0.0.0 --port 8080` - if you want it reachable from another device on your network

## Tuning the adaptive controller itself

These flags exist on `simulate`, `dashboard`, and `webapp`:
- `--base-green` - starting/default green duration
- `--min-green` / `--max-green` - hard floor/ceiling on green duration (max-green also forces a fairness switch even without demand)
- `--k` - how many extra seconds of green per unit of demand imbalance (higher = more aggressive, but can saturate at max-green on small imbalances if max-green-base-green is small - keep k and the green-time range in similar proportion)

## Everything at a glance

| Command | Needs a model? | Opens a window? | Purpose |
|---|---|---|---|
| `selftest` | no | no | unit tests only |
| `sample` | yes | no | count vehicles in one video, save CSV/images |
| `intersection` | yes | no | 4-video snapshot + counts |
| `simulate` | yes | no | headless controller run, CSV + optional plot |
| `dashboard` | yes | **yes (native)** | main live demo, Our Model + Simulation tabs |
| `webapp` | yes | browser | same as dashboard, over HTTP |
| `train-ambulance` | no (trains one) | no | train the ambulance classifier |
| `harvest-negatives` | yes | no | mine hard negatives for retraining |

"Needs a model" means the real YOLO weights (`yolo11x.pt` by default, or `--model` to point elsewhere).
