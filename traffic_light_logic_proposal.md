# Adaptive Signal Logic: Proposed Revision

## Why the original rule needs a revision

The original plan says green-light time added should be "proportional to the other lane," but the actual rule specified is a step function: under a 7-car difference nothing changes, over a 7-car difference a flat 15 seconds gets added, and 75 seconds forces a switch. Those two statements contradict each other — a step function isn't proportional — and there are four other gaps worth fixing before this goes into a demo:

- **No normalization.** A gap of 7 cars means very different things at 8 vs 1 than at 40 vs 33. A fixed threshold treats both the same.
- **No noise handling.** Counts come from single video-frame snapshots taken every 5 seconds, run through a detector that will misclassify or miss vehicles sometimes. A rule that reacts to any single sample will flicker.
- **No safeguard against the ambulance detector's known weakness.** The ambulance signal in this project is a red/white color heuristic, not a trained classifier (documented in `traffic_sampler.py`). It will false-positive on things like red trucks or buses with ad wraps. A rule that immediately preempts the light on one flagged frame will misfire.
- **Interrupt handling resets fully.** The original rule restarts the original lane's timer from scratch after an ambulance clears. That's an unnecessary — and mildly unfair — reset instead of just resuming what was left.

## Proposed logic

**Sampling:** every 5 seconds (matches `traffic_sampler.py` / `intersection_snapshot.py`).

**Smoothing:** each axis's count is a rolling average of the last 2 samples (10 seconds), not a single raw reading. This is the direct fix for detector noise.

**Constants (tunable):**

| Constant | Value | Purpose |
|---|---|---|
| `MIN_GREEN` | 20s | Safety floor — a lane always gets enough time to clear/for pedestrians, regardless of count |
| `BASE_GREEN` | 30s | Starting point, matches original plan |
| `MAX_GREEN` | 75s | Hard fairness ceiling — matches the original plan's 30+45 cap, but applied as one clean rule instead of a two-stage threshold |
| `K` | 3s per car of net difference | Converts the count gap into added time *continuously*, instead of one fixed +15s jump |
| `SWITCH_PERSISTENCE` | 2 consecutive samples (10s) | The other axis must show more demand for two samples in a row before a switch is even considered — kills single-frame flicker |
| `AMBULANCE_PERSISTENCE` | 2 consecutive samples (10s) | The ambulance flag must hold for two samples before triggering preemption — directly compensates for the color heuristic's false-positive rate |
| `AMBULANCE_CLEARANCE` | 10s | Time given to the ambulance axis once preemption triggers, matches original plan |

**Decision logic, run every 5s tick:**

1. Update each axis's smoothed count (rolling average, window = 2 samples).
2. **Ambulance check first.** If the ambulance flag has held for `AMBULANCE_PERSISTENCE` consecutive samples on the axis that currently has red:
   - Save the active axis's remaining green time (`target_green - elapsed_green`).
   - Switch to the ambulance axis for `AMBULANCE_CLEARANCE` seconds, overriding everything below.
   - When clearance ends, restore the previous axis and **resume its saved remaining time** rather than restarting its cycle.
3. **Otherwise, proportional timing.** For the currently active axis:
   - `target_green = clamp(BASE_GREEN + K * (count_active − count_other), MIN_GREEN, MAX_GREEN)`
   - If `elapsed_green >= target_green` **and** the other axis has shown higher demand for `SWITCH_PERSISTENCE` consecutive samples, **or** `elapsed_green >= MAX_GREEN` regardless of counts (fairness override): switch axes, reset `elapsed_green = 0`.
   - Otherwise: hold, increment `elapsed_green`.

## What changed and why it's more defensible

The green-time formula is now actually proportional to the demand gap — a difference of 1 car adds a little time, a difference of 20 adds a lot, capped at `MAX_GREEN` — rather than a single arbitrary +15s step, which directly resolves the contradiction in the original write-up.

The persistence requirements on both the axis-switch and the ambulance preemption exist because the input data is noisy by construction: it comes from a rule-based color heuristic and single video frames sampled 5 seconds apart, not a certified sensor. Requiring two consecutive agreeing samples before acting is a cheap, explainable way to make the system robust to that noise, and it's honest about where the weak point in the pipeline actually is — the detector, not the light logic.

Preserving remaining green time after an ambulance interrupt (instead of resetting to a full new cycle) is closer to how real actuated/priority-preemption signal systems behave, and it avoids double-penalizing the axis that was interrupted.

`MIN_GREEN` and `MAX_GREEN` together give the system both a safety floor and a hard fairness guarantee — no axis can be starved indefinitely even during a long high-demand streak on the other side, and no axis gets a green so short it can't clear a reasonable queue.
