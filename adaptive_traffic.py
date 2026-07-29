"""
adaptive_traffic.py

Single entry point for the adaptive-traffic-light pipeline. This merges what
used to be 5 separate files (traffic_sampler.py, intersection_snapshot.py,
light_controller.py, test_light_controller.py, run_light_simulation.py) into
one script with subcommands, so there's one file to run instead of five.

Subcommands:
    sample        Sample a frame every N seconds from video(s), count vehicles,
                  save annotated images + CSV. (was traffic_sampler.py)
    intersection  Pick 4 random frames (cross-intersection stand-in) and count
                  vehicles, save a 2x2 grid + JSON summary. (was intersection_snapshot.py)
    simulate      Run the adaptive red/green controller against 4 videos over
                  time, log a CSV timeline, optionally plot it. (was
                  light_controller.py + run_light_simulation.py)
    dashboard     Same as `simulate`, but opens a live OpenCV window: a 2x2
                  grid of the 4 lane feeds plus a control panel showing which
                  axis is green, the elapsed/target green time, and ambulance
                  preemption banners. Press 'q' to quit early.
    webapp        Browser UI at http://127.0.0.1:5000. "Our Model" tab streams
                  the same dashboard composite as `dashboard` (MJPEG over
                  HTTP instead of an OpenCV window). "Simulation" tab is a
                  theoretical 4-way intersection comparing a Fixed-timer light
                  against the real AdaptiveLightController, both fed the exact
                  same seeded sequence of arriving cars, calibrated from the
                  per-lane averages in your last `simulate` run.
    train-ambulance  Train a binary ambulance/not-ambulance CNN classifier on
                  DATA/ambulance_dataset (ambulance/ + noambulance/ folders),
                  saving a checkpoint usable via --ambulance-model on every
                  other subcommand.
    harvest-negatives  Crop real trucks/buses out of your own footage into
                  DATA/ambulance_dataset/noambulance/ as hard negatives - run
                  this (then retrain) if the classifier keeps flagging vans/
                  buses as ambulances.
    selftest      Run the light-controller logic's unit tests, no video/model
                  needed. (was test_light_controller.py)

Usage:
    python adaptive_traffic.py sample
    python adaptive_traffic.py sample --video DATA/INPUTS/cars_on_highway_1.mp4
    python adaptive_traffic.py intersection --seed 42
    python adaptive_traffic.py simulate --plot
    python adaptive_traffic.py dashboard
    python adaptive_traffic.py webapp
    python adaptive_traffic.py train-ambulance
    python adaptive_traffic.py harvest-negatives
    python adaptive_traffic.py simulate --ambulance-model ambulance_classifier.pt
    python adaptive_traffic.py selftest

--------------------------------------------------------------------------
AMBULANCE DETECTION - two implementations, see AmbulanceDetector below:
Stock YOLOv8/YOLO11 weights are trained on COCO, which has NO "ambulance"
class - only car / truck / bus / motorbike, so YOLO itself never sees
"ambulance" as an option. Two ways to get an ambulance signal out of a
detected vehicle box:
  1. HeuristicAmbulanceDetector (default, no training needed): a cheap
     red/white color heuristic - it will misfire on things like red
     delivery trucks. Fine for a quick demo, not a real classifier.
  2. ClassifierAmbulanceDetector: a trained CNN (see `train-ambulance`) run
     on each cropped vehicle box. Pass its checkpoint via --ambulance-model
     on any subcommand to use it instead of the heuristic.
--------------------------------------------------------------------------
"""

import argparse
import csv
import glob
import json
import random
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2 as cv
import numpy as np


# ============================================================================
# Shared vehicle detection (used by `sample`, `intersection`, and `simulate`)
# ============================================================================

VEHICLE_CLASSES = ("car", "truck", "bus", "motorbike")


def is_likely_ambulance(frame, box, min_red_ratio=0.10, min_white_ratio=0.15,
                         max_largest_red_component_frac=0.85, max_component_width_frac=0.75):
    """Heuristic ambulance flag based on red+white coverage AND pattern inside
    a box. NOT a trained classifier - see HeuristicAmbulanceDetector.

    This went through three real-data-driven passes:

    1. min_red_ratio was originally 0.03, far too low - an ordinary white/
       silver car with its brake lights on clears that trivially (red_ratio
       ~0.04-0.07 from brake lights alone), which is the most likely reason
       ordinary cars were getting flagged.

    2. Raising the thresholds to fix that (0.12/0.30) then caused a real miss:
       tested directly against actual ambulance footage (DATA/INPUTS,
       "FASTEST AMBULANCE EVER!"), the ambulance's red/pink Battenburg-style
       livery only scored red_ratio=0.05-0.07 and white_ratio=0.15-0.18 under
       the *original* hue/saturation ranges - because its stripe color is a
       pink-leaning red (hue ~165-174 on OpenCV's 0-179 scale) that fell just
       outside the old red mask's 170-180 cutoff, and its white is slightly
       desaturated by outdoor lighting rather than pure white. Widening the
       hue range and loosening the saturation/value floors below raised that
       same real ambulance crop to red_ratio~0.13-0.15, white_ratio~0.19-0.24.

       That wider color range alone would also pick up solid-colored pink/red
       cars (tested against real frames from the same footage) - real
       ambulance livery is a *pattern* (checkered light bar + stripe band),
       which shows up as several distinct red-mask regions, not one solid
       blob: real ambulance crops gave 4-7 connected components with the
       largest covering 55-64% of the total red area, vs. exactly 1
       component covering 100% for solid-colored ordinary vehicles.

    3. That "at least 2 components, none dominant" check was then fooled by a
       real report of a burgundy/maroon truck getting flagged - a truck or
       bus with just 1-2 plain horizontal chrome/trim stripes (an extremely
       common, mundane styling detail) bisects a solid-colored body into 2-4
       evenly-sized red components purely by geometry, satisfying the old
       check with no ambulance-like pattern at all. The real difference:
       those stripe-artifact components each span the *full width* of the
       box (width fraction 1.00, verified on synthetic 2-3-stripe trucks),
       while every component in the real ambulance crops topped out at 0.55
       of the box width - because a checkerboard/light-bar pattern is
       naturally broken up in both directions, not just sliced horizontally.
       Rejecting any box where a red component spans more than
       max_component_width_frac of the crop width is what actually tells
       "ambulance-style blocky pattern" apart from "truck with a trim line".
    """
    x1, y1, x2, y2 = (max(0, int(v)) for v in box)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return False

    hsv = cv.cvtColor(crop, cv.COLOR_BGR2HSV)
    red_mask = (cv.inRange(hsv, (0, 60, 80), (14, 255, 255))
                | cv.inRange(hsv, (150, 60, 80), (180, 255, 255)))
    white_mask = cv.inRange(hsv, (0, 0, 180), (180, 60, 255))

    total_px = crop.shape[0] * crop.shape[1]
    red_ratio = cv.countNonZero(red_mask) / total_px
    white_ratio = cv.countNonZero(white_mask) / total_px
    if not (red_ratio > min_red_ratio and white_ratio > min_white_ratio):
        return False

    _, _, stats, _ = cv.connectedComponentsWithStats(red_mask, connectivity=8)
    comps = [s for s in stats[1:] if s[4] >= 3]  # skip background label 0 and noise specks
    if not comps:
        return False
    sizes = [c[4] for c in comps]
    largest_frac = max(sizes) / sum(sizes)
    if len(sizes) < 2 or largest_frac > max_largest_red_component_frac:
        return False

    box_w = crop.shape[1]
    widest_component_frac = max(c[2] for c in comps) / box_w
    return widest_component_frac <= max_component_width_frac


def crop_box(frame, box):
    x1, y1, x2, y2 = (max(0, int(v)) for v in box)
    return frame[y1:y2, x1:x2]


class AmbulanceDetector:
    """Pluggable ambulance signal for a single cropped vehicle box.
    Two implementations below: the original color heuristic (default, no
    training needed), and a trained CNN classifier once you have one."""

    def predict(self, frame, box) -> bool:
        raise NotImplementedError


class HeuristicAmbulanceDetector(AmbulanceDetector):
    """Wraps is_likely_ambulance(). Fast, needs no model, but NOT a trained
    classifier - it's a red/white color proxy and will misfire on things like
    red delivery trucks. This is the default when no --ambulance-model is given."""

    def __init__(self, min_red_ratio=0.10, min_white_ratio=0.15,
                 max_largest_red_component_frac=0.85, max_component_width_frac=0.75):
        self.min_red_ratio = min_red_ratio
        self.min_white_ratio = min_white_ratio
        self.max_largest_red_component_frac = max_largest_red_component_frac
        self.max_component_width_frac = max_component_width_frac

    def predict(self, frame, box):
        return is_likely_ambulance(frame, box, self.min_red_ratio, self.min_white_ratio,
                                    self.max_largest_red_component_frac, self.max_component_width_frac)


def letterbox_resize(img, size, fill=(114, 114, 114)):
    """Resize a PIL image to size x size, preserving aspect ratio and padding
    with a neutral gray border, instead of squashing it.

    Detection-box crops are rarely square (a car viewed at an angle is much
    wider than tall), while the training photos are closer to square. Naively
    stretching a crop to a square before classification distorts exactly the
    shape cues the model learned, which is a real source of false positives -
    letterboxing keeps proportions intact so train and inference match.
    """
    from PIL import Image
    w, h = img.size
    scale = size / max(w, h)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    resized = img.resize((new_w, new_h), Image.BILINEAR)
    canvas = Image.new("RGB", (size, size), fill)
    canvas.paste(resized, ((size - new_w) // 2, (size - new_h) // 2))
    return canvas


class ClassifierAmbulanceDetector(AmbulanceDetector):
    """Runs a trained PyTorch binary classifier (see `train-ambulance`) on
    each cropped vehicle box. Loaded once and reused across frames."""

    def __init__(self, weights_path, device="cpu", threshold=0.5, min_box_px=32):
        import torch
        from torchvision import transforms

        ckpt = torch.load(weights_path, map_location=device)
        self.device = device
        self.threshold = threshold
        self.min_box_px = min_box_px
        self.model = build_ambulance_model(ckpt["backbone"])
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(device)
        self.model.eval()

        self.class_to_idx = ckpt["class_to_idx"]
        self.ambulance_idx = self.class_to_idx["ambulance"]
        img_size = ckpt.get("img_size", 224)

        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Lambda(lambda img: letterbox_resize(img, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        self._torch = torch

    def predict(self, frame, box):
        # Boxes this small can't reliably show ambulance markings even to a
        # human - upsampling a tiny/blurry crop to the model's input size
        # mostly just feeds it noise, which is a common source of false
        # positives. Skip classification below this size instead of guessing.
        x1, y1, x2, y2 = box[:4]
        if (x2 - x1) < self.min_box_px or (y2 - y1) < self.min_box_px:
            return False

        crop = crop_box(frame, box)
        if crop.size == 0:
            return False
        rgb = cv.cvtColor(crop, cv.COLOR_BGR2RGB)
        tensor = self.transform(rgb).unsqueeze(0).to(self.device)
        with self._torch.no_grad():
            logits = self.model(tensor)
            probs = self._torch.softmax(logits, dim=1)[0]
            prob_ambulance = probs[self.ambulance_idx].item()
        return prob_ambulance > self.threshold


def load_ambulance_detector(weights_path, threshold=0.5, min_box_px=32):
    """CLI helper: returns a ClassifierAmbulanceDetector if a weights path was
    given, otherwise the default heuristic. Used by every subcommand that
    calls detect_vehicles().

    threshold: raise this (e.g. 0.8-0.9) if the classifier is flagging too
    many things as ambulances - it trades away recall for fewer false
    positives without needing to retrain.
    """
    if not weights_path:
        return HeuristicAmbulanceDetector()
    print(f"Loading trained ambulance classifier from {weights_path} (threshold={threshold}, min_box_px={min_box_px}) ...")
    return ClassifierAmbulanceDetector(weights_path, threshold=threshold, min_box_px=min_box_px)


def load_model(model_name):
    """Lazy import so everything else in this file (sampling math, controller
    logic, CSV/plotting, selftest) can run without ultralytics/torch installed."""
    from ultralytics import YOLO
    return YOLO(model_name)


def iter_sample_frames(video_path, interval_sec):
    """Yield (sample_idx, time_sec, frame) every `interval_sec` seconds."""
    cap = cv.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv.CAP_PROP_FPS) or 30.0
    frame_interval = max(1, round(fps * interval_sec))

    frame_idx = 0
    sample_idx = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % frame_interval == 0:
                yield sample_idx, frame_idx / fps, frame
                sample_idx += 1
            frame_idx += 1
    finally:
        cap.release()


_DEFAULT_AMBULANCE_DETECTOR = None


def detect_vehicles(model, frame, conf_thresh=0.35, ambulance_detector=None):
    """Run YOLO on a single frame. Returns (counts dict, annotated frame, ambulance_flagged count).

    ambulance_detector: an AmbulanceDetector instance (see load_ambulance_detector()).
    Defaults to the color heuristic if not given, so existing callers keep working unchanged.
    """
    global _DEFAULT_AMBULANCE_DETECTOR
    if ambulance_detector is None:
        if _DEFAULT_AMBULANCE_DETECTOR is None:
            _DEFAULT_AMBULANCE_DETECTOR = HeuristicAmbulanceDetector()
        ambulance_detector = _DEFAULT_AMBULANCE_DETECTOR

    class_ids = {cid: name for cid, name in model.names.items() if name in VEHICLE_CLASSES}
    results = model(frame, verbose=False)[0]
    annotated = frame.copy()
    counts = {name: 0 for name in VEHICLE_CLASSES}
    ambulance_flagged = 0

    boxes = results.boxes
    if boxes is not None and len(boxes) > 0:
        xyxy = boxes.xyxy.cpu().numpy()
        cls_ids = boxes.cls.cpu().numpy().astype(int)
        confs = boxes.conf.cpu().numpy()

        for box, cls_id, conf in zip(xyxy, cls_ids, confs):
            if conf < conf_thresh or cls_id not in class_ids:
                continue
            name = class_ids[cls_id]
            counts[name] += 1

            flagged = ambulance_detector.predict(frame, box)
            ambulance_flagged += int(flagged)

            x1, y1, x2, y2 = (int(v) for v in box)
            color = (0, 0, 255) if flagged else (0, 200, 0)
            label = f"{'AMBULANCE?' if flagged else name} {conf:.2f}"
            cv.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            cv.putText(annotated, label, (x1, max(0, y1 - 8)), cv.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    return counts, annotated, ambulance_flagged


def select_lane_videos(explicit_videos, seed=None):
    """Pick the 4 videos to use as Lane1-4 for `intersection`/`simulate`/`dashboard`.

    If not given explicitly and more than 4 videos exist in DATA/INPUTS, picks
    4 at random each run (pass --seed for a reproducible pick) instead of
    silently always taking the same 4 - with more than 4 clips around, "first
    4 alphabetically" is an arbitrary and unstable default.
    """
    if explicit_videos:
        return list(explicit_videos)[:4]

    all_videos = sorted(glob.glob("DATA/INPUTS/*.mp4"))
    if len(all_videos) < 4:
        raise SystemExit(f"Need 4 videos (one per lane), found {len(all_videos)} in DATA/INPUTS.")
    if len(all_videos) == 4:
        return all_videos

    rng = random.Random(seed)
    chosen = sorted(rng.sample(all_videos, 4))
    print(f"{len(all_videos)} videos found in DATA/INPUTS - randomly picked 4 for this run "
          f"(use --seed for a reproducible pick, or --videos to choose explicitly):")
    for v in chosen:
        print(f"  {Path(v).name}")
    return chosen


# ============================================================================
# `sample` subcommand - periodic frame sampling + counting
# ============================================================================

def process_video(video_path, model, interval_sec, out_root, conf_thresh=0.35, ambulance_detector=None):
    video_path = Path(video_path)
    stem = video_path.stem
    frames_dir = Path(out_root) / "frames" / stem
    frames_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for sample_idx, t_sec, frame in iter_sample_frames(video_path, interval_sec):
        counts, annotated, ambulance_flagged = detect_vehicles(model, frame, conf_thresh, ambulance_detector)

        raw_path = frames_dir / f"frame_{sample_idx:03d}_{t_sec:.0f}s.jpg"
        ann_path = frames_dir / f"frame_{sample_idx:03d}_{t_sec:.0f}s_annotated.jpg"
        cv.imwrite(str(raw_path), frame)
        cv.imwrite(str(ann_path), annotated)

        row = {
            "video": video_path.name,
            "sample_idx": sample_idx,
            "time_sec": round(t_sec, 1),
            "car": counts["car"],
            "truck": counts["truck"],
            "bus": counts["bus"],
            "motorbike": counts["motorbike"],
            "total_vehicles": sum(counts.values()),
            "ambulance_flagged": ambulance_flagged,
            "raw_frame": raw_path.name,
            "annotated_frame": ann_path.name,
        }
        rows.append(row)
        print(
            f"[{video_path.name}] t={row['time_sec']:>6}s  "
            f"total={row['total_vehicles']:<3} car={row['car']} truck={row['truck']} "
            f"bus={row['bus']} moto={row['motorbike']}  ambulance?={row['ambulance_flagged']}"
        )

    csv_path = Path(out_root) / f"{stem}_traffic_log.csv"
    if rows:
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    return rows, csv_path


def sample_main(args):
    if args.video:
        videos = [args.video]
    else:
        videos = sorted(glob.glob("DATA/INPUTS/*.mp4"))
        if not videos:
            raise SystemExit("No videos found in DATA/INPUTS and no --video given.")

    print(f"Loading model {args.model} ...")
    model = load_model(args.model)
    ambulance_detector = load_ambulance_detector(args.ambulance_model, args.ambulance_threshold, args.ambulance_min_box)
    if args.ambulance_model:
        print("NOTE: ambulance flagging uses your trained classifier.\n")
    else:
        print("NOTE: ambulance flagging is a red/white color heuristic, not a trained classifier "
              "(pass --ambulance-model to use a trained one).\n")

    all_rows = []
    for video in videos:
        rows, csv_path = process_video(video, model, args.interval, args.out, args.conf, ambulance_detector)
        all_rows.extend(rows)
        print(f"-> wrote {len(rows)} sampled frames + log to {csv_path}\n")

    if len(videos) > 1 and all_rows:
        combined_path = Path(args.out) / "traffic_summary.csv"
        with open(combined_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=all_rows[0].keys())
            writer.writeheader()
            writer.writerows(all_rows)
        print(f"Combined summary across all videos -> {combined_path}")


# ============================================================================
# `intersection` subcommand - 4 random frames as an intersection stand-in
# ============================================================================

# Which of the 4 selected lanes get summed together for comparison.
PAIR_A = (0, 1)  # Lane 1 + Lane 2
PAIR_B = (2, 3)  # Lane 3 + Lane 4


def pick_random_frame(video_path, rng, margin_sec=1.0):
    cap = cv.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {video_path}")

    fps = cap.get(cv.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
    margin_frames = int(fps * margin_sec)

    lo = min(margin_frames, max(0, total_frames - 1))
    hi = max(lo, total_frames - 1 - margin_frames)
    frame_idx = rng.randint(lo, hi) if hi > lo else 0

    cap.set(cv.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise RuntimeError(f"Could not read frame {frame_idx} from {video_path}")
    return frame_idx, frame_idx / fps, frame


def fit_label(label, max_width_px, font=cv.FONT_HERSHEY_SIMPLEX, scale=0.7, thickness=2):
    """Shorten a label with a trailing ellipsis until it fits max_width_px.
    Long video filenames were overflowing straight past the cell edge with no
    clipping/wrapping at all, silently cutting off whatever came after them
    in the string (including the vehicle count, if it was placed at the end)
    - callers should put the most important part of the label first so only
    the less-critical tail ever gets truncated here."""
    (w, _), _ = cv.getTextSize(label, font, scale, thickness)
    if w <= max_width_px:
        return label
    while len(label) > 1:
        label = label[:-1]
        candidate = label.rstrip() + "..."
        (w, _), _ = cv.getTextSize(candidate, font, scale, thickness)
        if w <= max_width_px:
            return candidate
    return label


def make_grid(images, labels, cell_size=(480, 270)):
    resized = [cv.resize(img, cell_size) for img in images]
    for img, label in zip(resized, labels):
        label = fit_label(label, cell_size[0] - 12)
        cv.rectangle(img, (0, 0), (cell_size[0], 34), (0, 0, 0), cv.FILLED)
        cv.putText(img, label, (8, 24), cv.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    top = np.hstack(resized[0:2])
    bottom = np.hstack(resized[2:4])
    return np.vstack([top, bottom])


def intersection_main(args):
    videos = select_lane_videos(args.videos, args.seed)

    rng = random.Random(args.seed)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    print(f"Loading model {args.model} ...")
    model = load_model(args.model)
    ambulance_detector = load_ambulance_detector(args.ambulance_model, args.ambulance_threshold, args.ambulance_min_box)

    lanes = []
    for i, video in enumerate(videos, start=1):
        frame_idx, t_sec, frame = pick_random_frame(video, rng)
        counts, annotated, ambulance_flagged = detect_vehicles(model, frame, args.conf, ambulance_detector)
        total = sum(counts.values())

        raw_path = out_dir / f"{run_id}_lane{i}_raw.jpg"
        ann_path = out_dir / f"{run_id}_lane{i}_annotated.jpg"
        cv.imwrite(str(raw_path), frame)
        cv.imwrite(str(ann_path), annotated)

        lane = {
            "lane": i, "video": Path(video).name, "frame_idx": frame_idx, "time_sec": round(t_sec, 2),
            **counts, "total_vehicles": total, "ambulance_flagged": ambulance_flagged,
            "raw_frame": raw_path.name, "annotated_frame": ann_path.name,
        }
        lanes.append(lane)
        print(
            f"Lane {i} ({Path(video).name} @ {t_sec:.1f}s): total={total}  "
            f"car={counts['car']} truck={counts['truck']} bus={counts['bus']} moto={counts['motorbike']}  "
            f"ambulance?={ambulance_flagged}"
        )

    sum_a = sum(lanes[i]["total_vehicles"] for i in PAIR_A)
    sum_b = sum(lanes[i]["total_vehicles"] for i in PAIR_B)
    diff = abs(sum_a - sum_b)
    print(f"\nAxis A (Lane {PAIR_A[0] + 1} + Lane {PAIR_A[1] + 1}) = {sum_a}")
    print(f"Axis B (Lane {PAIR_B[0] + 1} + Lane {PAIR_B[1] + 1}) = {sum_b}")
    print(f"Difference = {diff}")

    labels = [f"Lane {l['lane']} ({l['total_vehicles']})" for l in lanes]
    grid_images = [cv.imread(str(out_dir / l["annotated_frame"])) for l in lanes]
    grid = make_grid(grid_images, labels)
    grid_path = out_dir / f"{run_id}_grid.jpg"
    cv.imwrite(str(grid_path), grid)
    print(f"\nSaved 2x2 intersection grid -> {grid_path}")

    summary = {
        "run_id": run_id, "lanes": lanes,
        "axis_a_lanes": [i + 1 for i in PAIR_A], "axis_a_total": sum_a,
        "axis_b_lanes": [i + 1 for i in PAIR_B], "axis_b_total": sum_b,
        "difference": diff, "grid_image": grid_path.name,
    }
    summary_path = out_dir / f"{run_id}_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary -> {summary_path}")


# ============================================================================
# Adaptive red/green controller (pure logic, no CV dependency)
# ============================================================================

@dataclass
class ControllerConfig:
    min_green: float = 20.0
    base_green: float = 30.0
    max_green: float = 75.0
    k: float = 3.0
    smoothing_window_sec: float = 2.0       # rolling-average window, in seconds of real time
    switch_persistence_sec: float = 2.0     # other axis must lead for this many real seconds before switching
    ambulance_persistence_sec: float = 2.0  # ambulance flag must hold for this many real seconds before preempting
    ambulance_clearance: float = 10.0


class AdaptiveLightController:
    """See traffic_light_logic_proposal.md for the reasoning behind this design."""

    def __init__(self, config: ControllerConfig = None, start_axis: str = "A"):
        self.cfg = config or ControllerConfig()
        assert start_axis in ("A", "B")

        # (timestamp, value) pairs, pruned to a trailing time window each step
        # rather than a fixed-length deque - keeps the smoothing window a
        # constant number of *seconds* no matter how the sampling --interval
        # is set, instead of silently meaning something different every time
        # the interval changes.
        self.window_a = []
        self.window_b = []

        self.active_axis = start_axis
        self.elapsed_green = 0.0
        self.switch_streak = 0.0
        self.ambulance_streak = 0.0

        self.in_preemption = False
        self.preemption_elapsed = 0.0
        self.saved_axis = None

        self.total_time = 0.0
        self.switch_count = 0
        self.ambulance_preemption_count = 0

    def _other(self, axis):
        return "B" if axis == "A" else "A"

    def _smoothed(self):
        sa = sum(v for _, v in self.window_a) / len(self.window_a) if self.window_a else 0.0
        sb = sum(v for _, v in self.window_b) / len(self.window_b) if self.window_b else 0.0
        return sa, sb

    def step(self, dt, count_a, count_b, ambulance_a=False, ambulance_b=False):
        cfg = self.cfg
        self.total_time += dt
        self.window_a.append((self.total_time, count_a))
        self.window_b.append((self.total_time, count_b))
        cutoff = self.total_time - cfg.smoothing_window_sec
        self.window_a = [(t, v) for t, v in self.window_a if t >= cutoff]
        self.window_b = [(t, v) for t, v in self.window_b if t >= cutoff]
        smoothed_a, smoothed_b = self._smoothed()

        if self.in_preemption:
            self.preemption_elapsed += dt
            if self.preemption_elapsed >= cfg.ambulance_clearance:
                self.in_preemption = False
                self.active_axis = self.saved_axis
                self.saved_axis = None
                self.preemption_elapsed = 0.0
                event = "ambulance_preempt_end"
            else:
                event = "ambulance_preempt_hold"
            return {
                "time": self.total_time, "active_axis": self.active_axis,
                "elapsed_green": self.elapsed_green, "target_green": None,
                "smoothed_a": smoothed_a, "smoothed_b": smoothed_b,
                "event": event, "in_preemption": self.in_preemption,
            }

        red_axis = self._other(self.active_axis)
        ambulance_on_red = ambulance_b if red_axis == "B" else ambulance_a
        # Decay rather than hard-reset on a miss: a real per-frame ambulance
        # signal (heuristic or classifier) flickers - a single missed frame
        # from motion blur, a brief occlusion, or the box size dipping under
        # min_box_px shouldn't wipe out several seconds of otherwise-correct
        # detections. Verified against realistic flaky-detector simulations:
        # the old hard-reset version needed a fully unbroken run of true
        # detections for the whole persistence window, so at a fairly good
        # 85% real per-frame detection rate it averaged ~5.6s (worst case
        # 24s+) to actually trigger preemption, and at 70% it failed to
        # trigger at all within 60s in over 10% of trials - easily longer
        # than an ambulance stays in frame in a short clip. Decaying by dt on
        # a miss (instead of zeroing) keeps the "must be genuinely sustained,
        # not a one-frame fluke" property while tolerating realistic noise.
        if ambulance_on_red:
            self.ambulance_streak = min(self.ambulance_streak + dt, cfg.ambulance_persistence_sec)
        else:
            self.ambulance_streak = max(0.0, self.ambulance_streak - dt)

        if self.ambulance_streak >= cfg.ambulance_persistence_sec:
            self.in_preemption = True
            self.preemption_elapsed = 0.0
            self.saved_axis = self.active_axis
            self.active_axis = red_axis
            self.ambulance_streak = 0.0
            self.ambulance_preemption_count += 1
            return {
                "time": self.total_time, "active_axis": self.active_axis,
                "elapsed_green": self.elapsed_green, "target_green": None,
                "smoothed_a": smoothed_a, "smoothed_b": smoothed_b,
                "event": "ambulance_preempt_start", "in_preemption": True,
            }

        active_count = smoothed_a if self.active_axis == "A" else smoothed_b
        other_count = smoothed_b if self.active_axis == "A" else smoothed_a
        diff = active_count - other_count

        target_green = max(cfg.min_green, min(cfg.max_green, cfg.base_green + cfg.k * diff))
        self.elapsed_green += dt

        other_has_more = other_count > active_count
        self.switch_streak = self.switch_streak + dt if other_has_more else 0.0

        forced = self.elapsed_green >= cfg.max_green
        ready = self.elapsed_green >= target_green
        should_switch = forced or (ready and self.switch_streak >= cfg.switch_persistence_sec)

        event = "hold"
        if should_switch:
            self.active_axis = self._other(self.active_axis)
            self.elapsed_green = 0.0
            self.switch_streak = 0.0
            self.switch_count += 1
            event = "switch_forced" if forced else "switch"

        return {
            "time": self.total_time, "active_axis": self.active_axis,
            "elapsed_green": self.elapsed_green, "target_green": target_green,
            "smoothed_a": smoothed_a, "smoothed_b": smoothed_b,
            "event": event, "in_preemption": False,
        }


# ============================================================================
# `simulate` subcommand - run the controller against 4 videos over time
# ============================================================================

def lane_total(counts):
    return sum(counts.values())


def run_simulation(videos, model, interval, conf_thresh, cfg, ambulance_detector=None):
    controller = AdaptiveLightController(config=cfg, start_axis="A")
    streams = [iter_sample_frames(v, interval) for v in videos]
    rows = []

    for tick in zip(*streams):
        lane_results = []
        for (sample_idx, t_sec, frame) in tick:
            counts, _annotated, ambulance_flagged = detect_vehicles(model, frame, conf_thresh, ambulance_detector)
            lane_results.append({"time_sec": t_sec, "total": lane_total(counts), "ambulance_flagged": ambulance_flagged, **counts})

        axis_a_count = lane_results[0]["total"] + lane_results[1]["total"]
        axis_b_count = lane_results[2]["total"] + lane_results[3]["total"]
        ambulance_a = (lane_results[0]["ambulance_flagged"] > 0) or (lane_results[1]["ambulance_flagged"] > 0)
        ambulance_b = (lane_results[2]["ambulance_flagged"] > 0) or (lane_results[3]["ambulance_flagged"] > 0)

        state = controller.step(dt=interval, count_a=axis_a_count, count_b=axis_b_count, ambulance_a=ambulance_a, ambulance_b=ambulance_b)

        row = {
            "time_sec": round(state["time"], 1),
            "lane1_count": lane_results[0]["total"], "lane2_count": lane_results[1]["total"],
            "lane3_count": lane_results[2]["total"], "lane4_count": lane_results[3]["total"],
            "axis_a_count": axis_a_count, "axis_b_count": axis_b_count,
            "axis_a_smoothed": round(state["smoothed_a"], 2), "axis_b_smoothed": round(state["smoothed_b"], 2),
            "active_axis": state["active_axis"], "elapsed_green": round(state["elapsed_green"], 1),
            "target_green": round(state["target_green"], 1) if state["target_green"] is not None else "",
            "in_preemption": state["in_preemption"], "event": state["event"],
            "ambulance_a": ambulance_a, "ambulance_b": ambulance_b,
        }
        rows.append(row)

        flag = ""
        if state["event"] in ("switch", "switch_forced"):
            flag = "  <-- SWITCH" + (" (forced/fairness cap)" if state["event"] == "switch_forced" else "")
        elif state["event"] == "ambulance_preempt_start":
            flag = "  <-- AMBULANCE PREEMPT"
        elif state["event"] == "ambulance_preempt_end":
            flag = "  <-- resume normal cycle"

        print(
            f"t={row['time_sec']:>6}s  A={axis_a_count:<3} B={axis_b_count:<3}  "
            f"GREEN={state['active_axis']}  elapsed={row['elapsed_green']:<5} target={row['target_green']}{flag}"
        )

    return rows, controller


def write_csv(rows, out_path):
    if not rows:
        return
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def maybe_plot(rows, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    times = [r["time_sec"] for r in rows]
    axis_a = [r["axis_a_count"] for r in rows]
    axis_b = [r["axis_b_count"] for r in rows]

    fig, ax = plt.subplots(figsize=(11, 4))
    prev_t = times[0] if times else 0
    for r in rows:
        color = "#d6f5d6" if r["active_axis"] == "A" else "#d6e4f5"
        ax.axvspan(prev_t, r["time_sec"], color=color, alpha=0.6, zorder=0)
        prev_t = r["time_sec"]

    ax.plot(times, axis_a, label="Axis A (Lane1+Lane2)", color="green", marker="o")
    ax.plot(times, axis_b, label="Axis B (Lane3+Lane4)", color="blue", marker="o")

    for r in rows:
        if r["event"] == "ambulance_preempt_start":
            ax.axvline(r["time_sec"], color="red", linestyle="--", linewidth=1.5)
            ax.text(r["time_sec"], max(axis_a + axis_b) * 0.95, "ambulance", color="red", rotation=90, va="top", ha="right", fontsize=8)

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Vehicle count")
    ax.set_title("Adaptive signal simulation: vehicle counts & active axis over time\n(green shading = Axis A has the light, blue shading = Axis B)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"Saved timeline plot -> {out_path}")


def print_summary(rows, controller, interval):
    if not rows:
        print("No samples processed.")
        return
    total_time = rows[-1]["time_sec"]
    axis_a_ticks = sum(1 for r in rows if r["active_axis"] == "A" and not r["in_preemption"])
    axis_b_ticks = sum(1 for r in rows if r["active_axis"] == "B" and not r["in_preemption"])
    preempt_ticks = sum(1 for r in rows if r["in_preemption"])

    print("\n--- Simulation summary ---")
    print(f"Total simulated time: {total_time}s over {len(rows)} samples")
    print(f"Light switches (demand-driven or fairness-forced): {controller.switch_count}")
    print(f"Ambulance preemptions triggered: {controller.ambulance_preemption_count}")
    print(f"Approx. green time -> Axis A: {axis_a_ticks * interval}s, Axis B: {axis_b_ticks * interval}s, "
          f"ambulance clearance: {preempt_ticks * interval}s")


def simulate_main(args):
    videos = select_lane_videos(args.videos, args.seed)
    print("Lane assignment:")
    for i, v in enumerate(videos, start=1):
        print(f"  Lane {i}: {Path(v).name}")
    print("Axis A = Lane1+Lane2, Axis B = Lane3+Lane4\n")

    print(f"Loading model {args.model} ...")
    model = load_model(args.model)
    ambulance_detector = load_ambulance_detector(args.ambulance_model, args.ambulance_threshold, args.ambulance_min_box)

    cfg = ControllerConfig(base_green=args.base_green, min_green=args.min_green, max_green=args.max_green, k=args.k)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, controller = run_simulation(videos, model, args.interval, args.conf, cfg, ambulance_detector)

    csv_path = out_dir / "light_simulation_log.csv"
    write_csv(rows, csv_path)
    print(f"\nSaved timeline log -> {csv_path}")
    print_summary(rows, controller, args.interval)

    if args.plot:
        maybe_plot(rows, out_dir / "light_simulation_timeline.png")


# ============================================================================
# Theoretical Fixed-vs-Adaptive intersection simulation, rendered as a second
# tab inside the same native OpenCV `dashboard` window (press 's'/'m' to
# switch - see dashboard_main below). No browser involved: this is drawn with
# plain cv2 calls, same as the rest of the dashboard.
# ============================================================================

SIM_AXIS_OF = {"N": "A", "S": "A", "E": "B", "W": "B"}  # opposite approaches share a phase - real intersection geometry


class FixedTimerController:
    """Dumb baseline for comparison: alternates a flat cycle_sec on each axis,
    no demand awareness, no ambulance handling - that gap is the whole point
    of the demo."""

    def __init__(self, cycle_sec=30.0, start_axis="A"):
        self.cycle_sec = cycle_sec
        self.active_axis = start_axis
        self.elapsed_green = 0.0
        self.total_time = 0.0
        self.switch_count = 0

    def _other(self, axis):
        return "B" if axis == "A" else "A"

    def step(self, dt):
        self.total_time += dt
        self.elapsed_green += dt
        event = "hold"
        if self.elapsed_green >= self.cycle_sec:
            self.active_axis = self._other(self.active_axis)
            self.elapsed_green = 0.0
            self.switch_count += 1
            event = "switch"
        return {
            "time": self.total_time, "active_axis": self.active_axis,
            "elapsed_green": self.elapsed_green, "event": event, "in_preemption": False,
        }


class SimulationEngine:
    """Car spawn/queue/wait-time simulation for one intersection panel. Each
    car has a fixed queue slot (stop_pos) spaced by min_gap so cars can never
    physically overlap without needing a separate collision check."""

    def __init__(self, rng, lane_rates, axis_of, speed=0.45):
        self.rng = rng  # a random.Random instance
        self.lane_rates = lane_rates  # {N,E,S,W} -> spawn probability per second
        self.axis_of = axis_of
        self.speed = speed
        self.min_gap = 0.09
        self.cars = {lane: [] for lane in "NESW"}
        self.next_id = 0
        self.total_spawned = 0
        self.total_cleared = 0
        self.completed_wait_times = []
        self.total_idle_seconds = 0.0

    def step(self, dt, active_axis):
        for lane in "NESW":
            if self.rng.random() < self.lane_rates[lane] * dt:
                self.cars[lane].append({"id": self.next_id, "dist": 0.0, "wait_time": 0.0, "waiting": False})
                self.next_id += 1
                self.total_spawned += 1

            green = self.axis_of[lane] == active_axis
            stop_line = 1.0 - self.min_gap

            # Car-following: each car is capped by the position of the car
            # directly ahead of it (minus min_gap), not by a fixed slot based
            # purely on its static queue index. Earlier this used a fixed
            # per-index stop_pos, which meant only the very front car (i==0)
            # ever moved - everyone else sat frozen in place even during a
            # long green phase, since their cap never updated as the car(s)
            # ahead pulled away. That's what made queued traffic look
            # perfectly still despite a green light, and it also meant
            # frequent light switches (as with the demand-driven controller)
            # wasted crossing capacity - only one car per lane could ever
            # benefit from a green phase, however long it lasted.
            ahead_dist = None
            for i, car in enumerate(self.cars[lane]):
                follow_cap = 1.2 if ahead_dist is None else (ahead_dist - self.min_gap)
                cap = follow_cap if green else min(follow_cap, stop_line)
                target = max(0.0, min(cap, car["dist"] + dt * self.speed))
                car["waiting"] = target >= cap - 1e-3 and target < stop_line + 1e-3
                car["dist"] = target
                ahead_dist = target

            for car in self.cars[lane]:
                if car["waiting"]:
                    car["wait_time"] += dt
                    self.total_idle_seconds += dt

            still_here = []
            for car in self.cars[lane]:
                if car["dist"] >= 1.15:
                    self.completed_wait_times.append(car["wait_time"])
                    self.total_cleared += 1
                else:
                    still_here.append(car)
            self.cars[lane] = still_here

    def metrics(self):
        n = len(self.completed_wait_times)
        avg_wait = (sum(self.completed_wait_times) / n) if n else 0.0
        currently_queued = sum(1 for lane in "NESW" for c in self.cars[lane] if c["waiting"])
        return {
            "total_spawned": self.total_spawned, "total_cleared": self.total_cleared,
            "avg_wait_sec": avg_wait, "currently_queued": currently_queued,
            "total_idle_seconds": self.total_idle_seconds,
        }


GRID_COLS = 2         # queued cars fan out side-by-side this many wide instead of one long line
GRID_ROW_GAP = 0.16   # fraction of the approach zone's length used per grid row


def lane_car_position(lane, dist, waiting, index, w, h, cx, cy, road_half):
    """Maps a car to a canvas pixel position.

    dist runs 0 (spawn edge) -> 1.0 (the stop line at the near edge of the
    intersection square) -> 1.2 (fully exited past the far edge). Mapping
    dist=1.0 to the stop line - not to the far edge of the canvas, as an
    earlier version of this did - is what keeps queued cars confined before
    the intersection instead of rendering deep inside/past it.

    A car that's actively moving (waiting=False - either the front car
    crossing, or a car still catching up to its queue slot) is drawn along
    the lane's centerline at its continuous dist. A car that's stopped
    (waiting=True) is instead placed in a small side-by-side grid (GRID_COLS
    wide) by its queue index, confined strictly between the spawn edge and
    the stop line - so a deep queue fans out across the lane's width instead
    of stacking endlessly along its length.
    """
    off = road_half * 0.5

    def grid_lateral(col):
        return (col - (GRID_COLS - 1) / 2) * (road_half * 0.45)

    def grid_row_frac(row):
        return min(0.95, row * GRID_ROW_GAP)  # 0 = at the stop line, ->1 = toward the spawn edge

    if lane == "N":
        near_edge = cy - road_half
        if waiting:
            row, col = index // GRID_COLS, index % GRID_COLS
            x = cx - off + grid_lateral(col)
            y = near_edge * (1 - grid_row_frac(row))
        else:
            x = cx - off
            y = dist * near_edge if dist <= 1.0 else near_edge + (dist - 1.0) / 0.2 * (h - near_edge)
        return (x, y)

    if lane == "S":
        near_edge = cy + road_half
        if waiting:
            row, col = index // GRID_COLS, index % GRID_COLS
            x = cx + off + grid_lateral(col)
            y = h - (h - near_edge) * (1 - grid_row_frac(row))
        else:
            x = cx + off
            y = h - dist * (h - near_edge) if dist <= 1.0 else near_edge - (dist - 1.0) / 0.2 * near_edge
        return (x, y)

    if lane == "E":
        near_edge = cx + road_half
        if waiting:
            row, col = index // GRID_COLS, index % GRID_COLS
            y = cy - off + grid_lateral(col)
            x = w - (w - near_edge) * (1 - grid_row_frac(row))
        else:
            y = cy - off
            x = w - dist * (w - near_edge) if dist <= 1.0 else near_edge - (dist - 1.0) / 0.2 * near_edge
        return (x, y)

    if lane == "W":
        near_edge = cx - road_half
        if waiting:
            row, col = index // GRID_COLS, index % GRID_COLS
            y = cy + off + grid_lateral(col)
            x = near_edge * (1 - grid_row_frac(row))
        else:
            y = cy + off
            x = dist * near_edge if dist <= 1.0 else near_edge + (dist - 1.0) / 0.2 * (w - near_edge)
        return (x, y)

    return (cx, cy)


def draw_intersection_panel(engine, axis_of, light_state, size=380):
    """One plus-shaped intersection, bird's-eye. The green axis is drawn as
    one continuous strip straight through the square; the red axis's two
    arms stop at the square's edges - visually cut off by the green road."""
    w = h = size
    cx, cy = w // 2, h // 2
    road_half = int(min(w, h) * 0.11)
    img = np.full((h, w, 3), (216, 231, 223), dtype=np.uint8)

    road_color = (58, 58, 58)
    cv.rectangle(img, (cx - road_half, 0), (cx + road_half, h), road_color, cv.FILLED)
    cv.rectangle(img, (0, cy - road_half), (w, cy + road_half), road_color, cv.FILLED)

    active_axis = light_state["active_axis"]
    ns_green = axis_of["N"] == active_axis
    RED, GREEN = (60, 76, 231), (113, 204, 46)

    overlay = img.copy()
    if ns_green:
        cv.rectangle(overlay, (0, cy - road_half), (cx - road_half, cy + road_half), RED, cv.FILLED)
        cv.rectangle(overlay, (cx + road_half, cy - road_half), (w, cy + road_half), RED, cv.FILLED)
    else:
        cv.rectangle(overlay, (cx - road_half, 0), (cx + road_half, cy - road_half), RED, cv.FILLED)
        cv.rectangle(overlay, (cx - road_half, cy + road_half), (cx + road_half, h), RED, cv.FILLED)
    cv.addWeighted(overlay, 0.45, img, 0.55, 0, img)

    overlay = img.copy()
    if ns_green:
        cv.rectangle(overlay, (cx - road_half, 0), (cx + road_half, h), GREEN, cv.FILLED)
    else:
        cv.rectangle(overlay, (0, cy - road_half), (w, cy + road_half), GREEN, cv.FILLED)
    cv.addWeighted(overlay, 0.55, img, 0.45, 0, img)

    cv.rectangle(img, (cx - road_half, cy - road_half), (cx + road_half, cy + road_half), (30, 30, 30), 2)

    car_r = max(3, road_half // 5)
    for lane in "NESW":
        for idx, car in enumerate(engine.cars[lane]):
            x, y = lane_car_position(lane, car["dist"], car["waiting"], idx, w, h, cx, cy, road_half)
            color = (40, 57, 192) if car["waiting"] else (60, 40, 20)
            cv.circle(img, (int(x), int(y)), car_r, color, cv.FILLED)

    r = max(6, int(road_half * 0.28))
    positions = {
        "N": (cx, cy - road_half - r - 6), "S": (cx, cy + road_half + r + 6),
        "E": (cx + road_half + r + 6, cy), "W": (cx - road_half - r - 6, cy),
    }
    # Opposing colors like a real traffic light: active axis is green (blue
    # if this panel is ever driven into ambulance preemption), the other axis
    # is always red rather than a neutral gray.
    for lane, (px, py) in positions.items():
        if axis_of[lane] != active_axis:
            color = (0, 0, 200)
        else:
            color = (235, 99, 37) if light_state.get("in_preemption") else (0, 190, 0)
        cv.circle(img, (int(px), int(py)), r, color, cv.FILLED)
        cv.circle(img, (int(px), int(py)), r, (15, 15, 15), 1)

    return img


def build_simulation_frame(fixed_engine, adaptive_engine, fixed_ctrl, adaptive_ctrl,
                            fixed_state, adaptive_state, seed, panel_size=380):
    """Side-by-side Fixed-timer vs Adaptive comparison + a metrics strip,
    composed into one image for the 'Simulation' tab of the dashboard window."""
    left = draw_intersection_panel(fixed_engine, SIM_AXIS_OF, fixed_state, panel_size)
    right = draw_intersection_panel(adaptive_engine, SIM_AXIS_OF, adaptive_state, panel_size)

    label_h = 30

    def with_label(img, text):
        canvas = np.full((label_h + img.shape[0], img.shape[1], 3), (30, 30, 30), dtype=np.uint8)
        cv.putText(canvas, text, (10, 22), FONT, 0.65, (255, 255, 255), 2)
        canvas[label_h:, :] = img
        return canvas

    left_l = with_label(left, "FIXED TIMER (30s flat cycle)")
    right_l = with_label(right, "ADAPTIVE (our controller)")
    gap = np.full((left_l.shape[0], 16, 3), (18, 18, 18), dtype=np.uint8)
    top = np.hstack([left_l, gap, right_l])

    fixed_m, adaptive_m = fixed_engine.metrics(), adaptive_engine.metrics()
    width = top.shape[1]
    info_h = 130
    info = np.full((info_h, width, 3), (22, 22, 22), dtype=np.uint8)

    col_w = width // 2

    def metric_lines(ctrl, m):
        return [
            f"Avg wait: {m['avg_wait_sec']:.1f}s",
            f"Cleared: {m['total_cleared']}   Queued: {m['currently_queued']}",
            f"Switches: {ctrl.switch_count}   Idle: {m['total_idle_seconds']:.0f}s",
        ]

    for i, line in enumerate(metric_lines(fixed_ctrl, fixed_m)):
        cv.putText(info, line, (16, 26 + i * 24), FONT, 0.55, (220, 220, 220), 1)
    for i, line in enumerate(metric_lines(adaptive_ctrl, adaptive_m)):
        cv.putText(info, line, (col_w + 16, 26 + i * 24), FONT, 0.55, (220, 220, 220), 1)

    if fixed_m["avg_wait_sec"] > 0.01:
        pct = (fixed_m["avg_wait_sec"] - adaptive_m["avg_wait_sec"]) / fixed_m["avg_wait_sec"] * 100
        verb = "lower" if pct >= 0 else "higher"
        summary = f"Adaptive avg wait is {abs(pct):.0f}% {verb} than fixed timer (seed={seed})"
    else:
        summary = f"Collecting data... (seed={seed})"
    cv.putText(info, summary, (16, info_h - 12), FONT, 0.55, (255, 255, 255), 1)

    return np.vstack([top, info])


# Small fixed physics timestep for the Simulation tab - kept independent of
# whatever --interval/--tick-delay the REAL video pipeline is using. Bug this
# fixes: if the sim clock advanced by args.interval (real seconds-per-sample)
# like the real controller must, total simulated time available in one run
# would be capped at the shortest selected lane video's duration (as little
# as ~16s for some clips in DATA/INPUTS) - less than min_green (20s), so the
# lights could never switch at all, and Fixed vs Adaptive would look
# identical because neither ever got the chance to diverge.
SIM_DT = 0.1


class SimulationTab:
    """Owns the Fixed-vs-Adaptive theoretical comparison shown on the
    dashboard's 'Simulation' tab. Runs on its own accelerated clock (see
    SIM_DT/seconds_per_tick) so it plays out multiple light cycles within a
    normal viewing session regardless of how long the underlying footage is -
    completely decoupled from --interval and --tick-delay."""

    def __init__(self, seed, adaptive_cfg, seconds_per_tick=4.0):
        self.seed = seed
        self.seconds_per_tick = seconds_per_tick
        self.lane_rate_sums = {lane: 0.0 for lane in "NESW"}
        self.lane_rate_ticks = 0
        default_rates = {lane: 0.15 for lane in "NESW"}
        self.fixed_engine = SimulationEngine(random.Random(seed), dict(default_rates), SIM_AXIS_OF)
        self.adaptive_engine = SimulationEngine(random.Random(seed), dict(default_rates), SIM_AXIS_OF)
        self.fixed_ctrl = FixedTimerController(cycle_sec=adaptive_cfg.base_green, start_axis="A")
        self.adaptive_ctrl = AdaptiveLightController(config=adaptive_cfg, start_axis="A")
        self.fixed_state = {"active_axis": "A", "in_preemption": False}
        self.adaptive_state = {"active_axis": "A", "in_preemption": False}

    def calibrate(self, lane_totals):
        """lane_totals = [lane1, lane2, lane3, lane4] real counts this tick,
        mapped Lane1->N, Lane2->E, Lane3->S, Lane4->W so the theoretical
        panel's traffic is grounded in the real video model's own counts."""
        for i, lane in enumerate("NESW"):
            self.lane_rate_sums[lane] += lane_totals[i]
        self.lane_rate_ticks += 1
        scale = 0.04
        for lane in "NESW":
            avg_count = self.lane_rate_sums[lane] / self.lane_rate_ticks
            rate = max(0.02, avg_count * scale)
            self.fixed_engine.lane_rates[lane] = rate
            self.adaptive_engine.lane_rates[lane] = rate

    def tick(self):
        """Advance the theoretical simulation by self.seconds_per_tick
        simulated seconds via many small SIM_DT substeps - independent of the
        real dashboard's own --interval/--tick-delay."""
        substeps = max(1, round(self.seconds_per_tick / SIM_DT))
        for _ in range(substeps):
            self.fixed_state = self.fixed_ctrl.step(SIM_DT)
            count_a = len(self.adaptive_engine.cars["N"]) + len(self.adaptive_engine.cars["S"])
            count_b = len(self.adaptive_engine.cars["E"]) + len(self.adaptive_engine.cars["W"])
            self.adaptive_state = self.adaptive_ctrl.step(dt=SIM_DT, count_a=count_a, count_b=count_b)
            self.fixed_engine.step(SIM_DT, self.fixed_state["active_axis"])
            self.adaptive_engine.step(SIM_DT, self.adaptive_state["active_axis"])

    def render(self):
        return build_simulation_frame(self.fixed_engine, self.adaptive_engine, self.fixed_ctrl, self.adaptive_ctrl,
                                       self.fixed_state, self.adaptive_state, self.seed)


# ============================================================================
# `dashboard` subcommand - live OpenCV window version of `simulate`
# ============================================================================

FONT = cv.FONT_HERSHEY_SIMPLEX


def build_dashboard_frame(lane_annotated, video_names, lane_totals, axis_a_count, axis_b_count,
                           controller, state, cell_size=(480, 270), panel_h=170):
    """Compose the 2x2 lane grid + a control panel below it into one image."""
    # Count comes right after the lane number - it's the important part, and
    # the video filename (which varies a lot in length) goes last so it's
    # the part that gets truncated by make_grid()/fit_label() on a long name,
    # rather than silently cutting off the count itself.
    labels = [f"Lane {i + 1} ({lane_totals[i]}): {video_names[i]}" for i in range(4)]
    grid = make_grid(lane_annotated, labels, cell_size=cell_size)

    width = grid.shape[1]
    panel = np.full((panel_h, width, 3), (30, 30, 30), dtype=np.uint8)

    active = state["active_axis"]
    in_preempt = state["in_preemption"]

    # Opposing colors like a real traffic light: whichever axis is active is
    # green (or blue while an ambulance is being let through), and the other
    # axis is always red - not gray. The previous version left the inactive
    # circle gray, which doesn't read as "stopped" the way a real light does.
    RED, GREEN, BLUE = (0, 0, 220), (0, 200, 0), (235, 99, 37)

    def circle_color(axis):
        if active != axis:
            return RED
        return BLUE if in_preempt else GREEN

    cx_a, cx_b, cy, radius = width // 4, 3 * width // 4, 60, 38
    cv.circle(panel, (cx_a, cy), radius, circle_color("A"), cv.FILLED)
    cv.circle(panel, (cx_b, cy), radius, circle_color("B"), cv.FILLED)
    cv.putText(panel, f"A: {axis_a_count}", (cx_a - 40, cy + 6), FONT, 0.7, (255, 255, 255), 2)
    cv.putText(panel, f"B: {axis_b_count}", (cx_b - 40, cy + 6), FONT, 0.7, (255, 255, 255), 2)
    cv.putText(panel, "AXIS A (Lane1+2)", (cx_a - 85, cy + radius + 22), FONT, 0.5, (200, 200, 200), 1)
    cv.putText(panel, "AXIS B (Lane3+4)", (cx_b - 85, cy + radius + 22), FONT, 0.5, (200, 200, 200), 1)

    bar_x, bar_y, bar_w, bar_h = 20, panel_h - 30, width - 40, 16
    cv.rectangle(panel, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (90, 90, 90), 1)
    if in_preempt:
        frac = min(1.0, controller.preemption_elapsed / controller.cfg.ambulance_clearance)
        # BLUE, matching the "active axis during preemption" circle color above -
        # this used to be RED, which now means "stopped" in the opposing
        # red/green scheme and would read backwards during an active preemption.
        cv.rectangle(panel, (bar_x, bar_y), (bar_x + int(bar_w * frac), bar_y + bar_h), BLUE, cv.FILLED)
        bar_label = f"AMBULANCE CLEARANCE {controller.preemption_elapsed:.0f}/{controller.cfg.ambulance_clearance:.0f}s"
    else:
        target = state["target_green"] or controller.cfg.base_green
        frac = min(1.0, state["elapsed_green"] / target)
        cv.rectangle(panel, (bar_x, bar_y), (bar_x + int(bar_w * frac), bar_y + bar_h), (0, 200, 0), cv.FILLED)
        bar_label = f"GREEN {state['elapsed_green']:.0f}/{target:.0f}s"
    cv.putText(panel, bar_label, (bar_x, bar_y - 6), FONT, 0.5, (255, 255, 255), 1)

    event_text = {
        "switch": "LIGHT SWITCHED",
        "switch_forced": "LIGHT SWITCHED (fairness cap)",
        "ambulance_preempt_start": "AMBULANCE PREEMPTION",
        "ambulance_preempt_hold": "AMBULANCE CLEARING...",
        "ambulance_preempt_end": "RESUMING NORMAL CYCLE",
    }.get(state["event"], "")
    if event_text:
        color = (0, 0, 255) if "AMBULANCE" in event_text else (0, 255, 255)
        cv.putText(panel, event_text, (20, 25), FONT, 0.7, color, 2)

    cv.putText(panel, f"t = {state['time']:.0f}s", (width - 130, 25), FONT, 0.6, (200, 200, 200), 2)

    return np.vstack([grid, panel])


def dashboard_main(args):
    videos = select_lane_videos(args.videos, args.seed)
    video_names = [Path(v).name for v in videos]
    print("Lane assignment:")
    for i, v in enumerate(video_names, start=1):
        print(f"  Lane {i}: {v}")
    print("Axis A = Lane1+Lane2, Axis B = Lane3+Lane4\n")

    print(f"Loading model {args.model} ...")
    model = load_model(args.model)
    ambulance_detector = load_ambulance_detector(args.ambulance_model, args.ambulance_threshold, args.ambulance_min_box)

    cfg = ControllerConfig(base_green=args.base_green, min_green=args.min_green, max_green=args.max_green, k=args.k)
    controller = AdaptiveLightController(config=cfg, start_axis="A")
    streams = [iter_sample_frames(v, args.interval) for v in videos]

    # "Simulation" tab: theoretical 4-way intersection, Fixed vs Adaptive, both
    # fed the exact same seeded car-arrival sequence, spawn rates calibrated
    # live from this session's real per-lane detection counts. Runs on its own
    # accelerated clock (see SimulationTab/SIM_DT) so it plays out multiple
    # light cycles within a normal viewing session, regardless of how long
    # the selected footage is.
    sim_seed = args.seed if args.seed is not None else random.randint(0, 2**31 - 1)
    sim_tab = SimulationTab(sim_seed, cfg, seconds_per_tick=args.sim_seconds_per_tick)

    view_mode = "model"  # "model" | "sim"
    window_name = "Adaptive Traffic Dashboard"
    print("Opening dashboard window.")
    print("  'm' = Our Model tab, 's' = Simulation tab (Fixed vs Adaptive), 'q' = quit.")
    print(f"  Simulation tab seed: {sim_seed}  ({args.sim_seconds_per_tick}s simulated per displayed frame)")
    def _video_duration_sec(path):
        cap = cv.VideoCapture(path)
        fps = max(cap.get(cv.CAP_PROP_FPS), 1.0)
        n_frames = cap.get(cv.CAP_PROP_FRAME_COUNT)
        cap.release()
        return n_frames / fps

    shortest_video_sec = min(_video_duration_sec(v) for v in videos)
    if shortest_video_sec < cfg.min_green:
        print(f"  Note: your shortest selected lane video is ~{shortest_video_sec:.0f}s, which is less than "
              f"--min-green ({cfg.min_green:.0f}s) - the REAL controller (Our Model tab) may not get the chance "
              f"to switch at all in this run. Lower --min-green/--base-green/--max-green or pick longer videos "
              f"if you want to see it switch. The Simulation tab is unaffected by this (it runs on its own clock).")

    for tick in zip(*streams):
        lane_annotated, lane_totals, ambulance_flags = [], [], []
        for (sample_idx, t_sec, frame) in tick:
            counts, annotated, ambulance_flagged = detect_vehicles(model, frame, args.conf, ambulance_detector)
            lane_annotated.append(annotated)
            lane_totals.append(lane_total(counts))
            ambulance_flags.append(ambulance_flagged > 0)

        axis_a_count = lane_totals[0] + lane_totals[1]
        axis_b_count = lane_totals[2] + lane_totals[3]
        ambulance_a = ambulance_flags[0] or ambulance_flags[1]
        ambulance_b = ambulance_flags[2] or ambulance_flags[3]

        state = controller.step(dt=args.interval, count_a=axis_a_count, count_b=axis_b_count,
                                 ambulance_a=ambulance_a, ambulance_b=ambulance_b)

        sim_tab.calibrate(lane_totals)
        sim_tab.tick()

        if view_mode == "model":
            frame_out = build_dashboard_frame(lane_annotated, video_names, lane_totals,
                                               axis_a_count, axis_b_count, controller, state)
        else:
            frame_out = sim_tab.render()
        cv.imshow(window_name, frame_out)

        key = cv.waitKey(args.tick_delay) & 0xFF
        if key == ord('q'):
            print("Quit requested.")
            break
        elif key == ord('m'):
            view_mode = "model"
        elif key == ord('s'):
            view_mode = "sim"

    print("Simulation finished - close the window or press any key.")
    cv.waitKey(0)
    cv.destroyAllWindows()


# ============================================================================
# `webapp` subcommand - browser UI: "Our Model" live MJPEG stream (the same
# dashboard composite as `dashboard`, just served over HTTP instead of an
# OpenCV window) + a "Simulation" tab (static assets in webapp/) comparing a
# Fixed-timer light against the real AdaptiveLightController.
# ============================================================================

WEBAPP_DIR = Path(__file__).resolve().parent / "webapp"


def generate_mjpeg_frames(videos, video_names, model, args, ambulance_detector, cfg, boundary=b"frame"):
    """Infinite generator of multipart/x-mixed-replace JPEG chunks. Loops the
    video pool forever once exhausted so the browser tab has something to show
    indefinitely rather than the stream just ending."""
    while True:
        controller = AdaptiveLightController(config=cfg, start_axis="A")
        streams = [iter_sample_frames(v, args.interval) for v in videos]

        produced_any = False
        for tick in zip(*streams):
            produced_any = True
            lane_annotated, lane_totals, ambulance_flags = [], [], []
            for (sample_idx, t_sec, frame) in tick:
                counts, annotated, ambulance_flagged = detect_vehicles(model, frame, args.conf, ambulance_detector)
                lane_annotated.append(annotated)
                lane_totals.append(lane_total(counts))
                ambulance_flags.append(ambulance_flagged > 0)

            axis_a_count = lane_totals[0] + lane_totals[1]
            axis_b_count = lane_totals[2] + lane_totals[3]
            ambulance_a = ambulance_flags[0] or ambulance_flags[1]
            ambulance_b = ambulance_flags[2] or ambulance_flags[3]

            state = controller.step(dt=args.interval, count_a=axis_a_count, count_b=axis_b_count,
                                     ambulance_a=ambulance_a, ambulance_b=ambulance_b)

            dashboard = build_dashboard_frame(lane_annotated, video_names, lane_totals,
                                               axis_a_count, axis_b_count, controller, state)

            ok, buf = cv.imencode(".jpg", dashboard, [cv.IMWRITE_JPEG_QUALITY, 80])
            if not ok:
                continue
            yield (b"--" + boundary + b"\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n")

        if not produced_any:
            # Videos too short / bad paths - avoid a tight infinite loop with no frames.
            break


def find_latest_simulation_csv(search_dirs=("DATA/OUTPUTS/simulation", "DATA/OUTPUTS")):
    """Used to calibrate the theoretical simulation's spawn rates from real
    per-lane counts. Looks for the most recently modified light_simulation_log.csv."""
    candidates = []
    for d in search_dirs:
        candidates.extend(Path(d).glob("**/light_simulation_log.csv"))
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def compute_lane_stats(csv_path):
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if not rows:
        return None
    sums = {f"lane{i}_avg": 0.0 for i in range(1, 5)}
    for row in rows:
        for i in range(1, 5):
            sums[f"lane{i}_avg"] += float(row.get(f"lane{i}_count", 0) or 0)
    n = len(rows)
    return {k: round(v / n, 2) for k, v in sums.items()}


def build_flask_app(videos, video_names, model, args, ambulance_detector, cfg):
    from flask import Flask, Response, jsonify, send_from_directory

    app = Flask(__name__, static_folder=None)

    @app.route("/")
    def index():
        return send_from_directory(WEBAPP_DIR, "index.html")

    @app.route("/<path:filename>")
    def assets(filename):
        # Serves style.css, app.js, controllers.js, simulation.js, render.js
        return send_from_directory(WEBAPP_DIR, filename)

    @app.route("/stream.mjpg")
    def stream():
        return Response(
            generate_mjpeg_frames(videos, video_names, model, args, ambulance_detector, cfg),
            mimetype="multipart/x-mixed-replace; boundary=frame",
        )

    @app.route("/lane_stats.json")
    def lane_stats():
        csv_path = find_latest_simulation_csv()
        if csv_path is None:
            return jsonify({"available": False, "reason": "no light_simulation_log.csv found - run `simulate` first"}), 404
        stats = compute_lane_stats(csv_path)
        if stats is None:
            return jsonify({"available": False, "reason": "csv was empty"}), 404
        stats["available"] = True
        stats["source"] = str(csv_path)
        return jsonify(stats)

    return app


def webapp_main(args):
    if not WEBAPP_DIR.exists():
        raise SystemExit(f"webapp/ assets not found at {WEBAPP_DIR} - expected index.html, style.css, app.js, controllers.js, simulation.js, render.js there.")

    videos = select_lane_videos(args.videos, args.seed)
    video_names = [Path(v).name for v in videos]
    print("Lane assignment:")
    for i, v in enumerate(video_names, start=1):
        print(f"  Lane {i}: {v}")
    print("Axis A = Lane1+Lane2, Axis B = Lane3+Lane4\n")

    print(f"Loading model {args.model} ...")
    model = load_model(args.model)
    ambulance_detector = load_ambulance_detector(args.ambulance_model, args.ambulance_threshold, args.ambulance_min_box)
    cfg = ControllerConfig(base_green=args.base_green, min_green=args.min_green, max_green=args.max_green, k=args.k)

    app = build_flask_app(videos, video_names, model, args, ambulance_detector, cfg)
    print(f"\nServing at http://{args.host}:{args.port}  (Ctrl+C to stop)")
    print("  'Our Model' tab -> live MJPEG stream of this dashboard")
    print("  'Simulation' tab -> Fixed vs Adaptive theoretical comparison, calibrated from your last `simulate` run")
    app.run(host=args.host, port=args.port, threaded=True, debug=False)


# ============================================================================
# `train-ambulance` subcommand - trains the classifier ClassifierAmbulanceDetector loads
# ============================================================================

def build_ambulance_model(backbone="mobilenet_v2", num_classes=2, pretrained=True):
    """Build a torchvision backbone with a fresh classification head. Used both
    when training and when loading a saved checkpoint, so the architecture the
    checkpoint's state_dict expects always matches what gets constructed."""
    import torch.nn as nn
    from torchvision import models

    if backbone == "mobilenet_v2":
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        net = models.mobilenet_v2(weights=weights)
        net.classifier[1] = nn.Linear(net.classifier[1].in_features, num_classes)
    elif backbone == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        net = models.resnet18(weights=weights)
        net.fc = nn.Linear(net.fc.in_features, num_classes)
    else:
        raise ValueError(f"Unknown backbone: {backbone!r} (use mobilenet_v2 or resnet18)")
    return net


def train_ambulance_main(args):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, random_split
    from torchvision import datasets, transforms

    data_dir = Path(args.data_dir)
    if not (data_dir / "ambulance").is_dir() or not (data_dir / "noambulance").is_dir():
        found = sorted(p.name for p in data_dir.iterdir()) if data_dir.is_dir() else []
        raise SystemExit(
            f"Expected {data_dir}/ambulance/ and {data_dir}/noambulance/ subfolders (ImageFolder format).\n"
            f"Found in {data_dir}: {found or 'nothing - does the path exist?'}"
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    # Letterbox (aspect-preserving) resize, not a stretch-to-square Resize -
    # must match ClassifierAmbulanceDetector's inference transform exactly,
    # since detection-box crops are rarely square and inference-time
    # stretching distortion was a real source of false positives.
    resize = transforms.Lambda(lambda img: letterbox_resize(img, args.img_size))
    train_transform = transforms.Compose([
        resize,
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        normalize,
    ])
    val_transform = transforms.Compose([
        resize,
        transforms.ToTensor(),
        normalize,
    ])

    full_dataset = datasets.ImageFolder(str(data_dir), transform=train_transform)
    print(f"Found {len(full_dataset)} images, classes: {full_dataset.class_to_idx}")
    if "ambulance" not in full_dataset.class_to_idx:
        raise SystemExit(f"Expected a class named exactly 'ambulance', got: {list(full_dataset.class_to_idx)}")

    val_size = max(1, int(len(full_dataset) * args.val_split))
    train_size = len(full_dataset) - val_size
    split_seed = args.seed if args.seed is not None else 0
    train_ds, val_ds = random_split(full_dataset, [train_size, val_size],
                                     generator=torch.Generator().manual_seed(split_seed))
    # Re-scan with the non-augmented transform for validation. ImageFolder's
    # file listing is deterministic (sorted), so this lines up with the same
    # indices random_split picked above - a standard way to give train/val
    # different transforms from one ImageFolder.
    val_ds.dataset = datasets.ImageFolder(str(data_dir), transform=val_transform)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = build_ambulance_model(args.backbone, num_classes=2, pretrained=True)

    if not args.unfreeze_backbone:
        for name, param in model.named_parameters():
            if "classifier" not in name and "fc" not in name:
                param.requires_grad = False
        print("Backbone frozen - only training the new classification head (use --unfreeze-backbone to fine-tune everything).")

    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)

    best_val_acc = 0.0
    best_state = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss, running_correct, seen = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            running_correct += (outputs.argmax(1) == labels).sum().item()
            seen += images.size(0)

        train_loss = running_loss / seen
        train_acc = running_correct / seen

        model.eval()
        val_correct, val_seen = 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                val_correct += (outputs.argmax(1) == labels).sum().item()
                val_seen += images.size(0)
        val_acc = val_correct / val_seen if val_seen else 0.0

        print(f"Epoch {epoch}/{args.epochs}  train_loss={train_loss:.4f}  train_acc={train_acc:.3f}  val_acc={val_acc:.3f}")

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    ckpt = {
        "state_dict": model.state_dict(),
        "backbone": args.backbone,
        "class_to_idx": full_dataset.class_to_idx,
        "img_size": args.img_size,
        "val_acc": best_val_acc,
    }
    out_path = Path(args.out)
    torch.save(ckpt, out_path)
    print(f"\nBest val accuracy: {best_val_acc:.3f}")
    print(f"Saved classifier -> {out_path}")
    print(f"Use it with: --ambulance-model {out_path}")


# ============================================================================
# `harvest-negatives` subcommand - pulls hard negatives (real trucks/buses
# from your own footage) into DATA/ambulance_dataset/noambulance/
# ============================================================================

def harvest_negatives_main(args):
    """Fixes the classic 'model learned boxy+white=ambulance' shortcut: if
    the noambulance folder is mostly ordinary sedans, the model never had to
    learn what actually distinguishes an ambulance from a white van or bus.
    This crops real trucks/buses (optionally cars) your own YOLO model
    already detects in your footage and drops them in as new negatives, so
    a retrain sees exactly the vehicles it's currently confusing."""
    videos = args.videos or sorted(glob.glob("DATA/INPUTS/*.mp4"))
    if not videos:
        raise SystemExit("No videos found in DATA/INPUTS and no --videos given.")

    print(f"Loading model {args.model} ...")
    model = load_model(args.model)

    target_classes = set(args.classes)
    class_ids = {cid: name for cid, name in model.names.items() if name in target_classes}
    if not class_ids:
        raise SystemExit(f"None of {args.classes} are valid vehicle classes ({VEHICLE_CLASSES}).")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    total_saved = 0
    for video in videos:
        stem = Path(video).stem
        saved_for_video = 0
        for sample_idx, t_sec, frame in iter_sample_frames(video, args.interval):
            if saved_for_video >= args.max_per_video:
                break
            results = model(frame, verbose=False)[0]
            boxes = results.boxes
            if boxes is None or len(boxes) == 0:
                continue

            xyxy = boxes.xyxy.cpu().numpy()
            cls_ids = boxes.cls.cpu().numpy().astype(int)
            confs = boxes.conf.cpu().numpy()

            for box, cls_id, conf in zip(xyxy, cls_ids, confs):
                if saved_for_video >= args.max_per_video:
                    break
                if conf < args.conf or cls_id not in class_ids:
                    continue
                x1, y1, x2, y2 = (int(v) for v in box)
                if (x2 - x1) < args.min_box or (y2 - y1) < args.min_box:
                    continue
                crop = crop_box(frame, box)
                if crop.size == 0:
                    continue

                name = class_ids[cls_id]
                fname = f"harvested_{stem}_t{t_sec:.0f}s_{name}_{saved_for_video:03d}.jpg"
                cv.imwrite(str(out_dir / fname), crop)
                saved_for_video += 1
                total_saved += 1

        print(f"[{stem}] harvested {saved_for_video} negative crops (classes: {sorted(target_classes)})")

    print(f"\nTotal harvested: {total_saved} images -> {out_dir}")
    if total_saved == 0:
        print("Nothing harvested - try lowering --conf/--min-box or check your videos actually contain those classes.")
    else:
        print("Re-run: python adaptive_traffic.py train-ambulance")


# ============================================================================
# `selftest` subcommand - light_controller logic tests, no video/model needed
# ============================================================================

def _run_selftests():
    failures = []

    def check(name, fn):
        try:
            fn()
            print(f"  [PASS] {name}")
        except AssertionError as e:
            print(f"  [FAIL] {name}: {e}")
            failures.append(name)

    def test_holds_when_no_demand_gap():
        ctrl = AdaptiveLightController(start_axis="A")
        r = ctrl.step(dt=5, count_a=5, count_b=5)
        assert r["event"] == "hold"
        assert r["target_green"] == 30.0

    def test_proportional_target_scales_with_diff():
        ctrl = AdaptiveLightController(start_axis="A")
        ctrl.step(dt=5, count_a=10, count_b=0)
        r = ctrl.step(dt=5, count_a=10, count_b=0)
        assert r["target_green"] == 60.0, r["target_green"]

    def test_target_green_clamped_to_max():
        ctrl = AdaptiveLightController(start_axis="A")
        ctrl.step(dt=5, count_a=100, count_b=0)
        r = ctrl.step(dt=5, count_a=100, count_b=0)
        assert r["target_green"] == 75.0, r["target_green"]

    def test_target_green_clamped_to_min():
        ctrl = AdaptiveLightController(start_axis="A")
        ctrl.step(dt=5, count_a=0, count_b=100)
        r = ctrl.step(dt=5, count_a=0, count_b=100)
        assert r["target_green"] == 20.0, r["target_green"]

    def test_switch_requires_persistence_not_single_sample():
        # k=0 isolates persistence-gating from the proportional-timing math;
        # base_green=min_green=1 so "ready" is true almost immediately, so
        # only the persistence requirement is under test here.
        cfg = ControllerConfig(base_green=1, min_green=1, max_green=50, k=0, switch_persistence_sec=2.0)
        ctrl = AdaptiveLightController(config=cfg, start_axis="A")
        ctrl.step(dt=1, count_a=5, count_b=5)
        r1 = ctrl.step(dt=1, count_a=5, count_b=20)  # other leads for only 1 real second so far
        assert r1["event"] == "hold", r1
        r2 = ctrl.step(dt=1, count_a=20, count_b=5)  # flips back - streak resets, still no switch
        assert r2["event"] == "hold", r2

    def test_switch_happens_after_persistent_lead():
        cfg = ControllerConfig(base_green=1, min_green=1, max_green=50, k=0, switch_persistence_sec=2.0)
        ctrl = AdaptiveLightController(config=cfg, start_axis="A")
        ctrl.step(dt=1, count_a=5, count_b=5)
        ctrl.step(dt=1, count_a=5, count_b=20)   # other leads, 1 real second of evidence
        r = ctrl.step(dt=1, count_a=5, count_b=20)  # other leads again - 2 real seconds -> switch
        assert r["event"] == "switch", r
        assert r["active_axis"] == "B"
        assert r["elapsed_green"] == 0.0

    def test_forced_switch_at_max_green_even_without_lead():
        cfg = ControllerConfig(base_green=10, min_green=5, max_green=20, switch_persistence_sec=999999)
        ctrl = AdaptiveLightController(config=cfg, start_axis="A")
        r = None
        for _ in range(4):
            r = ctrl.step(dt=5, count_a=10, count_b=1)
        assert r["event"] == "switch_forced", r
        assert r["active_axis"] == "B"

    def test_single_ambulance_frame_is_ignored():
        cfg = ControllerConfig(ambulance_persistence_sec=2.0)
        ctrl = AdaptiveLightController(config=cfg, start_axis="A")
        r = ctrl.step(dt=1, count_a=5, count_b=5, ambulance_b=True)  # 1 real second, not enough
        assert not r["in_preemption"], r
        r = ctrl.step(dt=1, count_a=5, count_b=5, ambulance_b=False)  # false positive clears
        assert not r["in_preemption"], r

    def test_ambulance_preemption_pauses_and_resumes():
        cfg = ControllerConfig(base_green=30, min_green=20, max_green=75, ambulance_persistence_sec=2.0, ambulance_clearance=10)
        ctrl = AdaptiveLightController(config=cfg, start_axis="A")
        ctrl.step(dt=1, count_a=5, count_b=5)
        r = ctrl.step(dt=1, count_a=5, count_b=5)
        assert r["elapsed_green"] == 2.0

        ctrl.step(dt=1, count_a=5, count_b=5, ambulance_b=True)   # 1 real second, still normal mode
        r = ctrl.step(dt=1, count_a=5, count_b=5, ambulance_b=True)  # 2 real seconds -> preempt
        assert r["event"] == "ambulance_preempt_start", r
        assert r["active_axis"] == "B"
        frozen_elapsed = r["elapsed_green"]
        assert frozen_elapsed == 3.0, frozen_elapsed  # frozen at the value from the last normal-mode tick

        r = ctrl.step(dt=5, count_a=5, count_b=5)  # 5s into the 10s clearance window
        assert r["event"] == "ambulance_preempt_hold"
        assert r["elapsed_green"] == frozen_elapsed

        r = ctrl.step(dt=5, count_a=5, count_b=5)  # 10s clearance elapsed -> resume A
        assert r["event"] == "ambulance_preempt_end", r
        assert r["active_axis"] == "A"
        assert r["elapsed_green"] == frozen_elapsed

    check("holds_when_no_demand_gap", test_holds_when_no_demand_gap)
    check("proportional_target_scales_with_diff", test_proportional_target_scales_with_diff)
    check("target_green_clamped_to_max", test_target_green_clamped_to_max)
    check("target_green_clamped_to_min", test_target_green_clamped_to_min)
    check("switch_requires_persistence_not_single_sample", test_switch_requires_persistence_not_single_sample)
    check("switch_happens_after_persistent_lead", test_switch_happens_after_persistent_lead)
    check("forced_switch_at_max_green_even_without_lead", test_forced_switch_at_max_green_even_without_lead)
    check("single_ambulance_frame_is_ignored", test_single_ambulance_frame_is_ignored)
    check("ambulance_preemption_pauses_and_resumes", test_ambulance_preemption_pauses_and_resumes)

    print()
    if failures:
        print(f"{len(failures)} test(s) FAILED: {', '.join(failures)}")
        raise SystemExit(1)
    print("All light-controller tests passed.")


# ============================================================================
# CLI
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Adaptive traffic light pipeline: sample, intersection, simulate, selftest.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_sample = sub.add_parser("sample", help="Sample frames every N seconds and count vehicles.")
    p_sample.add_argument("--video", type=str, default=None)
    p_sample.add_argument("--interval", type=float, default=0.2)
    p_sample.add_argument("--model", type=str, default="yolo11x.pt")
    p_sample.add_argument("--conf", type=float, default=0.35)
    p_sample.add_argument("--ambulance-model", type=str, default=None, help="Path to a trained ambulance classifier (see `train-ambulance`). Defaults to the color heuristic.")
    p_sample.add_argument("--ambulance-threshold", type=float, default=0.8, help="Raise this (e.g. 0.8-0.9) if the classifier flags too many false positives.")
    p_sample.add_argument("--ambulance-min-box", type=int, default=32, help="Skip ambulance classification on boxes smaller than this many pixels wide/tall.")
    p_sample.add_argument("--out", type=str, default="DATA/OUTPUTS")
    p_sample.set_defaults(func=sample_main)

    p_inter = sub.add_parser("intersection", help="Pick 4 random frames (intersection stand-in) and count vehicles.")
    p_inter.add_argument("--videos", nargs=4, default=None)
    p_inter.add_argument("--model", type=str, default="yolo11x.pt")
    p_inter.add_argument("--conf", type=float, default=0.35)
    p_inter.add_argument("--seed", type=int, default=None)
    p_inter.add_argument("--ambulance-model", type=str, default=None, help="Path to a trained ambulance classifier (see `train-ambulance`). Defaults to the color heuristic.")
    p_inter.add_argument("--ambulance-threshold", type=float, default=0.8, help="Raise this (e.g. 0.8-0.9) if the classifier flags too many false positives.")
    p_inter.add_argument("--ambulance-min-box", type=int, default=32, help="Skip ambulance classification on boxes smaller than this many pixels wide/tall.")
    p_inter.add_argument("--out", type=str, default="DATA/OUTPUTS/intersection")
    p_inter.set_defaults(func=intersection_main)

    p_sim = sub.add_parser("simulate", help="Run the adaptive red/green controller against 4 videos.")
    p_sim.add_argument("--videos", nargs=4, default=None)
    p_sim.add_argument("--model", type=str, default="yolo11x.pt")
    p_sim.add_argument("--conf", type=float, default=0.35)
    p_sim.add_argument("--interval", type=float, default=0.2)
    p_sim.add_argument("--seed", type=int, default=None, help="Reproducible pick of 4 lane videos when more than 4 are available.")
    p_sim.add_argument("--ambulance-model", type=str, default=None, help="Path to a trained ambulance classifier (see `train-ambulance`). Defaults to the color heuristic.")
    p_sim.add_argument("--ambulance-threshold", type=float, default=0.8, help="Raise this (e.g. 0.8-0.9) if the classifier flags too many false positives.")
    p_sim.add_argument("--ambulance-min-box", type=int, default=32, help="Skip ambulance classification on boxes smaller than this many pixels wide/tall.")
    p_sim.add_argument("--out", type=str, default="DATA/OUTPUTS/simulation")
    p_sim.add_argument("--plot", action="store_true")
    p_sim.add_argument("--base-green", type=float, default=30.0)
    p_sim.add_argument("--min-green", type=float, default=20.0)
    p_sim.add_argument("--max-green", type=float, default=75.0)
    p_sim.add_argument("--k", type=float, default=3.0)
    p_sim.set_defaults(func=simulate_main)

    p_dash = sub.add_parser("dashboard", help="Live OpenCV window version of simulate: 4 lane feeds + light control panel.")
    p_dash.add_argument("--videos", nargs=4, default=None)
    p_dash.add_argument("--model", type=str, default="yolo11x.pt")
    p_dash.add_argument("--conf", type=float, default=0.35)
    p_dash.add_argument("--interval", type=float, default=0.2)
    p_dash.add_argument("--seed", type=int, default=None, help="Reproducible pick of 4 lane videos when more than 4 are available.")
    p_dash.add_argument("--ambulance-model", type=str, default=None, help="Path to a trained ambulance classifier (see `train-ambulance`). Defaults to the color heuristic.")
    p_dash.add_argument("--ambulance-threshold", type=float, default=0.8, help="Raise this (e.g. 0.8-0.9) if the classifier flags too many false positives.")
    p_dash.add_argument("--ambulance-min-box", type=int, default=32, help="Skip ambulance classification on boxes smaller than this many pixels wide/tall.")
    p_dash.add_argument("--tick-delay", type=int, default=1500, help="Milliseconds each tick stays on screen (default 1500).")
    p_dash.add_argument("--base-green", type=float, default=10.0, help="Lower than `simulate`'s default (30s) - most of DATA/INPUTS is under a minute long, so a 30-75s realistic cycle would rarely get the chance to switch even once. Raise this if you're using longer footage.")
    p_dash.add_argument("--min-green", type=float, default=6.0)
    p_dash.add_argument("--max-green", type=float, default=25.0)
    p_dash.add_argument("--k", type=float, default=3.0)
    p_dash.add_argument("--sim-seconds-per-tick", type=float, default=4.0, help="Simulated seconds the 'Simulation' tab advances per displayed frame. Decoupled from --interval on purpose, so Fixed-vs-Adaptive plays out multiple light cycles regardless of video length.")
    p_dash.set_defaults(func=dashboard_main)

    p_webapp = sub.add_parser("webapp", help="Browser UI: 'Our Model' live stream (same dashboard, served over HTTP) + 'Simulation' tab (Fixed vs Adaptive comparison).")
    p_webapp.add_argument("--videos", nargs=4, default=None)
    p_webapp.add_argument("--model", type=str, default="yolo11x.pt")
    p_webapp.add_argument("--conf", type=float, default=0.35)
    p_webapp.add_argument("--interval", type=float, default=0.2)
    p_webapp.add_argument("--seed", type=int, default=None, help="Reproducible pick of 4 lane videos when more than 4 are available.")
    p_webapp.add_argument("--ambulance-model", type=str, default=None, help="Path to a trained ambulance classifier (see `train-ambulance`). Defaults to the color heuristic.")
    p_webapp.add_argument("--ambulance-threshold", type=float, default=0.8, help="Raise this (e.g. 0.8-0.9) if the classifier flags too many false positives.")
    p_webapp.add_argument("--ambulance-min-box", type=int, default=32, help="Skip ambulance classification on boxes smaller than this many pixels wide/tall.")
    p_webapp.add_argument("--base-green", type=float, default=10.0, help="Lower than `simulate`'s default (30s) - see the same note on `dashboard --base-green`.")
    p_webapp.add_argument("--min-green", type=float, default=6.0)
    p_webapp.add_argument("--max-green", type=float, default=25.0)
    p_webapp.add_argument("--k", type=float, default=3.0)
    p_webapp.add_argument("--host", type=str, default="127.0.0.1")
    p_webapp.add_argument("--port", type=int, default=5000)
    p_webapp.set_defaults(func=webapp_main)

    p_train = sub.add_parser("train-ambulance", help="Train the ambulance/not-ambulance classifier used by --ambulance-model.")
    p_train.add_argument("--data-dir", type=str, default="DATA/ambulance_dataset", help="Folder containing ambulance/ and noambulance/ subfolders.")
    p_train.add_argument("--out", type=str, default="ambulance_classifier.pt")
    p_train.add_argument("--backbone", type=str, default="mobilenet_v2", choices=["mobilenet_v2", "resnet18"])
    p_train.add_argument("--epochs", type=int, default=8)
    p_train.add_argument("--batch-size", type=int, default=32)
    p_train.add_argument("--lr", type=float, default=1e-3)
    p_train.add_argument("--img-size", type=int, default=224)
    p_train.add_argument("--val-split", type=float, default=0.15)
    p_train.add_argument("--seed", type=int, default=None, help="Seed for the train/val split.")
    p_train.add_argument("--unfreeze-backbone", action="store_true", help="Fine-tune the whole network instead of just the classification head (slower, needs more data to avoid overfitting).")
    p_train.set_defaults(func=train_ambulance_main)

    p_harvest = sub.add_parser("harvest-negatives", help="Crop real trucks/buses from your footage into DATA/ambulance_dataset/noambulance/ as hard negatives.")
    p_harvest.add_argument("--videos", nargs="+", default=None, help="Videos to harvest from. Default: all videos in DATA/INPUTS.")
    p_harvest.add_argument("--model", type=str, default="yolo11x.pt")
    p_harvest.add_argument("--classes", nargs="+", default=["truck", "bus"], choices=list(VEHICLE_CLASSES), help="Which vehicle classes to harvest as negatives (default: truck bus - the classes most often confused with ambulances).")
    p_harvest.add_argument("--conf", type=float, default=0.35)
    p_harvest.add_argument("--interval", type=float, default=1.0, help="Seconds between sampled frames to harvest from.")
    p_harvest.add_argument("--max-per-video", type=int, default=200, help="Cap on crops harvested per video, to avoid flooding the dataset with near-duplicate frames.")
    p_harvest.add_argument("--min-box", type=int, default=32, help="Skip crops smaller than this many pixels wide/tall.")
    p_harvest.add_argument("--out", type=str, default="DATA/ambulance_dataset/noambulance")
    p_harvest.set_defaults(func=harvest_negatives_main)

    p_test = sub.add_parser("selftest", help="Run the light-controller unit tests (no video/model needed).")
    p_test.set_defaults(func=lambda args: _run_selftests())

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
