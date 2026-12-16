"""Tracklet-level player Re-ID with multi-segment kit support and strict lookalike/crossing rejection.

Upgrades over v1:
  1. Multi-segment kit/bib change support (``KitSegment``): handles amateur sessions where a player
     puts on/removes a bib or swaps kits mid-recording while reusing a single Pass-1 tracklet cache.
  2. Tighter Person Re-ID against lookalikes & crossings:
     - Checks BOTH torso AND shorts/legs luminance (rejects white-shorts / wrong-bottoms immediately).
     - Compares against per-prototype closest negative (never blurs 15 unrelated negative players into
       a single diluted centroid, which previously let lookalikes beat the averaged negative!).
     - Explicit ``"Not me"`` clicks act as hard negative prototypes with a direct DINOv2 veto.
     - Per-frame occlusion/crossing filter prevents crossing teammates (e.g. neon bibs stepping in
       front of the target) from triggering false involvement windows.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import lap
import numpy as np
import torch
from torchvision import transforms

ZONE_NAMES = ("head", "torso", "shorts", "footwear")
ZONE_BOUNDS: tuple[tuple[float, float], ...] = (
    (0.03, 0.19),  # head / hair / skin
    (0.19, 0.50),  # shirt / bib
    (0.50, 0.78),  # shorts / legs
    (0.78, 0.98),  # socks / boots
)
DINO_PART_ROWS: tuple[tuple[int, int], ...] = (
    (0, 3),    # head
    (3, 8),    # torso
    (8, 13),   # shorts / legs
    (13, 16),  # socks / boots
)


@dataclass
class PersonBox:
    x1: int
    y1: int
    x2: int
    y2: int
    conf: float

    @property
    def w(self) -> int:
        return max(1, self.x2 - self.x1)

    @property
    def h(self) -> int:
        return max(1, self.y2 - self.y1)

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2.0

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2.0


@dataclass
class KitSegment:
    """Time-bounded player appearance definition supporting mid-match kit or bib swaps."""

    segment_id: str
    start_sec: float
    end_sec: float
    positive_clicks: list[tuple[float, tuple[int, int, int, int]]]
    negative_clicks: list[tuple[float, tuple[int, int, int, int]]] = field(default_factory=list)


def box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(area_a + area_b - inter)


def extract_zone_colors(bgr_crop: np.ndarray) -> np.ndarray:
    """Compute 4 separate L2-normalized grass-masked HSV+LAB vectors: shape ``(4, 28)``."""
    h, w = bgr_crop.shape[:2]
    if h < 16 or w < 8:
        return np.zeros((4, 28), dtype=np.float32)

    x0 = int(w * 0.20)
    x1 = max(x0 + 2, int(w * 0.80))
    inner = bgr_crop[:, x0:x1]
    hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(inner, cv2.COLOR_BGR2LAB)

    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    is_turf = (h_ch >= 42) & (h_ch <= 98) & (s_ch >= 22) & (s_ch <= 155) & (v_ch >= 40) & (v_ch <= 190)
    fg_mask = (~is_turf).astype(np.uint8) * 255

    out = np.zeros((4, 28), dtype=np.float32)
    for zi, (y_a, y_b) in enumerate(ZONE_BOUNDS):
        ya, yb = int(h * y_a), max(int(h * y_a) + 1, int(h * y_b))
        z_hsv = hsv[ya:yb]
        z_lab = lab[ya:yb]
        z_mask = fg_mask[ya:yb]
        mask_arg = z_mask if int(np.count_nonzero(z_mask)) >= 10 else None

        h_hue = cv2.calcHist([z_hsv], [0], mask_arg, [12], [0, 180]).flatten()
        h_sat = cv2.calcHist([z_hsv], [1], mask_arg, [6], [0, 256]).flatten()
        h_val = cv2.calcHist([z_hsv], [2], mask_arg, [6], [0, 256]).flatten()
        mean_lab, _ = cv2.meanStdDev(z_lab, mask=mask_arg)
        lab_stats = (mean_lab.flatten() / 255.0).astype(np.float32)

        sat_pixels = z_hsv[:, :, 1][mask_arg > 0] if mask_arg is not None else z_hsv[:, :, 1].ravel()
        neon_frac = float(np.mean(sat_pixels > 95)) if sat_pixels.size > 0 else 0.0

        vec = np.concatenate(
            [h_hue * 1.4, h_sat * 1.4, h_val * 1.0, lab_stats * 0.5, np.array([neon_frac * 2.0], dtype=np.float32)]
        ).astype(np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-6:
            vec /= norm
        out[zi] = vec

    return out


def _strip_median_luma(bgr_crop: np.ndarray, y_start: float, y_end: float) -> float:
    """Median grayscale luminance (0-255) of the inner 40% of a vertical body strip."""
    h, w = bgr_crop.shape[:2]
    if h < 16 or w < 8:
        return 128.0
    ya, yb = int(h * y_start), max(int(h * y_start) + 2, int(h * y_end))
    xa, xb = int(w * 0.30), max(int(w * 0.30) + 2, int(w * 0.70))
    gray = cv2.cvtColor(bgr_crop[ya:yb, xa:xb], cv2.COLOR_BGR2GRAY)
    return float(np.median(gray))


def _head_median_luma(bgr_crop: np.ndarray) -> float:
    return _strip_median_luma(bgr_crop, 0.03, 0.18)


def _torso_median_luma(bgr_crop: np.ndarray) -> float:
    return _strip_median_luma(bgr_crop, 0.22, 0.48)


def _shorts_median_luma(bgr_crop: np.ndarray) -> float:
    return _strip_median_luma(bgr_crop, 0.52, 0.74)


class DinoV2ReIDEncoder:
    """Spatial part-pooled DINOv2-Small (ViT-S/14) encoder for fine-grained player Re-ID."""

    def __init__(self, device: str = "mps") -> None:
        self.device = torch.device(device if (device == "mps" and torch.backends.mps.is_available()) else "cpu")
        # Prefer the local Torch Hub cache when already downloaded so Stage 1 runs 100% offline.
        hub_dir = Path(torch.hub.get_dir()) / "facebookresearch_dinov2_main"
        if hub_dir.is_dir():
            self.model = torch.hub.load(str(hub_dir), "dinov2_vits14", source="local", verbose=False)
        else:
            self.model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False)
        self.model.eval().to(self.device)
        self.tf = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Resize((224, 112), antialias=True),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    @torch.no_grad()
    def encode_parts(self, bgr_crops: list[np.ndarray], batch_size: int = 32) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(cls_vecs (N, 384), part_vecs (N, 4, 384))``, all L2-normalized."""
        if not bgr_crops:
            return np.zeros((0, 384), dtype=np.float32), np.zeros((0, 4, 384), dtype=np.float32)

        cls_list: list[np.ndarray] = []
        parts_list: list[np.ndarray] = []

        for start in range(0, len(bgr_crops), batch_size):
            chunk = bgr_crops[start : start + batch_size]
            tensors = [self.tf(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)) for c in chunk]
            batch = torch.stack(tensors, dim=0).to(self.device)

            out = self.model.forward_features(batch)
            cls_tok = out["x_norm_clstoken"].cpu().numpy().astype(np.float32)
            cls_tok /= np.maximum(np.linalg.norm(cls_tok, axis=1, keepdims=True), 1e-6)
            cls_list.append(cls_tok)

            patch_grid = out["x_norm_patchtokens"].reshape(len(chunk), 16, 8, 384)[:, :, 1:7, :]
            b_parts = np.zeros((len(chunk), 4, 384), dtype=np.float32)
            for pi, (r0, r1) in enumerate(DINO_PART_ROWS):
                pooled = patch_grid[:, r0:r1, :, :].mean(dim=(1, 2)).cpu().numpy().astype(np.float32)
                pooled /= np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-6)
                b_parts[:, pi, :] = pooled
            parts_list.append(b_parts)

        return np.concatenate(cls_list, axis=0), np.concatenate(parts_list, axis=0)


@dataclass
class EnrolledTarget:
    pos_cls: np.ndarray          # (P, 384)
    pos_parts: np.ndarray        # (P, 4, 384)
    pos_zones: np.ndarray        # (P, 4, 28)
    pos_head_luma: float
    pos_torso_luma: float
    pos_shorts_luma: float
    neg_cls: np.ndarray          # (M, 384)
    neg_parts: np.ndarray        # (M, 4, 384)
    neg_zones: np.ndarray        # (M, 4, 28)
    part_weights: np.ndarray     # (4,) summing to 1.0
    lookalike_indices: list[int]
    explicit_neg_indices: list[int]


def _l2_mean(vecs: np.ndarray) -> np.ndarray:
    m = vecs.mean(axis=0)
    n = float(np.linalg.norm(m))
    return m / n if n > 1e-6 else m


def build_enrolled_target(
    pos_crops: list[np.ndarray],
    neg_crops: list[np.ndarray],
    encoder: DinoV2ReIDEncoder,
    explicit_neg_crops: list[np.ndarray] | None = None,
) -> EnrolledTarget:
    """Enroll target + auto-mined negatives + explicit 'Not me' lookalike prototypes."""
    pos_cls, pos_parts = encoder.encode_parts(pos_crops)
    pos_zones = np.stack([extract_zone_colors(c) for c in pos_crops], axis=0)

    all_neg_crops = list(neg_crops)
    explicit_start = len(all_neg_crops)
    if explicit_neg_crops:
        all_neg_crops.extend(explicit_neg_crops)

    if all_neg_crops:
        neg_cls, neg_parts = encoder.encode_parts(all_neg_crops)
        neg_zones = np.stack([extract_zone_colors(c) for c in all_neg_crops], axis=0)
    else:
        neg_cls = np.zeros((0, 384), dtype=np.float32)
        neg_parts = np.zeros((0, 4, 384), dtype=np.float32)
        neg_zones = np.zeros((0, 4, 28), dtype=np.float32)

    explicit_neg_indices = list(range(explicit_start, len(all_neg_crops)))
    lookalike_indices: list[int] = []
    if len(neg_zones) > 0:
        pos_torso_mean = _l2_mean(pos_zones[:, 1, :])
        pos_shorts_mean = _l2_mean(pos_zones[:, 2, :])
        torso_sims = neg_zones[:, 1, :] @ pos_torso_mean
        shorts_sims = neg_zones[:, 2, :] @ pos_shorts_mean
        lookalike_indices = [
            i
            for i in range(len(neg_zones))
            if i >= explicit_start or (float(torso_sims[i]) >= 0.78 and float(shorts_sims[i]) >= 0.72)
        ]

    if lookalike_indices:
        la_parts = neg_parts[lookalike_indices]
        la_zones = neg_zones[lookalike_indices]
        sep = np.zeros(4, dtype=np.float32)
        for z in range(4):
            pos_pz = _l2_mean(pos_parts[:, z, :])
            pos_cz = _l2_mean(pos_zones[:, z, :])
            d_sim = float((la_parts[:, z, :] @ pos_pz).mean())
            c_sim = float((la_zones[:, z, :] @ pos_cz).mean())
            sep[z] = max(0.08, 1.0 - (0.6 * d_sim + 0.4 * c_sim))
        sep *= np.array([1.4, 0.50, 0.95, 1.55], dtype=np.float32)
        part_weights = sep / float(sep.sum())
    else:
        part_weights = np.array([0.20, 0.35, 0.25, 0.20], dtype=np.float32)

    return EnrolledTarget(
        pos_cls=pos_cls,
        pos_parts=pos_parts,
        pos_zones=pos_zones,
        pos_head_luma=float(np.median([_head_median_luma(c) for c in pos_crops])),
        pos_torso_luma=float(np.median([_torso_median_luma(c) for c in pos_crops])),
        pos_shorts_luma=float(np.median([_shorts_median_luma(c) for c in pos_crops])),
        neg_cls=neg_cls,
        neg_parts=neg_parts,
        neg_zones=neg_zones,
        part_weights=part_weights,
        lookalike_indices=lookalike_indices,
        explicit_neg_indices=explicit_neg_indices,
    )


def encode_crop_jpeg(bgr_crop: np.ndarray, quality: int = 85) -> bytes:
    """Compress a 112x224 BGR crop to compact JPEG bytes (~3.5 KB vs 75 KB raw) for cache storage."""
    ok, buf = cv2.imencode(".jpg", bgr_crop, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return bgr_crop.tobytes()
    return buf.tobytes()


def decode_crop(sample_crop: np.ndarray | bytes) -> np.ndarray:
    """Decode a cached tracklet crop whether stored as JPEG bytes or legacy raw BGR ndarray."""
    if isinstance(sample_crop, (bytes, bytearray, memoryview)):
        arr = np.frombuffer(sample_crop, dtype=np.uint8)
        decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if decoded is not None:
            return decoded
    return sample_crop  # type: ignore[return-value]


@dataclass
class Tracklet:
    track_id: int
    observations: list[tuple[int, PersonBox]] = field(default_factory=list)
    samples: list[tuple[int, np.ndarray | bytes, np.ndarray]] = field(default_factory=list)
    last_frame: int = -1
    last_box: PersonBox | None = None
    ema_torso: np.ndarray | None = None


class TrackletLinker:
    """Camera-motion-compensated player tracklet linker with crossing-aware color gating."""

    def __init__(self, max_lost: int = 5, max_samples_per_track: int = 12) -> None:
        self.max_lost = max_lost
        self.max_samples_per_track = max_samples_per_track
        self.prev_gray_small: np.ndarray | None = None
        self.next_id = 1
        self.active: dict[int, Tracklet] = {}
        self.finished: list[Tracklet] = []

    def _estimate_camera_shift(self, bgr: np.ndarray) -> tuple[float, float]:
        h, w = bgr.shape[:2]
        small_w, small_h = 320, 180
        gray = cv2.cvtColor(cv2.resize(bgr, (small_w, small_h)), cv2.COLOR_BGR2GRAY)
        if self.prev_gray_small is None:
            self.prev_gray_small = gray
            return 0.0, 0.0

        pts = cv2.goodFeaturesToTrack(self.prev_gray_small, maxCorners=80, qualityLevel=0.05, minDistance=12)
        dx_full, dy_full = 0.0, 0.0
        if pts is not None and len(pts) >= 8:
            nxt, status, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray_small, gray, pts, None)
            if nxt is not None and status is not None:
                good = status.ravel() == 1
                if int(np.count_nonzero(good)) >= 6:
                    deltas = (nxt[good] - pts[good]).reshape(-1, 2)
                    dx_full = float(np.median(deltas[:, 0])) * (w / small_w)
                    dy_full = float(np.median(deltas[:, 1])) * (h / small_h)

        self.prev_gray_small = gray
        return dx_full, dy_full

    def update(self, frame_idx: int, bgr: np.ndarray, persons: list[PersonBox]) -> None:
        dx, dy = self._estimate_camera_shift(bgr)

        stale_ids = [tid for tid, tr in self.active.items() if (frame_idx - tr.last_frame) > self.max_lost]
        for tid in stale_ids:
            self.finished.append(self.active.pop(tid))

        if not persons:
            return

        det_zones: list[np.ndarray] = []
        det_crops: list[np.ndarray] = []
        det_clean: list[bool] = []
        for i, p in enumerate(persons):
            crop = bgr[p.y1 : p.y2, p.x1 : p.x2]
            det_crops.append(crop)
            det_zones.append(extract_zone_colors(crop))
            overlapped = any(
                i != j and box_iou((p.x1, p.y1, p.x2, p.y2), (q.x1, q.y1, q.x2, q.y2)) > 0.25
                for j, q in enumerate(persons)
            )
            det_clean.append(not overlapped)

        active_list = list(self.active.values())
        matched_det: set[int] = set()

        if active_list:
            n_tr = len(active_list)
            n_det = len(persons)
            cost = np.full((n_tr, n_det), 1e4, dtype=np.float64)

            for ti, tr in enumerate(active_list):
                assert tr.last_box is not None
                dt = max(1, frame_idx - tr.last_frame)
                px1 = int(round(tr.last_box.x1 + dx))
                py1 = int(round(tr.last_box.y1 + dy))
                px2 = int(round(tr.last_box.x2 + dx))
                py2 = int(round(tr.last_box.y2 + dy))
                pcx, pcy = (px1 + px2) / 2.0, (py1 + py2) / 2.0
                ph = max(1.0, float(tr.last_box.h))

                for di, p in enumerate(persons):
                    iou = box_iou((px1, py1, px2, py2), (p.x1, p.y1, p.x2, p.y2))
                    cdist_norm = math.hypot(p.cx - pcx, p.cy - pcy) / max(ph, float(p.h))
                    torso_sim = float(det_zones[di][1] @ tr.ema_torso) if tr.ema_torso is not None else 1.0

                    if cdist_norm > (0.85 * min(dt, 3)) and iou < 0.12:
                        continue
                    if torso_sim < 0.56:
                        continue

                    cost[ti, di] = (1.0 - iou) * 0.55 + min(cdist_norm, 2.0) * 0.30 + (1.0 - torso_sim) * 0.15

            _, x_assign, _ = lap.lapjv(cost, extend_cost=True, cost_limit=0.95)
            for ti, di in enumerate(x_assign):
                if di < 0:
                    continue
                tr = active_list[ti]
                p = persons[di]
                self._append_obs(tr, frame_idx, p, det_crops[di], det_zones[di], det_clean[di])
                matched_det.add(di)

        for di, p in enumerate(persons):
            if di in matched_det:
                continue
            tr = Tracklet(track_id=self.next_id)
            self.next_id += 1
            self._append_obs(tr, frame_idx, p, det_crops[di], det_zones[di], det_clean[di])
            self.active[tr.track_id] = tr

    def _append_obs(
        self,
        tr: Tracklet,
        frame_idx: int,
        p: PersonBox,
        crop: np.ndarray,
        zones: np.ndarray,
        is_clean: bool,
    ) -> None:
        tr.observations.append((frame_idx, p))
        tr.last_frame = frame_idx
        tr.last_box = p
        if tr.ema_torso is None:
            tr.ema_torso = zones[1].copy()
        else:
            blended = 0.8 * tr.ema_torso + 0.2 * zones[1]
            norm = float(np.linalg.norm(blended))
            tr.ema_torso = blended / norm if norm > 1e-6 else blended

        if is_clean and (not tr.samples or (frame_idx - tr.samples[-1][0]) >= 4):
            resized = cv2.resize(crop, (112, 224))
            encoded = encode_crop_jpeg(resized)
            if len(tr.samples) < self.max_samples_per_track:
                tr.samples.append((frame_idx, encoded, zones))
            else:
                replace_idx = len(tr.observations) % self.max_samples_per_track
                tr.samples[replace_idx] = (frame_idx, encoded, zones)

    def finalize(self) -> list[Tracklet]:
        all_tracks = self.finished + list(self.active.values())
        self.active.clear()
        self.finished.clear()
        return sorted(all_tracks, key=lambda t: t.observations[0][0] if t.observations else 0)


@dataclass
class TrackletDecision:
    track_id: int
    n_frames: int
    start_frame: int
    end_frame: int
    torso_pos: float
    part_pos: float
    lookalike_sim: float
    zone_pos: float
    zone_neg: float
    track_margin: float
    accepted: bool
    reason: str
    segment_id: str = "default"
    rep_crop: np.ndarray | None = None


def slice_tracklets_to_time_range(
    tracklets: list[Tracklet],
    timestamps: list[float],
    start_sec: float,
    end_sec: float,
) -> list[Tracklet]:
    """Return copies of tracklets clipped cleanly to ``[start_sec, end_sec]`` for multi-segment Re-ID."""
    sliced: list[Tracklet] = []
    n = len(timestamps)
    for tr in tracklets:
        obs = [
            (fidx, pbox)
            for fidx, pbox in tr.observations
            if 0 <= fidx < n and start_sec <= timestamps[fidx] <= end_sec
        ]
        if len(obs) < 3:
            continue
        samples = [
            s for s in tr.samples if 0 <= s[0] < n and start_sec <= timestamps[s[0]] <= end_sec
        ]
        if not samples:
            continue
        sliced.append(
            Tracklet(
                track_id=tr.track_id,
                observations=obs,
                samples=samples,
                last_frame=obs[-1][0],
                last_box=obs[-1][1],
                ema_torso=tr.ema_torso,
            )
        )
    return sliced


def _distinct_cooccur_overlap(a: Tracklet, b: Tracklet) -> int:
    """Count overlapping frames where ``a`` and ``b`` are clearly two separate people on the pitch.

    Prevents a duplicate YOLO detection or short tracklet split of the target himself from
    being mined into the negative lookalike gallery.
    """
    map_a = dict(a.observations)
    count = 0
    for fidx, pb in b.observations:
        pa = map_a.get(fidx)
        if pa is None:
            continue
        if box_iou((pa.x1, pa.y1, pa.x2, pa.y2), (pb.x1, pb.y1, pb.x2, pb.y2)) > 0.05:
            continue
        if abs(pa.cx - pb.cx) < 0.9 * max(pa.w, pb.w) and abs(pa.cy - pb.cy) < 0.5 * max(pa.h, pb.h):
            continue
        count += 1
    return count


def _weighted_part_sim_matrix(
    tr_parts: np.ndarray,
    gallery_parts: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Compute weighted 4-part cosine similarity of one tracklet ``(4, D)`` against ``(G, 4, D)``."""
    sims = np.zeros(len(gallery_parts), dtype=np.float32)
    for z in range(4):
        sims += float(weights[z]) * (gallery_parts[:, z, :] @ tr_parts[z])
    return sims


def score_and_select_target_tracklets(
    tracklets: list[Tracklet],
    enrolled: EnrolledTarget,
    encoder: DinoV2ReIDEncoder,
    total_frames: int,
    timestamps: list[float] | None = None,
    enroll_clicks: list[tuple[float, tuple[int, int, int, int]]] | None = None,
    segment_id: str = "default",
    not_me_clicks: list[tuple[float, tuple[int, int, int, int]]] | None = None,
    debug_stats: dict[str, object] | None = None,
) -> tuple[list[PersonBox | None], list[float], list[TrackletDecision]]:
    """Score kit-matched tracklets using strict per-prototype negative contrast and dual-strip gating.

    Key tightening improvements over v1:
      1. Dual luminance gate: checks BOTH torso AND shorts/legs brightness (eliminates white-shorts
         false positives like T#4522 immediately).
      2. Per-prototype closest-negative contrast (instead of averaging all negative players into one
         diluted centroid, which previously lowered ``la`` and let bald-head lookalikes sneak through).
      3. Direct explicit ``"Not me"`` veto: any tracklet closer to a user-marked ``"Not me"`` player
         than to the target on DINOv2 parts (or on the head+footwear identity zones) is hard-rejected.
      4. Head-part consistency guard: rejects tracklets whose head/hair/skin embedding matches a
         lookalike far better than the enrolled target (kills bald vs. dreadlocks swaps cleanly).
    """
    pos_torso_mean = _l2_mean(enrolled.pos_zones[:, 1, :])
    pos_shorts_mean = _l2_mean(enrolled.pos_zones[:, 2, :])

    # Any negative wearing a similar torso color (even with different shorts — e.g. same-team
    # neon bib teammates!) MUST stay out of `other_torsos` so teammates never blacklist the
    # target's own team bib/shirt in Stage 1.
    other_indices = [
        i
        for i in range(len(enrolled.neg_zones))
        if i not in enrolled.lookalike_indices
        and float(enrolled.neg_zones[i, 1, :] @ pos_torso_mean) < 0.72
    ]
    other_torsos = enrolled.neg_zones[other_indices, 1, :] if other_indices else np.zeros((0, 28), dtype=np.float32)

    # Pre-match user click anchors (both "This is me" and "Not me") BEFORE coarse gating so
    # clicked tracklets are never dropped by lighting shifts and feed full-tracklet prototypes.
    def _match_click_track_ids(
        clicks_list: list[tuple[float, tuple[int, int, int, int]]] | None,
    ) -> set[int]:
        matched: set[int] = set()
        if not timestamps or not clicks_list:
            return matched
        ts_arr = np.array(timestamps, dtype=np.float64)
        if len(ts_arr) == 0:
            return matched
        for click_t, click_box in clicks_list:
            nearest_f = int(np.argmin(np.abs(ts_arr - click_t)))
            if abs(float(ts_arr[nearest_f]) - click_t) > 0.35:
                continue
            best_tid: int | None = None
            best_iou = 0.40
            for tr in tracklets:
                for fidx, pbox in tr.observations:
                    if abs(fidx - nearest_f) <= 2:
                        iou = box_iou((pbox.x1, pbox.y1, pbox.x2, pbox.y2), click_box)
                        if iou > best_iou:
                            best_iou = iou
                            best_tid = tr.track_id
            if best_tid is not None:
                matched.add(best_tid)
        return matched

    anchor_track_ids = _match_click_track_ids(enroll_clicks)
    explicit_neg_track_ids = _match_click_track_ids(not_me_clicks) - anchor_track_ids

    # Stage 1: Coarse kit + torso/shorts luminance gate, then extract 4-part DINOv2 once.
    # Note: Do NOT gate on raw head-strip luminance because the top strip [0.03:0.18] includes
    # bright background walls/sky vs. dark trees, swinging by >100 luma on the exact same player.
    candidates: list[dict[str, object]] = []
    verified_target_idx: set[int] = set()
    verified_neg_idx: set[int] = set()
    funnel = {
        "total_tracklets": len(tracklets),
        "skipped_short_or_empty": 0,
        "failed_torso_sim": 0,
        "failed_shorts_sim": 0,
        "failed_torso_luma": 0,
        "failed_shorts_luma": 0,
        "failed_other_torsos": 0,
        "passed_to_dinov2": 0,
    }
    for tr in tracklets:
        if len(tr.observations) < 3 or not tr.samples:
            funnel["skipped_short_or_empty"] += 1
            continue

        sample_crops = [decode_crop(s[1]) for s in tr.samples]
        sample_zones = np.stack([s[2] for s in tr.samples], axis=0)

        # Match against the best enrolled click angle (handles sun + shade clicks cleanly).
        med_torso = float(np.median((sample_zones[:, 1, :] @ enrolled.pos_zones[:, 1, :].T).max(axis=1)))
        med_shorts = float(np.median((sample_zones[:, 2, :] @ enrolled.pos_zones[:, 2, :].T).max(axis=1)))
        med_torso_luma = float(np.median([_torso_median_luma(c) for c in sample_crops]))
        med_shorts_luma = float(np.median([_shorts_median_luma(c) for c in sample_crops]))

        is_anchor = tr.track_id in anchor_track_ids
        is_explicit_neg_track = tr.track_id in explicit_neg_track_ids
        if not is_anchor and not is_explicit_neg_track:
            if med_torso < 0.72:
                funnel["failed_torso_sim"] += 1
                continue
            if med_shorts < 0.58:
                funnel["failed_shorts_sim"] += 1
                continue
            if abs(med_torso_luma - enrolled.pos_torso_luma) > 48.0:
                funnel["failed_torso_luma"] += 1
                continue
            if abs(med_shorts_luma - enrolled.pos_shorts_luma) > 52.0:
                funnel["failed_shorts_luma"] += 1
                continue
            if len(other_torsos) > 0 and med_torso < 0.84:
                max_other_torso = float(np.median((sample_zones[:, 1, :] @ other_torsos.T).max(axis=1)))
                if max_other_torso > med_torso + 0.06:
                    funnel["failed_other_torsos"] += 1
                    continue

        funnel["passed_to_dinov2"] += 1
        _, part_vecs = encoder.encode_parts(sample_crops)
        tr_part_means = np.stack([_l2_mean(part_vecs[:, z, :]) for z in range(4)], axis=0)
        tr_zone_means = np.stack([_l2_mean(sample_zones[:, z, :]) for z in range(4)], axis=0)

        if is_anchor:
            verified_target_idx.add(len(candidates))
        elif is_explicit_neg_track:
            verified_neg_idx.add(len(candidates))

        candidates.append(
            {
                "tracklet": tr,
                "med_torso": med_torso,
                "tr_part_means": tr_part_means,
                "tr_zone_means": tr_zone_means,
                "rep_crop": sample_crops[len(sample_crops) // 2],
            }
        )

    w = enrolled.part_weights

    pos_parts_gallery: list[np.ndarray] = [enrolled.pos_parts[i] for i in range(len(enrolled.pos_parts))]
    pos_zones_gallery: list[np.ndarray] = [enrolled.pos_zones[i] for i in range(len(enrolled.pos_zones))]

    # Separate explicit "Not me" negatives (highest trust!) from auto-mined lookalikes,
    # including full Pass-1 tracklet prototypes for any "Not me" click anchors.
    explicit_la_list: list[np.ndarray] = [
        enrolled.neg_parts[i] for i in enrolled.explicit_neg_indices
    ]
    la_parts_gallery: list[np.ndarray] = (
        [enrolled.neg_parts[i] for i in enrolled.lookalike_indices] if enrolled.lookalike_indices else []
    )
    la_zones_gallery: list[np.ndarray] = (
        [enrolled.neg_zones[i] for i in enrolled.lookalike_indices] if enrolled.lookalike_indices else []
    )

    mined_la_ids: set[int] = set()
    for ni in verified_neg_idx:
        n_tr: Tracklet = candidates[ni]["tracklet"]  # type: ignore[assignment]
        mined_la_ids.add(n_tr.track_id)
        explicit_la_list.append(candidates[ni]["tr_part_means"])  # type: ignore[arg-type]
        la_parts_gallery.append(candidates[ni]["tr_part_means"])  # type: ignore[arg-type]
        la_zones_gallery.append(candidates[ni]["tr_zone_means"])  # type: ignore[arg-type]

    explicit_la_parts = (
        np.stack(explicit_la_list, axis=0)
        if explicit_la_list
        else np.zeros((0, 4, 384), dtype=np.float32)
    )
    for vi in verified_target_idx:
        v_tr: Tracklet = candidates[vi]["tracklet"]  # type: ignore[assignment]
        pos_parts_gallery.append(candidates[vi]["tr_part_means"])  # type: ignore[arg-type]
        pos_zones_gallery.append(candidates[vi]["tr_zone_means"])  # type: ignore[arg-type]
        for bj, cand_b in enumerate(candidates):
            if bj in verified_target_idx:
                continue
            other_tr: Tracklet = cand_b["tracklet"]  # type: ignore[assignment]
            if (
                len(other_tr.observations) >= 8
                and _distinct_cooccur_overlap(v_tr, other_tr) >= 5
                and other_tr.track_id not in mined_la_ids
            ):
                mined_la_ids.add(other_tr.track_id)
                la_parts_gallery.append(cand_b["tr_part_means"])  # type: ignore[arg-type]
                la_zones_gallery.append(cand_b["tr_zone_means"])  # type: ignore[arg-type]

    pos_p_arr = np.stack(pos_parts_gallery, axis=0)
    pos_z_arr = np.stack(pos_zones_gallery, axis=0)
    pos_p_mean = np.stack([_l2_mean(pos_p_arr[:, z, :]) for z in range(4)], axis=0)
    pos_z_mean = np.stack([_l2_mean(pos_z_arr[:, z, :]) for z in range(4)], axis=0)

    def _score_pass() -> tuple[list[TrackletDecision], list[tuple[int, Tracklet, TrackletDecision]]]:
        has_la = len(la_parts_gallery) > 0
        la_p_arr = np.stack(la_parts_gallery, axis=0) if has_la else np.zeros((0, 4, 384), dtype=np.float32)
        la_z_arr = np.stack(la_zones_gallery, axis=0) if has_la else np.zeros((0, 4, 28), dtype=np.float32)

        pass_decisions: list[TrackletDecision] = []
        pass_accepted: list[tuple[int, Tracklet, TrackletDecision]] = []

        for ci, cand in enumerate(candidates):
            tr: Tracklet = cand["tracklet"]  # type: ignore[assignment]
            med_torso: float = cand["med_torso"]  # type: ignore[assignment]
            tr_pm: np.ndarray = cand["tr_part_means"]  # type: ignore[assignment]
            tr_zm: np.ndarray = cand["tr_zone_means"]  # type: ignore[assignment]

            # Positive similarity blends best matching enrolled angle (0.65) with target centroid (0.35).
            pos_part_sims = _weighted_part_sim_matrix(tr_pm, pos_p_arr, w)
            pos_zone_sims = _weighted_part_sim_matrix(tr_zm, pos_z_arr, w)
            part_pos = 0.65 * float(pos_part_sims.max()) + 0.35 * float(
                sum(w[z] * float(tr_pm[z] @ pos_p_mean[z]) for z in range(4))
            )
            zone_pos = 0.65 * float(pos_zone_sims.max()) + 0.35 * float(
                sum(w[z] * float(tr_zm[z] @ pos_z_mean[z]) for z in range(4))
            )

            # Negative similarity uses the CLOSEST individual lookalike prototype (never averaged across
            # different people!).
            if has_la:
                la_part_sims = _weighted_part_sim_matrix(tr_pm, la_p_arr, w)
                la_zone_sims = _weighted_part_sim_matrix(tr_zm, la_z_arr, w)
                part_la = float(la_part_sims.max())
                zone_la = float(la_zone_sims.max())
                # Head-zone DINOv2 identity check (head/hair/skin separates bald vs. dreadlocks cleanly).
                head_pos = float((pos_p_arr[:, 0, :] @ tr_pm[0]).max())
                head_la = float((la_p_arr[:, 0, :] @ tr_pm[0]).max())
                head_margin = head_pos - head_la
            else:
                part_la, zone_la, head_margin = 0.0, 0.0, 0.1

            # Explicit "Not me" veto: if closer to a user-marked "Not me" click than to target -> reject!
            explicit_veto = False
            if len(explicit_la_parts) > 0:
                max_exp_sim = float(_weighted_part_sim_matrix(tr_pm, explicit_la_parts, w).max())
                exp_head_sim = float((explicit_la_parts[:, 0, :] @ tr_pm[0]).max())
                pos_head_sim = float((pos_p_arr[:, 0, :] @ tr_pm[0]).max())
                if max_exp_sim > float(pos_part_sims.max()) + 0.005 or (exp_head_sim > pos_head_sim + 0.03):
                    explicit_veto = True

            track_margin = 0.60 * (part_pos - part_la) + 0.40 * (zone_pos - zone_la)

            if ci in verified_target_idx:
                accepted = True
                reason = "TARGET_VERIFIED"
            elif tr.track_id in mined_la_ids:
                accepted = False
                reason = "REJECT_COOCCUR_LOOKALIKE"
            elif explicit_veto:
                accepted = False
                reason = "REJECT_EXPLICIT_NOT_ME"
            elif has_la:
                accepted = (
                    (part_pos >= 0.78)
                    and (track_margin >= 0.015)
                    and (head_margin >= -0.02)
                    and ((zone_pos - zone_la) >= -0.01)
                )
                reason = (
                    "TARGET"
                    if accepted
                    else ("REJECT_HEAD_MISMATCH" if head_margin < -0.02 else "REJECT_LOOKALIKE")
                )
            else:
                accepted = (part_pos >= 0.68) and (zone_pos >= 0.70)
                reason = "TARGET" if accepted else "REJECT_LOW_CONF"

            dec = TrackletDecision(
                track_id=tr.track_id,
                n_frames=len(tr.observations),
                start_frame=tr.observations[0][0],
                end_frame=tr.observations[-1][0],
                torso_pos=round(med_torso, 3),
                part_pos=round(part_pos, 3),
                lookalike_sim=round(part_la, 3),
                zone_pos=round(zone_pos, 3),
                zone_neg=round(zone_la, 3),
                track_margin=round(track_margin, 3),
                accepted=accepted,
                reason=reason,
                segment_id=segment_id,
                rep_crop=cand["rep_crop"],  # type: ignore[arg-type]
            )
            pass_decisions.append(dec)
            if accepted:
                pass_accepted.append((ci, tr, dec))

        return pass_decisions, pass_accepted

    # Stage 3: Single-pass scoring using verified click anchors + initial & click-co-occurring negatives.
    # Never mine negatives from unverified tracklets, as a high-scoring same-kit lookalike could
    # self-poison the negative gallery and suppress the true target.
    decisions, accepted_with_idx = _score_pass()

    print(
        f"[{segment_id}] Funnel: total={funnel['total_tracklets']} "
        f"short={funnel['skipped_short_or_empty']} torso_sim={funnel['failed_torso_sim']} "
        f"shorts_sim={funnel['failed_shorts_sim']} torso_luma={funnel['failed_torso_luma']} "
        f"shorts_luma={funnel['failed_shorts_luma']} other_kit={funnel['failed_other_torsos']} "
        f"-> dinov2={funnel['passed_to_dinov2']} -> accepted={len(accepted_with_idx)} "
        f"rejected={len(decisions) - len(accepted_with_idx)}"
    )
    print(
        f"[{segment_id}] Verified click anchors: {len(verified_target_idx)} (ids={sorted(anchor_track_ids)}) | "
        f"Lookalike prototypes: {len(la_parts_gallery)} ({len(explicit_la_parts)} explicit 'Not me' "
        f"ids={sorted(explicit_neg_track_ids)}, {len(mined_la_ids)} co-occur)"
    )

    if debug_stats is not None:
        def _dec_row(d: TrackletDecision) -> dict[str, object]:
            start_s = round(timestamps[d.start_frame], 2) if timestamps and 0 <= d.start_frame < len(timestamps) else None
            end_s = round(timestamps[d.end_frame], 2) if timestamps and 0 <= d.end_frame < len(timestamps) else None
            return {
                "track_id": d.track_id,
                "n_frames": d.n_frames,
                "start_sec": start_s,
                "end_sec": end_s,
                "torso_pos": d.torso_pos,
                "part_pos": d.part_pos,
                "lookalike_sim": d.lookalike_sim,
                "zone_pos": d.zone_pos,
                "zone_neg": d.zone_neg,
                "track_margin": d.track_margin,
                "accepted": d.accepted,
                "reason": d.reason,
            }

        reason_counts: dict[str, int] = {}
        for d in decisions:
            reason_counts[d.reason] = reason_counts.get(d.reason, 0) + 1

        acc_sorted = sorted((d for d in decisions if d.accepted), key=lambda d: -d.track_margin)
        rej_sorted = sorted((d for d in decisions if not d.accepted), key=lambda d: -d.track_margin)

        debug_stats.update(
            {
                "segment_id": segment_id,
                "funnel": {
                    **funnel,
                    "accepted": len(acc_sorted),
                    "rejected": len(rej_sorted),
                },
                "reason_counts": reason_counts,
                "enrolled": {
                    "pos_clicks_count": int(len(enrolled.pos_parts)),
                    "auto_neg_count": int(len(enrolled.neg_parts) - len(enrolled.explicit_neg_indices)),
                    "explicit_not_me_count": int(len(enrolled.explicit_neg_indices)),
                    "lookalike_count": int(len(enrolled.lookalike_indices)),
                    "pos_torso_luma": round(float(enrolled.pos_torso_luma), 1),
                    "pos_shorts_luma": round(float(enrolled.pos_shorts_luma), 1),
                    "part_weights": {
                        name: round(float(val), 3) for name, val in zip(ZONE_NAMES, enrolled.part_weights)
                    },
                },
                "verified_anchor_track_ids": sorted(anchor_track_ids),
                "explicit_neg_track_ids": sorted(explicit_neg_track_ids),
                "cooccur_mined_track_ids": sorted(mined_la_ids),
                "top_accepted": [_dec_row(d) for d in acc_sorted[:30]],
                "top_rejected": [_dec_row(d) for d in rej_sorted[:30]],
            }
        )

    accepted_tracks = [(tr, dec) for _, tr, dec in accepted_with_idx]

    target_boxes: list[PersonBox | None] = [None] * total_frames
    target_scores: list[float] = [0.0] * total_frames
    best_margin_per_frame = np.full(total_frames, -1e9, dtype=np.float32)

    for tr, dec in accepted_tracks:
        for fidx, pbox in tr.observations:
            if 0 <= fidx < total_frames and dec.track_margin > best_margin_per_frame[fidx]:
                best_margin_per_frame[fidx] = dec.track_margin
                target_boxes[fidx] = pbox
                target_scores[fidx] = dec.part_pos

    return target_boxes, target_scores, decisions


def stitch_segment_tracks(
    total_frames: int,
    segment_outputs: list[tuple[list[PersonBox | None], list[float]]],
) -> tuple[list[PersonBox | None], list[float]]:
    """Combine per-kit-segment target tracks into a single match-wide timeline."""
    merged_boxes: list[PersonBox | None] = [None] * total_frames
    merged_scores: list[float] = [0.0] * total_frames

    for seg_boxes, seg_scores in segment_outputs:
        for i in range(min(total_frames, len(seg_boxes))):
            if seg_boxes[i] is not None and seg_scores[i] >= merged_scores[i]:
                merged_boxes[i] = seg_boxes[i]
                merged_scores[i] = seg_scores[i]

    return merged_boxes, merged_scores
