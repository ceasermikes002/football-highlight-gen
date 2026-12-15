"""Tracklet-level player Re-ID using DINOv2-Small spatial part pooling, zone color, and GMC linking.

Key design choices that prevent lookalike swaps (e.g. two players in white long sleeves + black
shorts) when the target leaves the frame:
  1. Camera-motion-compensated tracklet linking eliminates 1-frame teleports across the pitch.
  2. DINOv2-Small patch tokens (16x8 grid on 224x112 crops) are pooled into 4 anatomical parts
     (head, torso, shorts/legs, socks/boots) in a single forward pass—so a shared shirt color does
     not drown out differences in skin tone, socks, boots, or logos.
  3. True lookalike hard negatives (matching BOTH shirt and shorts) automatically re-weight the
     4 anatomical parts toward the zones that actually separate target from lookalike.
  4. Tracklet-level median scoring with strict positive-vs-lookalike margin rejects lookalike
     tracklets even when the target player is completely off-screen.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import lap
import numpy as np
import torch
from torchvision import transforms

ZONE_NAMES = ("head", "torso", "shorts", "footwear")
# Vertical (y_start, y_end) fractions for each anatomical strip of a person bounding box.
ZONE_BOUNDS: tuple[tuple[float, float], ...] = (
    (0.03, 0.19),  # head / hair / skin
    (0.19, 0.50),  # shirt / bib
    (0.50, 0.78),  # shorts / legs
    (0.78, 0.98),  # socks / boots
)
# Matching row slices in the 16x8 DINOv2-Small patch grid (224x112 input, patch size 14).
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


class DinoV2ReIDEncoder:
    """Spatial part-pooled DINOv2-Small (ViT-S/14) encoder for fine-grained player Re-ID.

    Returns both global CLS embeddings ``(N, 384)`` and 4 anatomical part embeddings ``(N, 4, 384)``
    from a single forward pass on 224x112 person crops.
    """

    def __init__(self, device: str = "mps") -> None:
        self.device = torch.device(device if (device == "mps" and torch.backends.mps.is_available()) else "cpu")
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

            # Reshape 128 patch tokens -> (B, 16 rows, 8 cols, 384); use inner cols 1:7 to ignore turf edges.
            patch_grid = out["x_norm_patchtokens"].reshape(len(chunk), 16, 8, 384)[:, :, 1:7, :]
            b_parts = np.zeros((len(chunk), 4, 384), dtype=np.float32)
            for pi, (r0, r1) in enumerate(DINO_PART_ROWS):
                pooled = patch_grid[:, r0:r1, :, :].mean(dim=(1, 2)).cpu().numpy().astype(np.float32)
                pooled /= np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-6)
                b_parts[:, pi, :] = pooled
            parts_list.append(b_parts)

        return np.concatenate(cls_list, axis=0), np.concatenate(parts_list, axis=0)


def _torso_median_luma(bgr_crop: np.ndarray) -> float:
    """Median luminance (0-255) of the inner 40% of the torso strip (rejects black jackets vs white shirts)."""
    h, w = bgr_crop.shape[:2]
    if h < 16 or w < 8:
        return 128.0
    ya, yb = int(h * 0.22), max(int(h * 0.22) + 2, int(h * 0.48))
    xa, xb = int(w * 0.30), max(int(w * 0.30) + 2, int(w * 0.70))
    gray = cv2.cvtColor(bgr_crop[ya:yb, xa:xb], cv2.COLOR_BGR2GRAY)
    return float(np.median(gray))


@dataclass
class EnrolledTarget:
    pos_cls: np.ndarray        # (P, 384)
    pos_parts: np.ndarray      # (P, 4, 384)
    pos_zones: np.ndarray      # (P, 4, 28)
    pos_torso_luma: float      # median grayscale brightness of target's torso
    neg_cls: np.ndarray        # (M, 384)
    neg_parts: np.ndarray      # (M, 4, 384)
    neg_zones: np.ndarray      # (M, 4, 28)
    part_weights: np.ndarray   # (4,) summing to 1.0
    lookalike_indices: list[int]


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
    """Enroll target + auto-mined negatives + optional explicit 'Not me' lookalike clicks."""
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

    # A true lookalike matches BOTH shirt and shorts, OR was explicitly marked "Not me" by the user.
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
        # Measure per-part DINOv2 + color separation specifically against true same-kit lookalikes.
        la_parts = neg_parts[lookalike_indices]
        la_zones = neg_zones[lookalike_indices]
        sep = np.zeros(4, dtype=np.float32)
        for z in range(4):
            pos_pz = _l2_mean(pos_parts[:, z, :])
            pos_cz = _l2_mean(pos_zones[:, z, :])
            d_sim = float((la_parts[:, z, :] @ pos_pz).mean())
            c_sim = float((la_zones[:, z, :] @ pos_cz).mean())
            sep[z] = max(0.08, 1.0 - (0.6 * d_sim + 0.4 * c_sim))
        # Prioritize head/skin, legs/shorts, and footwear/socks when shirt is shared.
        sep *= np.array([1.3, 0.55, 1.0, 1.6], dtype=np.float32)
        part_weights = sep / float(sep.sum())
    else:
        part_weights = np.array([0.20, 0.35, 0.25, 0.20], dtype=np.float32)

    return EnrolledTarget(
        pos_cls=pos_cls,
        pos_parts=pos_parts,
        pos_zones=pos_zones,
        pos_torso_luma=float(np.median([_torso_median_luma(c) for c in pos_crops])),
        neg_cls=neg_cls,
        neg_parts=neg_parts,
        neg_zones=neg_zones,
        part_weights=part_weights,
        lookalike_indices=lookalike_indices,
    )


@dataclass
class Tracklet:
    track_id: int
    observations: list[tuple[int, PersonBox]] = field(default_factory=list)
    # Unoccluded cropped samples: list of (frame_idx, resized_bgr_crop_112x224, zone_colors_4x28)
    samples: list[tuple[int, np.ndarray, np.ndarray]] = field(default_factory=list)
    last_frame: int = -1
    last_box: PersonBox | None = None
    ema_torso: np.ndarray | None = None


class TrackletLinker:
    """Camera-motion-compensated player tracklet linker."""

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
                    if torso_sim < 0.52:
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
            if len(tr.samples) < self.max_samples_per_track:
                tr.samples.append((frame_idx, resized, zones))
            else:
                replace_idx = len(tr.observations) % self.max_samples_per_track
                tr.samples[replace_idx] = (frame_idx, resized, zones)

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
    rep_crop: np.ndarray | None = None


def _frame_overlap(a: Tracklet, b: Tracklet) -> int:
    frames_a = {f for f, _ in a.observations}
    frames_b = {f for f, _ in b.observations}
    return len(frames_a & frames_b)


def score_and_select_target_tracklets(
    tracklets: list[Tracklet],
    enrolled: EnrolledTarget,
    encoder: DinoV2ReIDEncoder,
    total_frames: int,
    timestamps: list[float] | None = None,
    enroll_clicks: list[tuple[float, tuple[int, int, int, int]]] | None = None,
) -> tuple[list[PersonBox | None], list[float], list[TrackletDecision]]:
    """Score each kit-matched tracklet using part-pooled DINOv2 + verified co-occurrence mining.

    Three-stage identity resolution:
      1. Coarse kit + median torso luminance gate (eliminates neon bibs & black jackets).
      2. Ground-truth anchor identification: match the user's exact enrollment clicks to their
         corresponding Pass-1 tracklets (100% guaranteed true target, zero risk of a lookalike
         becoming an anchor and contaminating the negative gallery). Harvest any *other*
         kit-matched tracklets co-occurring with those verified target tracklets as pure
         multi-angle lookalike negatives.
      3. Score every kit-matched tracklet using balanced top-k / centroid similarity across
         4 spatial DINOv2 parts + 4 grass-masked color zones, then enforce mutual exclusion.
    """
    pos_torso_mean = _l2_mean(enrolled.pos_zones[:, 1, :])
    pos_shorts_mean = _l2_mean(enrolled.pos_zones[:, 2, :])

    other_indices = [i for i in range(len(enrolled.neg_zones)) if i not in enrolled.lookalike_indices]
    other_torsos = enrolled.neg_zones[other_indices, 1, :] if other_indices else np.zeros((0, 28), dtype=np.float32)

    # Stage 1: Coarse kit + torso luminance gate, then extract 4-part DINOv2 features once.
    candidates: list[dict[str, object]] = []
    for tr in tracklets:
        if len(tr.observations) < 3 or not tr.samples:
            continue

        sample_crops = [s[1] for s in tr.samples]
        sample_zones = np.stack([s[2] for s in tr.samples], axis=0)  # (K, 4, 28)

        med_torso = float(np.median(sample_zones[:, 1, :] @ pos_torso_mean))
        med_shorts = float(np.median(sample_zones[:, 2, :] @ pos_shorts_mean))
        med_luma = float(np.median([_torso_median_luma(c) for c in sample_crops]))

        if med_torso < 0.72 or med_shorts < 0.55:
            continue
        if abs(med_luma - enrolled.pos_torso_luma) > 48.0:
            continue
        if len(other_torsos) > 0:
            max_other_torso = float(np.median((sample_zones[:, 1, :] @ other_torsos.T).max(axis=1)))
            if max_other_torso > med_torso + 0.03:
                continue

        _, part_vecs = encoder.encode_parts(sample_crops)  # (K, 4, 384)
        tr_part_means = np.stack([_l2_mean(part_vecs[:, z, :]) for z in range(4)], axis=0)
        tr_zone_means = np.stack([_l2_mean(sample_zones[:, z, :]) for z in range(4)], axis=0)

        candidates.append(
            {
                "tracklet": tr,
                "med_torso": med_torso,
                "part_vecs": part_vecs,
                "zone_vecs": sample_zones,
                "tr_part_means": tr_part_means,
                "tr_zone_means": tr_zone_means,
                "rep_crop": sample_crops[len(sample_crops) // 2],
            }
        )

    w = enrolled.part_weights

    # Stage 2: Identify 100% ground-truth target tracklets directly from user enrollment clicks!
    verified_target_idx: set[int] = set()
    if timestamps and enroll_clicks:
        ts_arr = np.array(timestamps, dtype=np.float64)
        for click_t, click_box in enroll_clicks:
            if len(ts_arr) == 0:
                continue
            nearest_f = int(np.argmin(np.abs(ts_arr - click_t)))
            if abs(float(ts_arr[nearest_f]) - click_t) > 0.35:
                continue
            for ci, cand in enumerate(candidates):
                tr: Tracklet = cand["tracklet"]  # type: ignore[assignment]
                for fidx, pbox in tr.observations:
                    if abs(fidx - nearest_f) <= 2 and box_iou((pbox.x1, pbox.y1, pbox.x2, pbox.y2), click_box) >= 0.45:
                        verified_target_idx.add(ci)
                        break

    # Build pure lookalike gallery from enrollment lookalikes + tracklets co-occurring with verified target!
    la_parts_gallery: list[np.ndarray] = (
        [enrolled.neg_parts[i] for i in enrolled.lookalike_indices] if enrolled.lookalike_indices else []
    )
    la_zones_gallery: list[np.ndarray] = (
        [enrolled.neg_zones[i] for i in enrolled.lookalike_indices] if enrolled.lookalike_indices else []
    )
    pos_parts_gallery: list[np.ndarray] = [enrolled.pos_parts[i] for i in range(len(enrolled.pos_parts))]
    pos_zones_gallery: list[np.ndarray] = [enrolled.pos_zones[i] for i in range(len(enrolled.pos_zones))]

    mined_la_ids: set[int] = set()
    for vi in verified_target_idx:
        v_tr: Tracklet = candidates[vi]["tracklet"]  # type: ignore[assignment]
        pos_parts_gallery.append(candidates[vi]["tr_part_means"])  # type: ignore[arg-type]
        pos_zones_gallery.append(candidates[vi]["tr_zone_means"])  # type: ignore[arg-type]
        for bj, cand_b in enumerate(candidates):
            if bj in verified_target_idx:
                continue
            other_tr: Tracklet = cand_b["tracklet"]  # type: ignore[assignment]
            if _frame_overlap(v_tr, other_tr) >= 3 and other_tr.track_id not in mined_la_ids:
                mined_la_ids.add(other_tr.track_id)
                la_parts_gallery.append(cand_b["tr_part_means"])  # type: ignore[arg-type]
                la_zones_gallery.append(cand_b["tr_zone_means"])  # type: ignore[arg-type]

    # Balanced prototype scoring: compare against MEAN centroid of positives vs MEAN centroid of
    # lookalikes (blended 50/50 with max so both multi-angle coverage and robustness to outliers hold).
    pos_p_arr = np.stack(pos_parts_gallery, axis=0)
    pos_z_arr = np.stack(pos_zones_gallery, axis=0)
    pos_p_mean = np.stack([_l2_mean(pos_p_arr[:, z, :]) for z in range(4)], axis=0)
    pos_z_mean = np.stack([_l2_mean(pos_z_arr[:, z, :]) for z in range(4)], axis=0)

    has_lookalikes = len(la_parts_gallery) > 0
    if has_lookalikes:
        la_p_arr = np.stack(la_parts_gallery, axis=0)
        la_z_arr = np.stack(la_zones_gallery, axis=0)
        la_p_mean = np.stack([_l2_mean(la_p_arr[:, z, :]) for z in range(4)], axis=0)
        la_z_mean = np.stack([_l2_mean(la_z_arr[:, z, :]) for z in range(4)], axis=0)
    else:
        la_p_arr = np.zeros((0, 4, 384), dtype=np.float32)
        la_z_arr = np.zeros((0, 4, 28), dtype=np.float32)
        la_p_mean = np.zeros((4, 384), dtype=np.float32)
        la_z_mean = np.zeros((4, 28), dtype=np.float32)

    print(
        f"Verified click anchors: {len(verified_target_idx)} target tracklets | "
        f"Co-occurrence lookalikes harvested: {len(mined_la_ids)} pure tracklets."
    )

    # Stage 3: Score every kit-matched tracklet cleanly!
    decisions: list[TrackletDecision] = []
    accepted_tracks: list[tuple[Tracklet, TrackletDecision]] = []

    for ci, cand in enumerate(candidates):
        tr: Tracklet = cand["tracklet"]  # type: ignore[assignment]
        med_torso: float = cand["med_torso"]  # type: ignore[assignment]
        tr_pm: np.ndarray = cand["tr_part_means"]  # type: ignore[assignment]
        tr_zm: np.ndarray = cand["tr_zone_means"]  # type: ignore[assignment]

        part_pos = float(
            sum(
                w[z] * (0.5 * float(tr_pm[z] @ pos_p_mean[z]) + 0.5 * float((pos_p_arr[:, z, :] @ tr_pm[z]).max()))
                for z in range(4)
            )
        )
        zone_pos = float(
            sum(
                w[z] * (0.5 * float(tr_zm[z] @ pos_z_mean[z]) + 0.5 * float((pos_z_arr[:, z, :] @ tr_zm[z]).max()))
                for z in range(4)
            )
        )

        if has_lookalikes:
            part_la = float(
                sum(
                    w[z] * (0.5 * float(tr_pm[z] @ la_p_mean[z]) + 0.5 * float((la_p_arr[:, z, :] @ tr_pm[z]).max()))
                    for z in range(4)
                )
            )
            zone_la = float(
                sum(
                    w[z] * (0.5 * float(tr_zm[z] @ la_z_mean[z]) + 0.5 * float((la_z_arr[:, z, :] @ tr_zm[z]).max()))
                    for z in range(4)
                )
            )
        else:
            part_la, zone_la = 0.0, 0.0

        track_margin = 0.55 * (part_pos - part_la) + 0.45 * (zone_pos - zone_la)

        if ci in verified_target_idx:
            accepted = True
            reason = "TARGET_VERIFIED"
        elif tr.track_id in mined_la_ids:
            accepted = False
            reason = "REJECT_COOCCUR_LOOKALIKE"
        elif has_lookalikes:
            accepted = (part_pos >= 0.75) and (track_margin >= 0.02) and ((zone_pos - zone_la) >= 0.005)
            reason = "TARGET" if accepted else ("REJECT_LOOKALIKE" if track_margin < 0.02 else "REJECT_LOW_CONF")
        else:
            accepted = (part_pos >= 0.65) and (zone_pos >= 0.68)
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
            rep_crop=cand["rep_crop"],  # type: ignore[arg-type]
        )
        decisions.append(dec)
        if accepted:
            accepted_tracks.append((tr, dec))

    # Build per-frame target boxes with mutual temporal exclusion (higher track_margin wins overlaps).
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
