from collections import deque
import numpy as np
from scipy.signal import find_peaks


def estimate_viewpoint_and_torso(kpts_xy, kpts_conf, conf_thresh=0.5):
    """
    Estimates torso length (robust to side-view occlusion) and geometry
    reliability based on the 2D shoulder-width to torso-height ratio.

    Returns:
        (torso_len: float, view_label: str, geo_quality: float)
    """
    if kpts_xy is None or kpts_conf is None or len(kpts_xy) < 17:
        return 0.0, "INVALID", 0.0

    l_sh, r_sh = kpts_xy[5], kpts_xy[6]
    l_hip, r_hip = kpts_xy[11], kpts_xy[12]
    c = kpts_conf

    left_ok = c[5] >= conf_thresh and c[11] >= conf_thresh
    right_ok = c[6] >= conf_thresh and c[12] >= conf_thresh

    if left_ok and right_ok:
        sh_mid = (l_sh + r_sh) / 2.0
        hip_mid = (l_hip + r_hip) / 2.0
        torso_len = float(np.linalg.norm(sh_mid - hip_mid))
    elif left_ok:
        torso_len = float(np.linalg.norm(l_sh - l_hip))
    elif right_ok:
        torso_len = float(np.linalg.norm(r_sh - r_hip))
    else:
        return 0.0, "INVALID", 0.0

    if torso_len < 1e-3:
        return 0.0, "INVALID", 0.0

    if c[5] >= conf_thresh and c[6] >= conf_thresh:
        shoulder_ratio = float(np.linalg.norm(l_sh - r_sh)) / torso_len
    else:
        shoulder_ratio = 0.0  # Far-side shoulder occluded -> profile view

    if shoulder_ratio >= 0.40:
        return torso_len, "FRONTAL", 1.0
    elif shoulder_ratio >= 0.25:
        return torso_len, "OBLIQUE", 0.75
    else:
        # Side view: horizontal width ratios degrade, so down-weight geometry
        return torso_len, "PROFILE", 0.40


class GaitExtractor:
    """
    Tracks normalized horizontal ankle distance over a 30-frame rolling window
    per ByteTrack ID and extracts a 4-D kinematic gait descriptor:
        [cadence, normalized_stride, min_dist, max_dist]
    """

    def __init__(
        self,
        window_size=30,
        fps=30.0,
        ankle_conf_thresh=0.6,
        min_valid_ratio=0.75,
        min_prominence=0.15,
    ):
        self.window_size = window_size
        self.fps = max(1.0, float(fps))
        self.ankle_conf_thresh = ankle_conf_thresh
        self.min_valid_ratio = min_valid_ratio
        self.min_prominence = min_prominence
        self.buffers = {}  # track_id -> deque of (norm_ankle_dist, ankles_valid)

    def update(self, track_id, kpts_xy, kpts_conf, torso_len):
        if track_id not in self.buffers:
            self.buffers[track_id] = deque(maxlen=self.window_size)

        ankles_valid = (
            kpts_xy is not None
            and kpts_conf is not None
            and len(kpts_xy) >= 17
            and torso_len > 1e-3
            and kpts_conf[15] >= self.ankle_conf_thresh
            and kpts_conf[16] >= self.ankle_conf_thresh
        )

        if ankles_valid:
            dx = abs(float(kpts_xy[15][0]) - float(kpts_xy[16][0]))
            norm_dist = dx / torso_len
        else:
            norm_dist = np.nan

        self.buffers[track_id].append((norm_dist, ankles_valid))

    def extract(self, track_id):
        """
        Returns:
            (gait_vec_4d: np.ndarray | None, gait_valid: bool, signal_strength: float)
        """
        buf = self.buffers.get(track_id)
        if not buf or len(buf) < self.window_size:
            return None, False, 0.0

        dists = np.array([item[0] for item in buf], dtype=np.float32)
        valid_mask = np.array([item[1] for item in buf], dtype=bool)

        # Gate 1: Ankle visibility across the 30-frame window
        if float(valid_mask.mean()) < self.min_valid_ratio:
            return None, False, 0.0

        # Interpolate brief single-frame ankle dropouts
        idx = np.arange(len(dists))
        dists = np.interp(idx, idx[valid_mask], dists[valid_mask])

        # 3-frame moving average to suppress pose jitter
        smoothed = np.convolve(dists, np.ones(3) / 3.0, mode="same")

        # Gate 2: Oscillation check via peak prominence (rejects flat front-view waves)
        min_step_frames = max(1, int(self.fps * 0.25))
        peaks, props = find_peaks(
            smoothed,
            prominence=self.min_prominence,
            distance=min_step_frames,
        )

        if len(peaks) < 2:
            return None, False, 0.0

        duration_sec = len(smoothed) / self.fps
        cadence = len(peaks) / duration_sec
        norm_stride = float(np.mean(smoothed[peaks]))
        min_dist = float(np.min(smoothed))
        max_dist = float(np.max(smoothed))
        signal_strength = float(np.mean(props["prominences"]))

        gait_vec = np.array(
            [cadence, norm_stride, min_dist, max_dist], dtype=np.float32
        )
        gait_vec = gait_vec / (np.linalg.norm(gait_vec) + 1e-6)
        return gait_vec, True, signal_strength


def fuse_identity_vector(geo_vec, app_vec, gait_vec=None, gait_valid=False):
    """
    Fuses normalized sub-vectors into a 548-D vector when gait is valid,
    or falls back to a 544-D vector when gait is occluded/frontal.
    """
    geo = geo_vec / (np.linalg.norm(geo_vec) + 1e-6)
    app = app_vec / (np.linalg.norm(app_vec) + 1e-6)

    if gait_valid and gait_vec is not None and len(gait_vec) == 4:
        gait = gait_vec / (np.linalg.norm(gait_vec) + 1e-6)
        fused = np.concatenate([geo, app, gait]).astype(np.float32)
    else:
        fused = np.concatenate([geo, app]).astype(np.float32)

    return fused / (np.linalg.norm(fused) + 1e-6)


def cosine_sim(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6))


def compute_gated_similarity(query_profile, edge_profile, elapsed_hours=0.0):
    """
    Computes confidence-gated weighted cosine similarity with temporal
    appearance decay and viewpoint-aware geometry scaling.

    query_profile / edge_profile keys:
        geo (32,), app (512,), gait (4,) or None,
        gait_valid (bool), geo_quality (float in [0.0, 1.0])
    """
    # Temporal Confidence Decay on appearance: floor at 0.30
    decay_factor = max(0.30, 1.0 - 0.05 * float(elapsed_hours))
    w_app = 0.50 * decay_factor

    # Scale geometry weight by the lower viewpoint reliability of the two views
    geo_scale = min(
        float(query_profile.get("geo_quality", 1.0)),
        float(edge_profile.get("geo_quality", 1.0)),
    )
    w_geo = 0.30 * max(0.10, geo_scale)

    use_gait = (
        bool(query_profile.get("gait_valid", False))
        and bool(edge_profile.get("gait_valid", False))
        and query_profile.get("gait") is not None
        and edge_profile.get("gait") is not None
    )
    w_gait = 0.20 if use_gait else 0.0

    # Dynamic weight renormalization
    w_sum = w_app + w_geo + w_gait + 1e-6
    w_app, w_geo, w_gait = w_app / w_sum, w_geo / w_sum, w_gait / w_sum

    sim_app = cosine_sim(query_profile["app"], edge_profile["app"])
    sim_geo = cosine_sim(query_profile["geo"], edge_profile["geo"])
    sim_gait = (
        cosine_sim(query_profile["gait"], edge_profile["gait"]) if use_gait else None
    )

    total_sim = (w_app * sim_app) + (w_geo * sim_geo) + (w_gait * (sim_gait or 0.0))

    return {
        "total_similarity": round(total_sim, 4),
        "sim_app": round(sim_app, 4),
        "sim_geo": round(sim_geo, 4),
        "sim_gait": round(sim_gait, 4) if sim_gait is not None else None,
        "mode": "548-D" if use_gait else "544-D_FALLBACK",
        "weights": {
            "w_app": round(w_app, 3),
            "w_geo": round(w_geo, 3),
            "w_gait": round(w_gait, 3),
        },
    }


class ConfirmationBuffer:
    """
    Multi-Frame Temporal Confirmation: requires >= min_hits out of window_size
    frames exceeding threshold before confirming a match.
    """

    def __init__(self, window_size=15, min_hits=10, threshold=0.85):
        self.window_size = window_size
        self.min_hits = min_hits
        self.threshold = threshold
        self.buffers = {}  # track_id -> deque of float scores

    def update(self, track_id, score):
        if track_id not in self.buffers:
            self.buffers[track_id] = deque(maxlen=self.window_size)
        self.buffers[track_id].append(float(score))

        hits = sum(1 for s in self.buffers[track_id] if s > self.threshold)
        confirmed = hits >= self.min_hits
        return confirmed, hits, len(self.buffers[track_id])