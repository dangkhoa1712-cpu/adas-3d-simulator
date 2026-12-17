"""Perspective-invariant & Curve-aware Ego-Lane Tracker for Image and Video Streams.

Solves four real-world / Test_adas_3D video failure modes:
1. Side-lane triangle collapse (when cruising in leftmost/rightmost lane bounded by `road_edge`).
2. Long dash-gap vertical cutoff (links near corner dashes and mid/far dashes in cross-road `u` space).
3. Top mid-road cutoff & bottom 2% gap (extends smoothly from `y = h - 1` up to the road horizon `y_top`).
4. Per-row horizontal step-jags & quadratic horizon hooks (whole-curve EMA + Gaussian longitudinal smoothing).
"""
from __future__ import annotations

import cv2
import numpy as np


def _smooth_1d(arr: np.ndarray, radius: int = 5) -> np.ndarray:
    if len(arr) < 3 or radius <= 0:
        return arr
    r = min(radius, (len(arr) - 1) // 2)
    if r <= 0:
        return arr
    x = np.arange(-r, r + 1, dtype=np.float32)
    sigma = max(1.0, r * 0.45)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    padded = np.pad(arr.astype(np.float32), (r, r), mode="edge")
    return np.convolve(padded, k, mode="valid")


def _fit_outer_road_envelope(
    ys_all: np.ndarray,
    raw_lo: np.ndarray,
    raw_hi: np.ndarray,
    w: int,
    h: int,
    edge_mark_mask: np.ndarray | None = None,
    occ_lo: np.ndarray | None = None,
    occ_hi: np.ndarray | None = None,
    reliability_out: dict | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct true left/right road edges (even below where the road widens past image borders
    or where an obstacle/window-frame indents `road_bin`).
    """
    # At 320x240 input resolution, window borders affect ~3-8 model pixels (~3.5% of original image width)
    margin = max(10.0, 0.036 * w)

    def fit_side(vals: np.ndarray, is_left: bool) -> np.ndarray:
        inside = (vals > margin) if is_left else (vals < (w - 1 - margin))
        # Once the perspective road widens out to the left/right frustum margin, every row below it is clipped
        clipped_idxs = np.flatnonzero(~inside)
        y_exit = float(ys_all[-1]) + 1.0
        for ci in clipped_idxs:
            # Require sustained border contact (at least 4 of next 6 rows also at border) so a small tree/noise doesn't trigger early
            win = inside[ci : min(len(inside), ci + 6)]
            if len(win) >= 3 and np.mean(~win) >= 0.66:
                y_exit = float(ys_all[ci])
                break
        unclipped = inside & (ys_all < y_exit)
        # Rows whose outermost road pixel is just a detected vehicle/obstacle silhouette are not road edges
        occ = occ_lo if is_left else occ_hi
        occ_frac = 0.0
        if occ is not None and np.any(unclipped):
            occ_frac = float(np.count_nonzero(unclipped & occ)) / float(np.count_nonzero(unclipped))
            if np.count_nonzero(unclipped & ~occ) >= 8:
                unclipped = unclipped & ~occ
        if reliability_out is not None:
            ys_ok = ys_all[unclipped]
            reliability_out["left" if is_left else "right"] = {
                "rows": int(len(ys_ok)),
                "span": float(np.ptp(ys_ok) / h) if len(ys_ok) else 0.0,
                "occ_frac": occ_frac,
            }
        y_u = ys_all[unclipped]
        x_u = vals[unclipped]

        # Also incorporate explicit road_edge markings (classes 3, 4) strictly above y_exit
        if edge_mark_mask is not None:
            ey, ex = np.nonzero(edge_mark_mask)
            keep_e = (ey < y_exit) & ((ex > margin) if is_left else (ex < (w - 1 - margin)))
            ey, ex = ey[keep_e], ex[keep_e]
            if len(ey) >= 12:
                mid_lookup = np.interp(ey, ys_all, 0.5 * (raw_lo + raw_hi))
                side_keep = (ex < mid_lookup) if is_left else (ex > mid_lookup)
                if np.count_nonzero(side_keep) >= 10:
                    ey_s = ey[side_keep].astype(np.float32)
                    ex_s = ex[side_keep].astype(np.float32)
                    uniq_y, inv = np.unique(ey_s.astype(np.int32), return_inverse=True)
                    mean_x = np.bincount(inv, weights=ex_s) / np.maximum(1, np.bincount(inv))
                    y_u = np.concatenate([y_u, uniq_y.astype(np.float32)])
                    x_u = np.concatenate([x_u, mean_x.astype(np.float32)])

        if len(y_u) < 8:
            return _smooth_1d(vals, radius=6)

        order = np.argsort(y_u)
        y_u = y_u[order]
        x_u = x_u[order]

        # Robust 2-iteration IRLS fit in centered normalized y (prevents ill-conditioned Vandermonde RankWarning)
        yn = y_u / float(h)
        yn_mean = float(yn.mean())
        yc = yn - yn_mean
        ptp_y = float(np.ptp(yc))
        if ptp_y < 0.03 or len(yc) < 6:
            return _smooth_1d(vals, radius=7)
        deg = 2 if (ptp_y > 0.16 and len(np.unique(np.round(yc, 3))) >= 12) else 1
        weights = np.ones_like(yc, dtype=np.float32)
        coef = np.polyfit(yc, x_u, deg, w=weights)
        for _ in range(2):
            pred = np.polyval(coef, yc)
            res = x_u - pred
            inward = (res > 0) if is_left else (res < 0)
            scale = np.where(inward, 6.0, 10.0)
            weights = 1.0 / (1.0 + (res / scale) ** 2)
            if np.count_nonzero(weights > 0.08) >= (deg + 3) and float(np.ptp(yc[weights > 0.08])) >= 0.04:
                coef = np.polyfit(yc, x_u, deg, w=weights)

        yc_all = (ys_all / float(h)) - yn_mean
        yc_max = float(yc.max())
        yc_min = float(yc.min())
        yc_clamped = np.clip(yc_all, yc_min, yc_max)
        out = np.polyval(coef, yc_clamped)
        slope_hi = float(np.polyval(np.polyder(coef), yc_max))
        if is_left:
            slope_hi = min(slope_hi, -0.25 * w)
        else:
            slope_hi = max(slope_hi, 0.25 * w)
        below = yc_all > yc_max
        out[below] = float(np.polyval(coef, yc_max)) + (yc_all[below] - yc_max) * slope_hi

        # Blend smoothly with smoothed raw unclipped observations across all unclipped rows
        raw_sm = _smooth_1d(vals, radius=7)
        w_blend = np.where(unclipped & (np.abs(vals - out) < 0.08 * w), 0.55, 0.0).astype(np.float32)
        w_blend = _smooth_1d(w_blend, radius=7)
        blended = (1.0 - w_blend) * out + w_blend * raw_sm
        return _smooth_1d(blended, radius=7)

    lo_true = fit_side(raw_lo, is_left=True)
    hi_true = fit_side(raw_hi, is_left=False)
    # Guarantee minimum positive road width everywhere
    mid = 0.5 * (lo_true + hi_true)
    half_w = np.maximum(6.0, 0.5 * (hi_true - lo_true))
    return mid - half_w, mid + half_w



def _direct_line_pair(
    mark_mask: np.ndarray, ys_all: np.ndarray, w: int, h: int
) -> tuple[np.ndarray, np.ndarray, float, float] | None:
    """Link dashed/solid marking segments into image-space lines and return the pair enclosing the
    image center at the near anchor row (used when both road edges lie outside the image)."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(mark_mask.astype(np.uint8), connectivity=8)
    segs = []
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < 6 or st[i, cv2.CC_STAT_HEIGHT] < 3:
            continue
        x0, y0, bw, bh = (int(v) for v in st[i, :4])
        sub = lab[y0 : y0 + bh, x0 : x0 + bw] == i
        rows = np.flatnonzero(sub.any(axis=1))
        xm = np.array([np.flatnonzero(sub[r]).mean() for r in rows], dtype=np.float32) + x0
        segs.append(((rows + y0).astype(np.float32), xm))
    if len(segs) < 2:
        return None
    segs.sort(key=lambda sg: -len(sg[0]))
    tol = max(6.0, 0.025 * w)
    groups: list[list] = []
    for ys_c, xs_c in segs:
        best_g, best_err = None, None
        for g in groups:
            gy = np.concatenate([q[0] for q in g])
            gx = np.concatenate([q[1] for q in g])
            coef = np.polyfit(gy, gx, 1 if np.ptp(gy) >= 4 else 0)
            gap = max(0.0, float(gy.min() - ys_c.max()), float(ys_c.min() - gy.max()))
            err = float(np.median(np.abs(np.polyval(coef, ys_c) - xs_c)))
            if err <= tol + 0.06 * gap and (best_err is None or err < best_err):
                best_g, best_err = g, err
        if best_g is None:
            groups.append([(ys_c, xs_c)])
        else:
            best_g.append((ys_c, xs_c))

    anchor_y = min(float(ys_all[-1]), 0.88 * h)
    lines = []
    for g in groups:
        gy = np.concatenate([q[0] for q in g])
        gx = np.concatenate([q[1] for q in g])
        if len(gy) < 10 or np.ptp(gy) < 0.08 * h:
            continue
        deg = 2 if (np.ptp(gy) > 0.30 * h and len(gy) >= 30) else 1
        coef = np.polyfit((gy - gy.mean()) / h, gx, deg)
        x_all = np.polyval(coef, (ys_all - gy.mean()) / h).astype(np.float32)
        x_anc = float(np.polyval(coef, (anchor_y - gy.mean()) / h))
        lines.append((x_anc, x_all))
    left = [ln for ln in lines if ln[0] < 0.5 * w]
    right = [ln for ln in lines if ln[0] > 0.5 * w]
    if not left or not right:
        return None
    xl_a, xl = max(left, key=lambda ln: ln[0])
    xr_a, xr = min(right, key=lambda ln: ln[0])
    if xr_a - xl_a < 0.09 * w:
        return None
    return xl.copy(), xr.copy(), xl_a / w, xr_a / w

class EgoLaneTracker:
    """Follow enclosing lane boundaries from bumper (`h-1`) to horizon across curves, side lanes & dash gaps."""

    def __init__(self, max_missing: int = 8):
        self.max_missing = max_missing
        self.previous = np.empty((0, 3), dtype=np.float32)
        self.prev_u_pair: tuple[float, float] | None = None
        self.prev_env: dict = {}
        self.shape = None
        self.missing = 0
        self.status = "lost"

    def update(
        self,
        road: np.ndarray,
        markings: np.ndarray,
        lane_multiclass: np.ndarray | None = None,
        occluder_boxes: np.ndarray | None = None,
    ) -> np.ndarray:
        h, w = road.shape
        if self.shape != road.shape:
            self.previous = np.empty((0, 3), dtype=np.float32)
            self.prev_u_pair = None
            self.prev_env = {}
            self.missing = 0
            self.shape = road.shape

        # Suppress spurious markings hugging 1..5px OS screen-capture window borders
        b_pad = max(4, int(round(0.006 * min(h, w))))
        mark_clean = (markings > 0).copy()
        mark_clean[:b_pad, :] = False
        mark_clean[h - b_pad :, :] = False
        mark_clean[:, :b_pad] = False
        mark_clean[:, w - b_pad :] = False

        # Keep only primary connected road regions anchored in the lower half (ignores OOD sky/tree blobs)
        road_main = (road > 0).astype(np.uint8)
        n_rc, r_labels, r_stats, _ = cv2.connectedComponentsWithStats(road_main, connectivity=8)
        if n_rc > 2:
            max_area = int(r_stats[1:, cv2.CC_STAT_AREA].max())
            keep_r = np.zeros(n_rc, dtype=bool)
            for rid in range(1, n_rc):
                y_bot = int(r_stats[rid, cv2.CC_STAT_TOP] + r_stats[rid, cv2.CC_STAT_HEIGHT])
                area_r = int(r_stats[rid, cv2.CC_STAT_AREA])
                if y_bot >= int(0.58 * h) and area_r >= max(32, int(0.08 * max_area)):
                    keep_r[rid] = True
            if np.any(keep_r):
                road_main = keep_r[r_labels].astype(np.uint8)
        mark_clean &= cv2.dilate(road_main, np.ones((7, 7), dtype=np.uint8)) > 0

        road_union = (road_main > 0) | mark_clean
        ys_list = []
        lo_list = []
        hi_list = []
        min_row_px = max(6, int(w * 0.018))

        for y in range(int(h * 0.28), h):
            xs = np.flatnonzero(road_union[y])
            if len(xs) < min_row_px:
                continue
            ys_list.append(y)
            lo_list.append(float(xs[0]))
            hi_list.append(float(xs[-1]))

        if len(ys_list) < 16:
            return self._handle_missing(has_road=False)

        ys_all = np.array(ys_list, dtype=np.float32)
        raw_lo = np.array(lo_list, dtype=np.float32)
        raw_hi = np.array(hi_list, dtype=np.float32)

        edge_mask = None
        div_mask = mark_clean
        if lane_multiclass is not None and lane_multiclass.shape == road.shape:
            edge_mask = ((lane_multiclass == 3) | (lane_multiclass == 4)) & mark_clean
            div_mask = ((lane_multiclass == 1) | (lane_multiclass == 2)) & mark_clean

        occ_lo = occ_hi = None
        if occluder_boxes is not None and len(occluder_boxes):
            occ_mask = np.zeros((h, w), dtype=bool)
            pad = max(3, int(round(0.01 * w)))
            for bx in occluder_boxes:
                x1, y1, x2, y2 = (int(round(float(v))) for v in bx[:4])
                # Only objects standing ON the road occlude its edge (rejects tree/house false positives)
                yb0, yb1 = min(h - 1, max(0, y2 - 2)), min(h, y2 + max(4, int(0.02 * h)))
                xb0, xb1 = max(0, x1 + (x2 - x1) // 4), min(w, x2 - (x2 - x1) // 4)
                foot = road_main[yb0:yb1, xb0:xb1] if (yb1 > yb0 and xb1 > xb0) else None
                if foot is None or foot.size == 0 or float(foot.mean()) < 0.35:
                    continue
                occ_mask[max(0, y1 - pad) : min(h, y2 + pad), max(0, x1 - pad) : min(w, x2 + pad)] = True
            yi = ys_all.astype(np.int32)
            lo_probe = np.clip(raw_lo.astype(np.int32) - 2, 0, w - 1)
            hi_probe = np.clip(raw_hi.astype(np.int32) + 2, 0, w - 1)
            occ_lo = occ_mask[yi, lo_probe]
            occ_hi = occ_mask[yi, hi_probe]

        rel: dict = {}
        lo_true, hi_true = _fit_outer_road_envelope(
            ys_all, raw_lo, raw_hi, w, h, edge_mark_mask=edge_mask, occ_lo=occ_lo, occ_hi=occ_hi,
            reliability_out=rel,
        )
        # A road edge seen mostly through a vehicle/obstacle silhouette cannot anchor u-space:
        # reuse the last trusted edge for that side (car beside/ahead while straddling a divider).
        for side, cur in (("left", lo_true), ("right", hi_true)):
            info = rel.get(side)
            prev = self.prev_env.get(side)
            if info is not None and info["occ_frac"] >= 0.5 and prev is not None and prev[2] < 15:
                cur[:] = np.interp(ys_all, prev[0], prev[1])
                self.prev_env[side] = (prev[0], prev[1], prev[2] + 1)
            else:
                self.prev_env[side] = (ys_all.copy(), cur.copy(), 0)
        if np.any(hi_true - lo_true < 12.0):
            mid_e = 0.5 * (lo_true + hi_true)
            half_e = np.maximum(6.0, 0.5 * (hi_true - lo_true))
            lo_true, hi_true = mid_e - half_e, mid_e + half_e
        w_true = np.maximum(8.0, hi_true - lo_true)

        # Road edges outside BOTH image borders (low camera close to the road): u-space has no anchor,
        # so link the marking segments directly into image-space lines and take the pair around the car.
        direct = None
        if rel.get("left", {}).get("rows", 0) < 8 and rel.get("right", {}).get("rows", 0) < 8:
            direct = _direct_line_pair(mark_clean, ys_all, w, h)
        if direct is not None:
            xl_curve, xr_curve, ul_a, ur_a = direct
        else:
            # Extract divider centroids per row and map to perspective-normalized cross-road coordinate u in [0, 1]
            obs_y = []
            obs_x = []
            obs_u = []
            obs_wt = []

            y_to_idx = {int(yv): idx for idx, yv in enumerate(ys_all)}
            for y_int, idx in y_to_idx.items():
                cols = np.flatnonzero(div_mask[y_int])
                if len(cols) == 0:
                    continue
                groups = np.split(cols, np.flatnonzero(np.diff(cols) > 5) + 1)
                lo_r, wt_r = float(lo_true[idx]), float(w_true[idx])
                for g in groups:
                    if len(g) < 2 or len(g) > max(45, int(0.16 * wt_r)):
                        continue
                    xc = float(g.mean())
                    u_val = (xc - lo_r) / wt_r
                    # Dividers must lie strictly inside the road edges (0.08 .. 0.92)
                    if 0.08 <= u_val <= 0.92:
                        obs_y.append(float(y_int))
                        obs_x.append(xc)
                        obs_u.append(u_val)
                        # Near/mid rows carry higher pixel precision than tiny horizon dashes
                        obs_wt.append(0.4 + 0.6 * ((y_int - ys_all[0]) / max(1.0, ys_all[-1] - ys_all[0])))

            # Cluster internal lane dividers in 1D cross-road u-space (handles arbitrary lane counts & long dash gaps!)
            divider_tracks_u: list[np.ndarray] = []
            if len(obs_u) >= 8:
                obs_y_arr = np.array(obs_y, dtype=np.float32)
                obs_u_arr = np.array(obs_u, dtype=np.float32)
                obs_w_arr = np.array(obs_wt, dtype=np.float32)

                bins = 100
                hist, edges = np.histogram(obs_u_arr, bins=bins, range=(0.0, 1.0), weights=obs_w_arr)
                hist_sm = _smooth_1d(hist.astype(np.float32), radius=4)
                centers_u = 0.5 * (edges[:-1] + edges[1:])

                peak_thresh = max(3.0, 0.12 * float(hist_sm.max()))
                cand_peaks = []
                for bi in range(2, bins - 2):
                    if hist_sm[bi] >= peak_thresh and hist_sm[bi] >= hist_sm[bi - 1] and hist_sm[bi] >= hist_sm[bi + 1]:
                        cand_peaks.append((float(hist_sm[bi]), float(centers_u[bi])))
                # Non-max suppression in u-space with min lane spacing delta_u >= 0.14
                cand_peaks.sort(reverse=True)
                kept_u = []
                for _, pu in cand_peaks:
                    if all(abs(pu - ku) >= 0.14 for ku in kept_u):
                        kept_u.append(pu)
                kept_u.sort()

                yn_all = ys_all / float(h)
                for pu in kept_u:
                    inliers = np.abs(obs_u_arr - pu) <= 0.075
                    if np.count_nonzero(inliers) < 6:
                        continue
                    yu_in = obs_y_arr[inliers] / float(h)
                    uu_in = obs_u_arr[inliers]
                    wu_in = obs_w_arr[inliers]
                    u_med = float(np.average(uu_in, weights=wu_in))
                    if np.ptp(yu_in) >= 0.22 and len(yu_in) >= 18:
                        # Mild damped linear drift in u(y) only when supported across wide vertical span
                        coef1 = np.polyfit(yu_in, uu_in, 1, w=wu_in)
                        slope_u = float(np.clip(coef1[0] * 0.65, -0.12, 0.12))
                        u_mean_y = float(np.average(yu_in, weights=wu_in))
                        u_curve = u_med + slope_u * (yn_all - u_mean_y)
                    else:
                        u_curve = np.full_like(yn_all, u_med)
                    u_curve = np.clip(u_curve, 0.05, 0.95)
                    divider_tracks_u.append(u_curve)

            if not divider_tracks_u and len(obs_u) < 8 and self.prev_u_pair is not None and (
                self.prev_u_pair[0] > 0.02 or self.prev_u_pair[1] < 0.98
            ):
                # Markings vanished (glare/dropout) while following one lane of a multi-lane road:
                # hold it briefly instead of ballooning to the whole road.
                return self._handle_missing(has_road=True)

            # Construct complete sorted boundary set in u-space: [Left Road Edge (0.0), ...dividers..., Right Road Edge (1.0)]
            all_u_curves = [np.zeros_like(ys_all)] + divider_tracks_u + [np.ones_like(ys_all)]
            # Sort by near-vehicle anchor row (y ~ 0.88 * h, or bottommost available row)
            anchor_y = min(float(ys_all[-1]), 0.88 * h)
            anchor_idx = int(np.argmin(np.abs(ys_all - anchor_y)))
            all_u_curves.sort(key=lambda uc: float(uc[anchor_idx]))

            # Vehicle horizontal center in u-space at anchor row
            u_ego = (0.5 * w - float(lo_true[anchor_idx])) / float(w_true[anchor_idx])
            u_ego = float(np.clip(u_ego, 0.01, 0.99))

            # Pick enclosing boundary pair (u_L <= u_ego <= u_R) with slight hysteresis to prevent flicker on lane lines
            best_pair = None
            for i in range(len(all_u_curves) - 1):
                ul_a = float(all_u_curves[i][anchor_idx])
                ur_a = float(all_u_curves[i + 1][anchor_idx])
                if ur_a - ul_a < 0.10:
                    continue
                if ul_a <= u_ego <= ur_a:
                    best_pair = (all_u_curves[i], all_u_curves[i + 1], ul_a, ur_a)
                    break

            if best_pair is None:
                return self._handle_missing(has_road=True)

            u_left_curve, u_right_curve, ul_a, ur_a = best_pair
            # Hysteresis check if vehicle is right on a dashed divider during lane change
            if self.prev_u_pair is not None:
                pul, pur = self.prev_u_pair
                # Check if an adjacent pair matches prev_u_pair and still nearly encloses u_ego within 0.025 margin
                if abs(ul_a - pul) > 0.10 or abs(ur_a - pur) > 0.10:
                    for i in range(len(all_u_curves) - 1):
                        c_ul = float(all_u_curves[i][anchor_idx])
                        c_ur = float(all_u_curves[i + 1][anchor_idx])
                        if abs(c_ul - pul) < 0.08 and abs(c_ur - pur) < 0.08:
                            if (c_ul - 0.022) <= u_ego <= (c_ur + 0.022):
                                u_left_curve, u_right_curve, ul_a, ur_a = all_u_curves[i], all_u_curves[i + 1], c_ul, c_ur
                            break

            xl_curve = lo_true + u_left_curve * w_true
            xr_curve = lo_true + u_right_curve * w_true

            # Local residual refinement toward observed marking pixels along the chosen left/right tracks
            if len(obs_u) >= 6:
                obs_y_arr = np.array(obs_y, dtype=np.float32)
                obs_x_arr = np.array(obs_x, dtype=np.float32)
                obs_u_arr = np.array(obs_u, dtype=np.float32)
                for side_curve, u_track in ((xl_curve, u_left_curve), (xr_curve, u_right_curve)):
                    u_at_obs = np.interp(obs_y_arr, ys_all, u_track)
                    # Only refine internal dividers (0.05 < u < 0.95)
                    if 0.05 < float(np.median(u_track)) < 0.95:
                        near_obs = np.abs(obs_u_arr - u_at_obs) < 0.055
                        if np.count_nonzero(near_obs) >= 8:
                            yo = obs_y_arr[near_obs]
                            xo = obs_x_arr[near_obs]
                            base_xo = np.interp(yo, ys_all, side_curve)
                            res_o = xo - base_xo
                            # Smooth polynomial/wide-kernel residual fit (never copies zig-zag reflection noise)
                            if float(np.ptp(yo)) >= 0.12 * h and len(np.unique(yo.astype(np.int32))) >= 10:
                                yoc = (yo - yo.mean()) / float(h)
                                deg_r = 2 if float(np.ptp(yoc)) >= 0.22 else 1
                                rcoef = np.polyfit(yoc, res_o, deg_r)
                                res_interp = np.polyval(rcoef, (ys_all - yo.mean()) / float(h))
                            else:
                                res_interp = np.full_like(ys_all, float(np.median(res_o)))
                            res_interp = np.clip(res_interp, -0.08 * w, 0.08 * w)
                            taper = np.ones_like(ys_all)
                            y_min_o, y_max_o = float(yo.min()), float(yo.max())
                            above = ys_all < y_min_o
                            below = ys_all > y_max_o
                            taper[above] = np.exp(-((y_min_o - ys_all[above]) / max(8.0, 0.04 * h)) ** 2)
                            taper[below] = np.exp(-((ys_all[below] - y_max_o) / max(12.0, 0.06 * h)) ** 2)
                            side_curve += _smooth_1d(res_interp * taper, radius=11)

        # Extend cleanly down to bottom row h-1 BEFORE final smoothing so bottom 25px has zero hook
        if len(ys_all) >= 12 and ys_all[-1] >= h - b_pad - 2 and ys_all[-1] < h - 1:
            extra_ys = np.arange(int(ys_all[-1]) + 1, h, dtype=np.float32)
            span_b = min(14, len(ys_all) - 1)
            dy_b = max(1.0, float(ys_all[-1] - ys_all[-1 - span_b]))
            sl_l = float(xl_curve[-1] - xl_curve[-1 - span_b]) / dy_b
            sl_r = float(xr_curve[-1] - xr_curve[-1 - span_b]) / dy_b
            y_last = float(ys_all[-1])
            ys_all = np.concatenate([ys_all, extra_ys])
            xl_curve = np.concatenate([xl_curve, xl_curve[-1] + sl_l * (extra_ys - y_last)])
            xr_curve = np.concatenate([xr_curve, xr_curve[-1] + sl_r * (extra_ys - y_last)])

        xl_curve = _smooth_1d(xl_curve, radius=12)
        xr_curve = _smooth_1d(xr_curve, radius=12)

        # Plausibility check at near-camera anchor (reject unmarked intersections / degenerate slivers)
        anc_check = int(np.argmin(np.abs(ys_all - min(float(ys_all[-1]), 0.86 * h))))
        w_anc_px = float(xr_curve[anc_check] - xl_curve[anc_check])
        cx_anc_px = 0.5 * float(xl_curve[anc_check] + xr_curve[anc_check])
        if w_anc_px < 0.09 * w or abs(0.5 * w - cx_anc_px) / max(1.0, w_anc_px) > 0.88:
            return self._handle_missing(has_road=False)

        valid = (xr_curve - xl_curve) > 2.5
        if np.count_nonzero(valid) < 10:
            return self._handle_missing(has_road=True)

        current = np.column_stack([ys_all[valid], xl_curve[valid], xr_curve[valid]]).astype(np.float32)

        # Uniform whole-curve temporal EMA smoothing (eliminates discontinuous horizontal steps!)
        if len(self.previous) >= 10 and self.prev_u_pair is not None:
            same_lane = abs(ul_a - self.prev_u_pair[0]) < 0.12 and abs(ur_a - self.prev_u_pair[1]) < 0.12
            if same_lane:
                old_xl = np.interp(current[:, 0], self.previous[:, 0], self.previous[:, 1])
                old_xr = np.interp(current[:, 0], self.previous[:, 0], self.previous[:, 2])
                lane_w_row = np.maximum(12.0, current[:, 2] - current[:, 1])
                med_diff = float(np.median(np.maximum(np.abs(old_xl - current[:, 1]), np.abs(old_xr - current[:, 2])) / lane_w_row))
                if med_diff < 0.22:
                    alpha = 0.72
                    current[:, 1] = _smooth_1d(alpha * current[:, 1] + (1.0 - alpha) * old_xl, radius=4)
                    current[:, 2] = _smooth_1d(alpha * current[:, 2] + (1.0 - alpha) * old_xr, radius=4)

        self.previous = current
        self.prev_u_pair = (ul_a, ur_a)
        self.missing = 0
        self.status = "observed"
        return current.copy()

    def _handle_missing(self, has_road: bool) -> np.ndarray:
        self.missing += 1
        if has_road and len(self.previous) and self.missing <= self.max_missing:
            self.status = "held"
            return self.previous.copy()
        self.previous = np.empty((0, 3), dtype=np.float32)
        self.prev_u_pair = None
        self.status = "lost"
        return self.previous.copy()
