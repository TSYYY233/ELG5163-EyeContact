"""V3 contour- and strain-constrained eye warp.

This is a heuristic prototype, not GazeDirector or an anatomical eye model.
Original V1/V2 files and human annotations are not changed.
"""
from dataclasses import dataclass, asdict
import cv2 as cv
import numpy as np
from vision import localize


@dataclass(frozen=True)
class Settings:
    horizontal_radius: float = .33
    upper_height_prior: float = .14
    lower_height_prior: float = .12
    contour_band: float = .10
    edge_margin: float = 1.5
    max_vertical_strain: float = .45
    max_horizontal_shear: float = .45
    max_shift_roi_fraction: float = .10
    minimum_shift_pixels: float = .5
    minimum_edge_strength: float = .20


def smoothstep(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def _path(strength, xs, ys, prior, band):
    """Find a smooth signed-horizontal-edge path with a quadratic prior."""
    n, k = len(xs), len(ys)
    cost = -strength[np.ix_(ys, xs)].T
    distance = np.abs(ys[None, :] - prior[:, None])
    cost += .16 * (distance / max(band, 1)) ** 2
    cost[distance > band] = 1e6
    back = np.zeros((n, k), np.int32)
    total = cost[0].copy()
    for i in range(1, n):
        candidates = np.full((3, k), 1e9)
        candidates[1] = total
        candidates[0, 1:] = total[:-1] + .18
        candidates[2, :-1] = total[1:] + .18
        choice = np.argmin(candidates, axis=0)
        back[i] = np.arange(k) + choice - 1
        total = cost[i] + candidates[choice, np.arange(k)]
    index = int(np.argmin(total))
    result = np.empty(n, np.float32)
    for i in range(n - 1, -1, -1):
        result[i] = ys[index]
        if i:
            index = int(back[i, index])
    return result


def estimate_contours(gray, center, settings=Settings()):
    h, w = gray.shape
    cx, cy = center
    rx = settings.horizontal_radius * w
    left, right = max(1, int(cx - rx)), min(w - 2, int(cx + rx))
    if right - left < 12 or not .12 * h < cy < .88 * h:
        return None, 'center_or_width'
    xs = np.arange(left, right + 1)
    u = (xs - cx) / rx
    g = cv.GaussianBlur(gray, (3, 3), .8).astype(np.float32)
    gx = cv.Sobel(g, cv.CV_32F, 1, 0, ksize=3)
    gy = cv.Sobel(g, cv.CV_32F, 0, 1, ksize=3)
    scale = max(8., float(np.percentile(np.abs(gy), 90)))
    curves, quality = [], []
    for side, prior_height in [(-1, settings.upper_height_prior), (1, settings.lower_height_prior)]:
        strength = np.maximum(side * gy, 0) / scale
        strength *= np.abs(gy) / (np.abs(gx) + np.abs(gy) + 1)
        strength = np.minimum(strength, 4)
        prior = cy + side * prior_height * h * (1 - .65 * u ** 2)
        low = max(1, int(np.floor(prior.min() - settings.contour_band * h)))
        high = min(h - 2, int(np.ceil(prior.max() + settings.contour_band * h)))
        ys = np.arange(low, high + 1)
        ys = ys[ys < cy - .025 * h] if side < 0 else ys[ys > cy + .025 * h]
        if len(ys) < 3:
            return None, 'contour_search_empty'
        path = _path(strength, xs, ys, prior, settings.contour_band * h)
        poly = np.polyfit(u, path, 2)
        poly[0] = np.clip(poly[0], 0, .30 * h) if side < 0 else np.clip(poly[0], -.30 * h, 0)
        poly[1] = np.clip(poly[1], -.10 * h, .10 * h)
        poly[2] = np.median(path - poly[0] * u ** 2 - poly[1] * u)
        predicted = np.polyval(poly, u)
        if float(np.median(np.abs(path - predicted))) > .06 * h:
            return None, 'irregular_contour'
        index = np.clip(np.round(predicted).astype(int), 0, h - 1)
        q = float(np.mean(strength[index, xs]))
        curves.append(poly)
        quality.append(q)
    gap = float(curves[1][2] - curves[0][2])
    if not 5 < gap < .48 * h or min(quality) < settings.minimum_edge_strength:
        return None, 'weak_or_invalid_contour'
    return dict(upper=curves[0], lower=curves[1], quality=quality,
                center=[float(cx), float(cy)], radius=float(rx),
                x_range=[left, right]), 'ok'


def constrained_field(gray, center, requested, settings=Settings()):
    h, w = gray.shape
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    contours, reason = estimate_contours(gray, center, settings)
    info = dict(requested=float(requested), accepted=False, reason=reason)
    if contours is None:
        return xx, yy, np.zeros_like(yy), info, None
    cx, cy = center
    u = (xx - cx) / contours['radius']
    upper = np.polyval(contours['upper'], u) + settings.edge_margin
    lower = np.polyval(contours['lower'], u) - settings.edge_margin
    gap = lower - upper
    v = (yy - upper) / np.maximum(gap, 1)
    vertical = smoothstep(np.minimum(v, 1 - v) / .38)
    horizontal = smoothstep((1 - np.abs(u)) / .55)
    mask = vertical * horizontal
    mask[(gap < 3) | (xx < contours['x_range'][0]) | (xx > contours['x_range'][1])] = 0
    mask[[0, -1], :] = 0
    mask[:, [0, -1]] = 0
    cyi, cxi = int(round(cy)), int(round(cx))
    if not (0 <= cyi < h and 0 <= cxi < w) or mask[cyi, cxi] < .25:
        info['reason'] = 'center_outside_reliable_interior'
        return xx, yy, np.zeros_like(yy), info, contours
    slope_y = float(np.max(np.abs(np.diff(mask, axis=0))))
    slope_x = float(np.max(np.abs(np.diff(mask, axis=1))))
    cap = min(settings.max_shift_roi_fraction * h,
              settings.max_vertical_strain / max(slope_y, 1e-6),
              settings.max_horizontal_shear / max(slope_x, 1e-6))
    amplitude = float(np.clip(requested, -cap, cap))
    if abs(amplitude * mask[cyi, cxi]) < settings.minimum_shift_pixels:
        info['reason'] = 'small_or_limited_shift'
        return xx, yy, np.zeros_like(yy), info, contours
    field = (amplitude * mask).astype(np.float32)
    jac = np.diff(yy - field, axis=0)
    assert float(jac.min()) >= 1 - settings.max_vertical_strain - 1e-5
    assert float(jac.max()) <= 1 + settings.max_vertical_strain + 1e-5
    info.update(accepted=True, reason='corrected', amplitude=amplitude,
                center_field=float(field[cyi, cxi]), min_vertical_jacobian=float(jac.min()),
                max_vertical_jacobian=float(jac.max()), contour_quality=contours['quality'])
    return xx, yy, field, info, contours


def correct_lid_constrained(image, boxes, reference, settings=Settings()):
    gray = image if image.ndim == 2 else cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    out = image.copy()
    diagnostics, geometry = [], []
    for box, target in zip(boxes, reference):
        x, y, w, h = box
        center = localize(gray, box) - [x, y]
        requested = float(target * h - center[1])
        roi_gray = gray[y:y+h, x:x+w]
        xx, yy, field, info, contours = constrained_field(roi_gray, center, requested, settings)
        if info['accepted']:
            shifted = cv.remap(image[y:y+h, x:x+w], xx, yy - field,
                               cv.INTER_LINEAR, borderMode=cv.BORDER_REFLECT_101)
            # Detected boxes can overlap. Identity pixels must not erase another
            # eye's output simply because they lie inside this rectangular ROI.
            affected = field != 0
            out[y:y+h, x:x+w][affected] = shifted[affected]
        diagnostics.append(info)
        geometry.append(contours)
    return out, diagnostics, geometry


def settings_dict(settings=Settings()):
    return asdict(settings)
