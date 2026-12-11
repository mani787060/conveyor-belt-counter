"""Real-time conveyor belt counter: object count, per-object speed, belt speed.

Pipeline: perspective rectification -> colour-difference segmentation ->
track-aware splitting of touching objects -> tracking -> line-crossing count.
Belt speed comes from optical flow on the bare belt, independent of objects.
"""
import argparse, csv, json, os, time
from collections import deque

import cv2
import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

PX = 8  # pixels per cm in the rectified (top-down) view


def calibrate(frame, length_cm, width_cm):
    """Click: 1 upstream-far, 2 downstream-far, 3 downstream-near, 4 upstream-near."""
    pts, win = [], "calibrate: 4 corners, r=reset, Enter=save, q=quit"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, lambda e, x, y, *_: pts.append([x, y])
                         if e == cv2.EVENT_LBUTTONDOWN and len(pts) < 4 else None)
    names = ["upstream FAR", "downstream FAR", "downstream NEAR", "upstream NEAR"]
    while True:
        img = frame.copy()
        for i, p in enumerate(pts):
            cv2.circle(img, tuple(p), 5, (0, 255, 255), -1)
            cv2.putText(img, str(i + 1), tuple(p), 0, 0.8, (0, 255, 255), 2)
        msg = "click " + names[len(pts)] if len(pts) < 4 else "press Enter"
        cv2.putText(img, msg, (10, 30), 0, 0.8, (0, 0, 255), 2)
        cv2.imshow(win, img)
        k = cv2.waitKey(20) & 0xFF
        if k == ord("r"):
            pts.clear()
        if k == ord("q"):
            raise SystemExit("calibration cancelled")
        if k in (10, 13) and len(pts) == 4:
            break
    cv2.destroyWindow(win)
    return {"points": pts, "length_cm": length_cm, "width_cm": width_cm}


def segment(top, thresh, min_area):
    """Foreground = pixels whose colour differs from the belt colour in that lane.

    The belt colour is re-estimated every frame, so slow or sudden lighting
    changes are absorbed, and a stopped object never fades into the background.
    """
    lab = cv2.cvtColor(cv2.GaussianBlur(top, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    belt = np.median(lab[:, ::4], axis=1, keepdims=True)
    d = lab - belt
    d[..., 0] *= 0.6  # brightness is less reliable than colour (shadows)
    mask = (np.linalg.norm(d, axis=2) > thresh).astype(np.uint8)
    # opening removes thin belt markings; closing fills glare holes
    k = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k(int(1.4 * PX) | 1))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k(7))
    mask = ndimage.binary_fill_holes(mask).astype(np.uint8)
    n, lab_img, stats, _ = cv2.connectedComponentsWithStats(mask)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            mask[lab_img == i] = 0
    return mask


def split_by_shape(blob, min_area):
    """Split objects already touching when first seen.

    Only dented (non-convex) blobs are candidates. Erode until the blob breaks
    at its narrow neck, then grow the pieces back.
    """
    cs, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.contourArea(cv2.convexHull(cs[0]))
    if hull == 0 or cv2.contourArea(cs[0]) / hull > 0.93:
        return [blob]
    eroded = blob.copy()
    for _ in range(3 * PX):
        eroded = cv2.erode(eroded, np.ones((3, 3), np.uint8))
        n, comp, st, _ = cv2.connectedComponentsWithStats(eroded)
        big = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 0.2 * min_area]
        if len(big) >= 2:
            seeds = np.where(np.isin(comp, big), comp, 0)
            _, idx = ndimage.distance_transform_edt(seeds == 0, return_indices=True)
            labels = seeds[idx[0], idx[1]] * blob
            parts = [(labels == i).astype(np.uint8) for i in big]
            if min(p.sum() for p in parts) >= min_area:
                return [q for p in parts for q in split_by_shape(p, min_area)]
        if not eroded.any():
            break
    return [blob]


def detect(mask, predicted, min_area):
    """Return one mask per object. `predicted` = track masks shifted to now."""
    n, comp = cv2.connectedComponents(mask)
    out = []
    for c in range(1, n):
        blob = (comp == c).astype(np.uint8)
        owners = [p for p in predicted if (p & blob).sum() > 0.5 * max(p.sum(), 1)]
        if not owners:
            out += split_by_shape(blob, min_area)
            continue
        seeds = np.zeros(blob.shape, np.int32)
        for i, p in enumerate(owners, 1):
            seeds[(p & blob) > 0] = i
        # a large area no track explains is a new object touching a known one
        new_area = max(min_area, 0.5 * min(p.sum() for p in owners))
        known = cv2.dilate((seeds > 0).astype(np.uint8), np.ones((9, 9), np.uint8))
        rest = cv2.morphologyEx(blob & (1 - known), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        m, rc, st, _ = cv2.connectedComponentsWithStats(rest)
        nlab = len(owners)
        for j in range(1, m):
            if st[j, cv2.CC_STAT_AREA] >= new_area:
                nlab += 1
                seeds[rc == j] = nlab
        if nlab == 1:
            out.append(blob)
            continue
        _, idx = ndimage.distance_transform_edt(seeds == 0, return_indices=True)
        labels = seeds[idx[0], idx[1]] * blob
        out += [(labels == i).astype(np.uint8) for i in range(1, nlab + 1)
                if (labels == i).sum() >= min_area]
    return out


def centroid(m):
    ys, xs = np.nonzero(m)
    return np.array([xs.mean(), ys.mean()])


class Track:
    def __init__(self, tid, mask, t, v):
        self.id, self.mask, self.t, self.v = tid, mask, t, v  # v in px/s
        self.carry = v  # velocity used for prediction
        self.pos = centroid(mask)
        self.hist = deque(maxlen=60)  # (t, x) while fully visible
        self.hits, self.missed, self.counted = 1, 0, False
        self.born_x = self.pos[0]
        self.speed, self.estimated = None, False  # cm/s
        self.shape, self.shape_pos = mask, self.pos  # last trusted outline
        self.area = mask.sum()  # size when first seen whole

    def predict(self, t):
        pos = self.pos + [self.carry * (t - self.t), 0]
        M = np.float32([[1, 0, pos[0] - self.shape_pos[0]], [0, 1, pos[1] - self.shape_pos[1]]])
        warped = cv2.warpAffine(self.shape, M, self.shape.shape[::-1], flags=cv2.INTER_NEAREST)
        return pos, warped

    def update(self, mask, t):
        self.hits += 1
        self.missed = 0
        size = mask.sum()
        # objects are rigid: a sudden size change means a merge, a bad split or
        # partial visibility, so trust the motion model for that frame instead
        if not 0.88 * self.area <= size <= 1.15 * self.area:
            self.pos, self.t, self.mask = self.predict(t)[0], t, mask
        else:
            self.mask, self.t, self.pos = mask, t, centroid(mask)
            self.shape, self.shape_pos = mask, self.pos
            if mask[:, -3:].sum() == 0:  # fully visible
                self.hist.append((t, self.pos[0]))
        recent = [(a, b) for a, b in self.hist if t - a <= 0.6]
        if len(recent) >= 4:
            ts, xs_ = np.array(recent).T
            self.v = np.polyfit(ts - ts[0], xs_, 1)[0]
            self.speed = self.v / PX


class BeltSpeed:
    """Median optical-flow displacement of texture on the bare belt."""

    def __init__(self):
        self.prev = None
        self.samples = deque()
        self.value = None  # cm/s, None = cannot measure

    def update(self, gray, obj_mask, t):
        free = 1 - cv2.dilate(obj_mask, np.ones((15, 15), np.uint8))
        if self.prev is not None:
            pgray, pfree, pt = self.prev
            region = (pfree & free) * 255
            pts = cv2.goodFeaturesToTrack(pgray, 150, 0.02, 7, mask=region)
            if pts is not None and t > pt:
                lk = dict(winSize=(21, 21), maxLevel=3)
                nxt, s1, _ = cv2.calcOpticalFlowPyrLK(pgray, gray, pts, None, **lk)
                back, s2, _ = cv2.calcOpticalFlowPyrLK(gray, pgray, nxt, None, **lk)
                good = (s1.ravel() == 1) & (s2.ravel() == 1) & \
                       (np.linalg.norm((back - pts).reshape(-1, 2), axis=1) < 0.7)
                if good.sum() >= 8:
                    dx = np.median((nxt - pts).reshape(-1, 2)[good, 0])
                    self.samples.append((t, dx / (t - pt) / PX))
        while self.samples and t - self.samples[0][0] > 0.5:
            self.samples.popleft()
        if self.samples:
            v = np.sort([s for _, s in self.samples])
            cut = len(v) // 5  # trimmed mean: ignores outliers without rounding bias
            self.value = float(v[cut:len(v) - cut].mean())
        else:
            self.value = None
        self.prev = (gray, free, t)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", default="0", help="video file, camera index or stream URL")
    ap.add_argument("--config", default="calib.json")
    ap.add_argument("--recalibrate", action="store_true")
    ap.add_argument("--length-cm", type=float, help="length of the clicked rectangle")
    ap.add_argument("--width-cm", type=float, help="width of the clicked rectangle")
    ap.add_argument("--thresh", type=float, default=22, help="colour difference from belt")
    ap.add_argument("--min-area-cm2", type=float, default=6)
    ap.add_argument("--line", type=float, default=0.65, help="count line, fraction of length")
    ap.add_argument("--out", default="output.mp4")
    ap.add_argument("--csv", default="objects.csv")
    ap.add_argument("--no-show", action="store_true")
    a = ap.parse_args()

    live = not os.path.isfile(a.source)
    cap = cv2.VideoCapture(int(a.source) if a.source.isdigit() else a.source)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit(f"cannot read source {a.source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30

    if a.recalibrate or not os.path.exists(a.config):
        if not (a.length_cm and a.width_cm):
            raise SystemExit("first run needs --length-cm and --width-cm")
        cfg = calibrate(frame, a.length_cm, a.width_cm)
        with open(a.config, "w") as f:
            json.dump(cfg, f)
    with open(a.config) as f:
        cfg = json.load(f)
    W, H = int(cfg["length_cm"] * PX), int(cfg["width_cm"] * PX)
    M = cv2.getPerspectiveTransform(np.float32(cfg["points"]),
                                    np.float32([[0, 0], [W, 0], [W, H], [0, H]]))
    Minv = np.linalg.inv(M)
    min_area = a.min_area_cm2 * PX * PX
    line_x = a.line * W

    out = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), fps,
                          (frame.shape[1], frame.shape[0]))
    log = open(a.csv, "w", newline="")
    writer = csv.writer(log)
    writer.writerow(["object_id", "time_s", "speed_cm_s", "belt_speed_cm_s", "speed_source"])

    belt, tracks, next_id, count, idx = BeltSpeed(), [], 1, 0, 0
    t0, start = time.monotonic(), time.monotonic()
    while ok:
        t = time.monotonic() - t0 if live else idx / fps
        top = cv2.warpPerspective(frame, M, (W, H))
        mask = segment(top, a.thresh, min_area)
        belt.update(cv2.cvtColor(top, cv2.COLOR_BGR2GRAY), mask, t)

        for tr in tracks:  # objects ride the belt, so it is the best motion model
            tr.carry = tr.v if belt.value is None else belt.value * PX
        preds = [tr.predict(t) for tr in tracks]
        dets = detect(mask, [p[1] for p in preds], min_area)
        used_t, used_d = set(), set()
        if tracks and dets:
            cost = np.array([[np.linalg.norm(p[0] - centroid(d)) for d in dets] for p in preds])
            cost[cost >= 8 * PX] = 1e6  # impossible pairs must not steal a good match
            for i, j in zip(*linear_sum_assignment(cost)):
                if cost[i, j] < 8 * PX:  # 8 cm gate
                    tracks[i].update(dets[j], t)
                    used_t.add(i)
                    used_d.add(j)
        for i, tr in enumerate(tracks):
            if i not in used_t:
                tr.missed += 1
        _, blobs = cv2.connectedComponents(mask)
        entering = np.unique(blobs[:, :3])  # blobs still crossing the upstream edge
        for j, d in enumerate(dets):
            # decide identity only once an object is fully inside the upstream edge,
            # so half-entered or just-touching objects are not mistaken
            if j not in used_d and blobs[d > 0].max() not in entering:
                v0 = (belt.value or 0) * PX
                tracks.append(Track(next_id, d, t, v0))
                next_id += 1
        tracks = [tr for tr in tracks if tr.missed <= 8]

        for tr in tracks:
            # no clean measurement lately (e.g. merged with a neighbour): fall back
            # to the belt speed and say so, rather than show a stale number
            tr.estimated = (belt.value is not None and
                            (not tr.hist or t - tr.hist[-1][0] > 0.3))
            if tr.estimated:
                tr.speed = belt.value
            if not tr.counted and tr.hits >= 5 and tr.born_x < line_x <= tr.pos[0]:
                tr.counted = True
                count += 1
                writer.writerow([count, f"{t:.2f}",
                                 "" if tr.speed is None else f"{tr.speed:.1f}",
                                 "" if belt.value is None else f"{belt.value:.1f}",
                                 "belt_estimate" if tr.estimated else "measured"])
                log.flush()

        # ---- overlay ----
        vis = frame.copy()
        def to_img(p):
            return cv2.perspectiveTransform(np.float32(p).reshape(-1, 1, 2), Minv).astype(int)
        cv2.polylines(vis, [to_img([[0, 0], [W, 0], [W, H], [0, H]])], True, (255, 200, 0), 1)
        cv2.polylines(vis, [to_img([[line_x, 0], [line_x, H]])], False, (0, 0, 255), 2)
        for tr in tracks:
            if tr.missed:
                continue
            cs, _ = cv2.findContours(tr.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            col = (0, 255, 0) if tr.counted else (0, 255, 255)
            cv2.polylines(vis, [to_img(c) for c in cs], True, col, 2)
            x, y = to_img([tr.pos])[0, 0]
            label = "..." if tr.speed is None else f"{'~' if tr.estimated else ''}{tr.speed:.1f} cm/s"
            cv2.putText(vis, label, (x - 40, y), 0, 0.5, (0, 0, 0), 3)
            cv2.putText(vis, label, (x - 40, y), 0, 0.5, (255, 255, 255), 1)
        if belt.value is None:
            bs = "n/a (no belt texture visible)"
        else:
            bs = "STOPPED" if abs(belt.value) < 0.5 else f"{belt.value:.1f} cm/s"
        rate = (idx + 1) / (time.monotonic() - start)
        cv2.rectangle(vis, (0, 0), (390, 85), (0, 0, 0), -1)
        for i, s in enumerate([f"Count: {count}", f"Belt: {bs}", f"Processing: {rate:.0f} FPS"]):
            cv2.putText(vis, s, (10, 25 + 25 * i), 0, 0.65, (255, 255, 255), 2)
        out.write(vis)
        if not a.no_show:
            cv2.imshow("conveyor", vis)
            cv2.imshow("object mask (top view)", mask * 255)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        idx += 1
        ok, frame = cap.read()

    cap.release()
    out.release()
    log.close()
    cv2.destroyAllWindows()
    print(f"count={count} frames={idx} avg_fps={idx / (time.monotonic() - start):.1f}")


if __name__ == "__main__":
    main()
