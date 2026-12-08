"""원판 테두리 검출 + 반경 고정 원 피팅 (RANSAC)"""
import cv2, numpy as np
from step1_angles import fit_circle
T = np.radians(np.arange(0, 360, .5)); rr = np.arange(470, 600.)

def rim_points(im, c):
    L = np.log(cv2.GaussianBlur(im.astype(np.float32), (0, 0), 2.5) + 1.5)
    x = (c[0] + np.outer(np.cos(T), rr)).astype(np.float32); y = (c[1] + np.outer(np.sin(T), rr)).astype(np.float32)
    P = cv2.remap(L, x, y, 1); G = P[:, :-8] - P[:, 8:]        # 안쪽 밝음 → 바깥 어두움
    i = G.argmax(1); ok = G.max(1) > 0.5
    r = rr[i] + 4
    return np.column_stack([c[0] + r*np.cos(T), c[1] + r*np.sin(T)])[ok]

def fit(p, r0=None, tol=2.5, rng=np.random.default_rng(0)):
    best = None
    for _ in range(4000):
        q = p[rng.choice(len(p), 3, replace=False)]
        try: c, r = fit_circle(q)
        except Exception: continue
        if not 515 < r < 550 or (r0 and abs(r - r0) > 4): continue
        m = np.abs(np.hypot(*(p - c).T) - r) < tol
        if best is None or m.sum() > best.sum(): best = m
    q = p[best]; c, r = fit_circle(q)
    if r0:
        for _ in range(30):
            d = q - c; h = np.hypot(*d.T); J = -d / h[:, None]
            c = c - np.linalg.lstsq(J, h - r0, rcond=None)[0]
        r = r0
    return c, r, best.sum()
