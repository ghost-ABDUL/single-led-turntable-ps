"""기존 PS 코드에서 그대로 가져온 함수 (ps_run.py, led_calib.py)"""
import cv2
import numpy as np


def frankot_chellappa(gx, gy):
    """기울기장 → 높이 (FFT 적분, 경계 반사 확장)"""
    H, W = gx.shape
    gx2 = np.block([[gx, -gx[:, ::-1]], [gx[::-1, :], -gx[::-1, ::-1]]])
    gy2 = np.block([[gy, gy[:, ::-1]], [-gy[::-1, :], -gy[::-1, ::-1]]])
    H2, W2 = gx2.shape
    wx = np.fft.fftfreq(W2) * 2 * np.pi
    wy = np.fft.fftfreq(H2) * 2 * np.pi
    WX, WY = np.meshgrid(wx, wy)
    denom = WX ** 2 + WY ** 2
    denom[0, 0] = 1.0
    Z = (-1j * WX * np.fft.fft2(gx2) - 1j * WY * np.fft.fft2(gy2)) / denom
    Z[0, 0] = 0
    return np.real(np.fft.ifft2(Z))[:H, :W]


def find_highlight(gray, circle, inner=0.92):
    """볼 영역 안 가장 밝은 blob의 가중 중심 (포화돼도 OK)"""
    cx, cy, r = circle
    h, w = gray.shape
    Y, X = np.ogrid[:h, :w]
    disk = (X - cx) ** 2 + (Y - cy) ** 2 <= (inner * r) ** 2
    k = max(3, int(r / 60)) | 1
    img = cv2.GaussianBlur(gray, (k, k), 0).astype(np.float64)
    img[~disk] = 0
    mx = img.max()
    if mx < 30:
        return None
    m = (img >= 0.95 * mx).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return None
    big = 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])
    ys, xs = np.where(lab == big)
    wts = img[ys, xs]
    return float((xs * wts).sum() / wts.sum()), float((ys * wts).sum() / wts.sum())
