"""각도 독립 검증 (마커 미사용): 원판 무늬의 극좌표 정합(empty, small) / 블록 능선 방향(big)"""
import json, cv2, numpy as np
import step1_angles as s
R = json.load(open(f"{s.OUT}/angles.json"))
NT = 3600

def polar(im, c, r0, r1):
    t = np.arange(NT) * 2 * np.pi / NT; r = np.arange(r0, r1, 2)
    mx = (c[0] + np.outer(np.cos(t), r)).astype(np.float32); my = (c[1] + np.outer(np.sin(t), r)).astype(np.float32)
    return cv2.remap(cv2.GaussianBlur(im.astype(np.float32), (0, 0), 2), mx, my, cv2.INTER_LINEAR)

def texture(name):
    c = R[name]["center"]
    P = np.log(np.array([polar(im, c, 250, 430) for im in s.load_set(name)]) + 2)
    P -= np.median(P, 0)                       # 카메라에 고정된 조명/홈 무늬 제거
    P -= P.mean(1, keepdims=True)
    F = np.fft.fft(P, axis=1)
    F[:, :4] = 0; F[:, -3:] = 0                # 편심에 의한 1~3차 성분 제거
    n = len(P); D = np.zeros((n, n)); th = np.array(R[name]["theta_deg"])
    for i in range(n):
        for j in range(i):
            cc = np.fft.ifft((F[i] * F[j].conj()).sum(1)).real
            pred = (th[i] - th[j]) * 10
            w = np.arange(-60, 61); v = cc[(np.round(pred).astype(int) + w) % NT]
            D[i, j] = (np.round(pred) + w[np.argmax(v)]) / 10 - (th[i] - th[j])
    e = (D - D.T).sum(1) / n
    return e - e.mean()

def ridge(name):
    c = R[name]["center"]; th = np.array(R[name]["theta_deg"]); out = []
    ims = [np.log(cv2.GaussianBlur(i.astype(np.float32), (0, 0), 3) + 2) for i in s.load_set(name)]
    u, v = np.meshgrid(np.arange(-200, 201, 2), np.arange(-260, 261, 4))
    def score(im, a):
        a = np.radians(a)
        p = cv2.remap(im, (c[0] + u*np.cos(a) - v*np.sin(a)).astype(np.float32), (c[1] + u*np.sin(a) + v*np.cos(a)).astype(np.float32), 1).mean(0)
        g = np.abs(p[6:] - p[:-6]); return g.max()
    base = None
    for k, im in enumerate(ims):
        A = np.arange(-90, 90, .5) if k == 0 else base + th[k] + np.arange(-6, 6.01, .1)
        S = [score(im, a) for a in A]; a = A[int(np.argmax(S))]
        if k == 0:
            A = a + np.arange(-1, 1.01, .1); a = A[int(np.argmax([score(im, x) for x in A]))]; base = a
        out.append(a - base - th[k])
    out = np.array(out); return out - np.median(out)

for n in s.SETS:
    e = ridge(n) if n == "big" else texture(n)
    print(n, "indep - marker (deg):", np.round(e, 2), "RMS %.2f" % e.std())
