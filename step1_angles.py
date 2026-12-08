"""1~3단계: 마커 검출 → 원/타원 피팅 → 프레임별 회전각.   실행: python step1_angles.py
각도 theta 는 영상 좌표(x 오른쪽, y 아래) atan2 기준.
원판이 축에서 흔들리므로 최종 각도는 고정 중심이 아니라 프레임별 테두리 중심 → 마커 방향으로 잰다.
정렬(4단계)은 frame k 의 rim[k] 를 frame 0 의 rim[0] 으로 옮기며 -theta_k 회전."""
import os, re, glob, json
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")   # 원본 bmp 폴더 (data/여기에_원본영상.txt 참고)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
# 세트별: 파일 패턴, 대략적인 회전 중심(px) — 1차 탐색용일 뿐, 이후 피팅값으로 대체
SETS = {
    "empty": ("SAMPLE_20261207183903881_*.bmp", (880, 1115)),
    "big":   ("SAMPLE_20261207184220205_*.bmp", (922, 1045)),
    "small": ("small_object/SAMPLE_20261207185240897_*.bmp", (872, 1170)),
}
R_MARK = 478            # 마커 반경 초기값 (px)
HALF_WIDE, HALF_NARROW = 50, 22
MARK_WIN = 40           # 마커 중심 계산 창 반경
CLOSE_PX = 95           # 마커보다 조금 큰 닫힘 커널


def load_set(name):
    fs = glob.glob(os.path.join(DATA, SETS[name][0]))
    if not fs:
        raise SystemExit(f"원본 영상이 없습니다: {os.path.join(DATA, SETS[name][0])}  → README.md 참고")
    fs.sort(key=lambda f: int(re.search(r"IMG(\d+)", f)[1]))
    return [cv2.imread(f, cv2.IMREAD_GRAYSCALE) for f in fs]


def darkness(img):
    """주변 대비 상대적인 어두움 (로그) — 그림자 속에서도 마커가 같은 정도로 나온다"""
    L = np.log(cv2.GaussianBlur(img.astype(np.float32), (0, 0), 4) + 1.0)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (CLOSE_PX, CLOSE_PX))
    return cv2.morphologyEx(L, cv2.MORPH_CLOSE, k) - L


def detect(D, c, r, half):
    """고리 안에서 가장 뚜렷한 blob 의 중심. 반환 (x, y, 대비, 면적)"""
    Y, X = np.ogrid[:D.shape[0], :D.shape[1]]
    rr = np.hypot(X - c[0], Y - c[1])
    ring = np.abs(rr - r) <= half
    S = np.where(ring, cv2.GaussianBlur(D, (0, 0), 10), 0)
    y, x = np.unravel_index(np.argmax(S), S.shape)
    w = 60
    P = D[y - w:y + w + 1, x - w:x + w + 1]
    m = (P > 0.5 * P[w - 5:w + 6, w - 5:w + 6].mean()).astype(np.uint8)
    _, lab = cv2.connectedComponents(m)
    b = lab == lab[w, w]
    # 옆 물체/그림자 경계로 번진 부분을 빼기 위해 마커 크기 창 안에서 중심을 반복 갱신
    yy, xx = np.mgrid[:2 * w + 1, :2 * w + 1]
    u, v = float(w), float(w)
    for _ in range(20):
        wt = P * b * (np.hypot(xx - u, yy - v) <= MARK_WIN)
        u, v = (xx * wt).sum() / wt.sum(), (yy * wt).sum() / wt.sum()
    return x - w + u, y - w + v, float(S[y, x]), int(b.sum())


def fit_circle(p):
    A = np.column_stack([2 * p, np.ones(len(p))])
    (a, b, c), *_ = np.linalg.lstsq(A, (p ** 2).sum(1), rcond=None)
    return np.array([a, b]), float(np.sqrt(c + a * a + b * b))


def rim_centers(imgs, c):
    import rim
    pts = [rim.rim_points(im, c) for im in imgs]
    r0 = np.median([rim.fit(p)[1] for p in pts])
    return np.array([rim.fit(p, r0)[0] for p in pts]), r0


def measure(name, imgs):
    c, r = np.array(SETS[name][1], float), R_MARK
    Ds = [darkness(im) for im in imgs]
    for half in (HALF_WIDE, HALF_NARROW, HALF_NARROW):
        det = np.array([detect(D, c, r, half) for D in Ds])
        c, r = fit_circle(det[:, :2])
    return det, c, r


def main():
    os.makedirs(OUT, exist_ok=True)
    fig, ax = plt.subplots(2, 3, figsize=(15, 10))
    res = {}
    for j, name in enumerate(SETS):
        imgs = load_set(name)
        det, c, r = measure(name, imgs)
        p = det[:, :2]
        d = p - c
        th = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        th = np.degrees(th - th[0])
        rad = np.hypot(*d.T) - r
        th_fixed = th
        C, rim_r = rim_centers(imgs, c)
        bias = fit_circle(p - C)[0]      # 옆면 두께/원근 때문에 테두리 중심이 일정하게 치우친 양
        C = C + bias
        print(f"  테두리 중심 치우침 보정 ({bias[0]:.1f}, {bias[1]:.1f}) px")
        e = p - C
        th = np.degrees(np.unwrap(np.arctan2(e[:, 1], e[:, 0]))); th -= th[0]
        z = C @ [1, 1j]; A = np.column_stack([np.ones(len(z)), np.exp(1j * np.radians(th))])
        wob = np.abs(z - A @ np.linalg.lstsq(A, z, rcond=None)[0])     # 편심 회전을 뺀 나머지 = 흔들림
        (ex, ey), axes, ang = cv2.fitEllipseDirect(p.astype(np.float32).reshape(-1, 1, 2))
        a, b = max(axes) / 2, min(axes) / 2
        ecc = np.sqrt(1 - (b / a) ** 2)
        print(f"\n[{name}] 중심 ({c[0]:.1f}, {c[1]:.1f})  r={r:.1f}px  반경 잔차 RMS {rad.std():.2f} 최대 {abs(rad).max():.2f}px")
        print(f"  타원 중심 ({ex:.1f}, {ey:.1f}) a={a:.1f} b={b:.1f} 이심률={ecc:.3f} → 기울기 환산 {np.degrees(np.arccos(b/a)):.1f}°")
        print("  k   x       y      theta   dtheta  고정중심theta  r-res  흔들림px")
        for k in range(len(p)):
            print(f"  {k:2d} {p[k,0]:7.1f} {p[k,1]:7.1f} {th[k]:8.2f} {th[k]-th[k-1] if k else 0:7.2f} {th_fixed[k]:9.2f} {rad[k]:9.2f} {wob[k]:7.1f}")
        res[name] = dict(center=c.tolist(), radius=r, theta_deg=th.tolist(), theta_fixed_deg=th_fixed.tolist(), rim=C.tolist(), rim_r=float(rim_r), marker=p.tolist(),
                         ellipse=dict(center=[ex, ey], a=a, b=b, ecc=float(ecc), angle=ang))
        T = []
        for k, im in enumerate(imgs):
            v = cv2.cvtColor((np.clip(im / 60.0, 0, 1) ** 0.5 * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
            cv2.circle(v, tuple(int(t) for t in c), int(r), (0, 160, 0), 2)
            cv2.drawMarker(v, tuple(int(round(t)) for t in c), (0, 255, 255), cv2.MARKER_CROSS, 60, 4)
            cv2.circle(v, tuple(int(round(t)) for t in p[k]), 48, (0, 0, 255), 6)
            v = cv2.resize(v[350:1750, 150:1650], (450, 420), interpolation=cv2.INTER_AREA)
            cv2.putText(v, f"{k}: {th[k]:.1f}", (8, 30), 0, 0.9, (0, 255, 255), 2)
            T.append(v)
        while len(T) % 5: T.append(np.zeros_like(T[0]))
        cv2.imwrite(f"{OUT}/1_marker_{name}.png", np.vstack([np.hstack(T[i:i + 5]) for i in range(0, len(T), 5)]))
        q = ax[0, j]
        t = np.linspace(0, 2 * np.pi, 300)
        q.plot(c[0] + r * np.cos(t), c[1] + r * np.sin(t), "-", c="0.6", label="circle fit")
        q.plot(*p.T, "o", c="C0", ms=5, label="marker"); q.plot(*c, "+", c="C3", ms=14, label="center")
        for k in range(len(p)): q.annotate(str(k), p[k], xytext=(5, 5), textcoords="offset points")
        q.set_aspect("equal"); q.invert_yaxis(); q.legend(loc="center right", fontsize=8)
        q.set_title(f"{name}: residual RMS {rad.std():.2f} px, ecc {ecc:.3f}")
        q = ax[1, j]
        q.hist(np.mod(th, 360), bins=np.arange(0, 361, 15), color="C0", edgecolor="w")
        s = np.sort(np.mod(th, 360)); gap = np.diff(np.r_[s, s[0] + 360]).max()
        q.set_title(f"angle histogram (max gap {gap:.1f} deg)"); q.set_xlabel("theta mod 360 (deg)"); q.set_ylabel("frames")
        q.set_xticks(range(0, 361, 60)); q.set_yticks([0, 1, 2])
    fig.tight_layout(); fig.savefig(f"{OUT}/2_trajectory_angles.png", dpi=90)
    json.dump(res, open(f"{OUT}/angles.json", "w"), indent=1)


if __name__ == "__main__":
    main()
