"""4~8단계: 정렬 → 크롬볼 광원 → 물체 좌표계 광원 → 노멀/알베도 → 깊이.   실행: python step2_ps.py
월드 좌표(mm): 원점=회전 중심(원판 윗면), x 오른쪽, y 위쪽, z 카메라 쪽.
영상 theta 는 y 아래 기준이므로 y 위쪽 좌표에서 물체 회전은 -theta, 물체 좌표계 광원은 l_k = Rz(+theta_k) l."""
import os, sys, cv2, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsqr
import step1_angles as s, align as A
from ps_utils import frankot_chellappa, find_highlight   # 기존 코드 재사용

PX_MM = 22.3                 # 원판 지름 48mm ↔ 테두리 반경 약 536px
CAM_D = 330.0                # 카메라~원판 거리(mm), 블록 원근 배율로 추정한 값
PP = np.array([1024., 1024.])
BALL_R = 8.0
LED_DIST = 153.0             # 회전 중심~LED 거리(mm): 크롬볼 방향 + 빈 원판 밝기 기울기로 추정 (led_distance.py, 실측 불필요)
AMB = 0.10                   # 주변광 / (수평면 직접광)
CHROME = f"{s.DATA}/SAMPLE_20261207185531468_6turntable_one_IMG12.bmp"
SETS = {"small": dict(roi=(660, 990, 1100, 1350), thr=78, ds=2, base=0.0),
        "big":   dict(roi=(200, 380, 1620, 1660), thr=88, ds=5, base=24.0)}


def chrome_light():
    im = cv2.imread(CHROME, 0)
    if im is None:
        raise SystemExit(f"원본 영상이 없습니다: {CHROME}  → README.md 참고")
    # 볼 중심: 안쪽 회색 원(위쪽 환경의 반사)의 중심. 볼 반지름은 치수에서 환산
    g = cv2.GaussianBlur(im.astype(np.float32), (0, 0), 1.5); c = np.array([981., 997.])
    T = np.radians(np.r_[np.arange(-40, 40, 2), np.arange(140, 220, 2)]); r = np.arange(105, 135)
    for _ in range(3):
        p = np.array([g[(c[1] + r*np.sin(t)).astype(int), (c[0] + r*np.cos(t)).astype(int)] for t in T])
        e = r[(p[:, :-4] - p[:, 4:]).argmax(1)] + 2
        c, rin = s.fit_circle(np.column_stack([c[0] + e*np.cos(T), c[1] + e*np.sin(T)]))
    R = BALL_R * PX_MM * CAM_D / (CAM_D - BALL_R)
    hl = np.array(find_highlight(im, (c[0], c[1], 115)))
    n = np.array([hl[0] - c[0], -(hl[1] - c[1])]) / R
    n = np.array([*n, np.sqrt(1 - n @ n)])
    M = (CAM_D - BALL_R) / CAM_D                                  # 볼 위치에서의 시선 벡터
    ball_xy = (c - PP) / PX_MM * M * [1, -1]
    v = np.array([*(-ball_xy), CAM_D - BALL_R]); v /= np.linalg.norm(v)
    l = 2 * (n @ v) * n - v
    print(f"크롬볼: 중심 ({c[0]:.1f},{c[1]:.1f}) 안쪽원 r={rin:.1f} 볼 R={R:.0f}px 하이라이트 ({hl[0]:.1f},{hl[1]:.1f})")
    print(f"  l = {np.round(l,3)}  고도각 {np.degrees(np.arcsin(l[2])):.1f}°  방위각(영상) {np.degrees(np.arctan2(-l[1], l[0])):.1f}°")
    return l, np.array([*ball_xy, BALL_R]) + BALL_R * n           # 방향, 하이라이트 점(영상 중심 기준 mm)


def led_position(l, X, c0):
    X = X - np.array([*((c0 - PP) / PX_MM * [1, -1]), 0])         # 회전 중심 원점으로
    b = X @ l
    return X + (-b + np.sqrt(b*b - X @ X + LED_DIST**2)) * l


def rz(t): return np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])


def solve(I, th, XY, h, P, near=True, amb=AMB, sign=1):
    """I (K,M) 밝기, XY (M,2) mm(높이 0 환산), h (M,) 높이. 반환 노멀, 알베도, 사용 프레임 수"""
    X = np.column_stack([XY * ((CAM_D - h) / CAM_D)[:, None], h])
    Pk = np.array([rz(sign * np.radians(t)) @ P for t in th])
    d = Pk[:, None] - (X if near else 0 * X)
    r = np.linalg.norm(d, axis=2, keepdims=True)
    L = d / r * (LED_DIST / r) ** 2                               # 방향 × 거리 감쇠
    flat = P[2] / LED_DIST
    n = np.tile([0, 0, 1.], (I.shape[1], 1)); rho = np.median(I, 0)
    for _ in range(12):
        J = I - amb * flat * rho * (1 + n[:, 2]) / 2
        w = (I < 250) & (J > 0.12 * J.max(0))                     # 포화 / 그림자 제외
        G = np.einsum("km,kmi,kmj->mij", w * 1., L, L) + 1e-6 * np.eye(3)
        g = np.linalg.solve(G, np.einsum("km,km,kmi->mi", w * 1., J, L)[..., None])[..., 0]
        rho = np.linalg.norm(g, axis=1) + 1e-9; n = g / rho[:, None]
    return n, rho, w.sum(0)


def slopes(n, mask):
    """노멀 → 영상 격자 기울기 dz/dcol, dz/drow (무차원)"""
    nz = np.maximum(n[:, 2], 0.15)
    gx = np.zeros(mask.shape); gy = np.zeros(mask.shape)
    gx[mask] = -n[:, 0] / nz; gy[mask] = n[:, 1] / nz
    return gx, gy


def integrate_masked(gx, gy, mask):
    """마스크 안에서만 최소자승 적분 (바깥을 평면으로 가정하지 않음)"""
    idx = -np.ones(mask.shape, int); idx[mask] = np.arange(mask.sum()); R, C, V, b = [], [], [], []; k = 0
    for g, a, c in ((gx, np.s_[:, :-1], np.s_[:, 1:]), (gy, np.s_[:-1], np.s_[1:])):
        m = mask[a] & mask[c]; i, j = idx[a][m], idx[c][m]; q = np.arange(k, k + len(i)); k += len(i)
        R += [q, q]; C += [i, j]; V += [-np.ones(len(i)), np.ones(len(i))]; b.append(((g[a] + g[c]) / 2)[m])
    z = np.zeros(mask.shape)
    z[mask] = lsqr(coo_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), (k, mask.sum())), np.concatenate(b), atol=1e-8, btol=1e-8, iter_lim=4000)[0]
    return z


class Data:
    def __init__(self, name):
        o = SETS[name]; self.name, self.ds, self.base = name, o["ds"], o["base"]
        self.th, C = A.poses(name); self.c0 = C[0]; x0, y0, x1, y1 = o["roi"]
        al = A.align(s.load_set(name), self.th, C)[:, y0:y1, x0:x1]
        self.full = al; f = self.ds; H, W = (y1 - y0) // f, (x1 - x0) // f
        self.I = al[:, :H*f, :W*f].reshape(len(al), H, f, W, f).mean((2, 4))
        m = (self.I.max(0) > o["thr"]).astype(np.uint8)
        _, lab, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)))
        m = (lab == 1 + st[1:, 4].argmax()).astype(np.uint8)
        self.mask = cv2.erode(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)), np.ones((3, 3), np.uint8)) > 0
        r, c = np.nonzero(self.mask)
        px = np.column_stack([x0 + (c + .5)*f, y0 + (r + .5)*f])
        # 높이 0 환산 좌표 (원근 중심은 영상 중심, 회전 중심을 원점으로)
        self.XY = (px - self.c0) / PX_MM * [1, -1]

    def run(self, P, ks=None, iters=3, **kw):
        ks = np.arange(len(self.th)) if ks is None else ks; I = self.I[:, self.mask][ks]
        h = np.full(I.shape[1], self.base)
        for i in range(iters):
            n, rho, cnt = solve(I, self.th[ks], self.XY, h, P, **kw)
            if i < iters - 1:
                z = integrate_masked(*slopes(n, self.mask), self.mask) * self.ds / PX_MM
                h = z[self.mask]; h = np.clip(h - np.percentile(h, 2), 0, 30) + self.base
        return n, rho, cnt

    def faces(self, n):
        """면 2개로 나눠 대표 노멀, 사이각, 면 내 편차 (능선/테두리 제외)"""
        ax = np.linalg.svd(n[:, :2] - n[:, :2].mean(0), full_matrices=False)[2][0]
        N = np.zeros(self.mask.shape); N[self.mask] = np.where(n[:, :2] @ ax > np.median(n[:, :2] @ ax * 0 + (n[:, :2] @ ax).mean()), 1, -1)
        out = []
        for q in (1, -1):
            m = cv2.erode((N == q).astype(np.uint8), np.ones((13, 13), np.uint8))[self.mask] > 0
            f = n[m].mean(0); f /= np.linalg.norm(f)
            out.append((f, np.degrees(np.arccos(np.clip(n[m] @ f, -1, 1))).mean(), m))
        a, b = out
        return out, 180 - np.degrees(np.arccos(a[0] @ b[0]))


def describe(n): return f"기울기 {np.degrees(np.arccos(n[2])):.1f}° 방위(영상) {np.degrees(np.arctan2(-n[1], n[0])):.0f}°"


def main():
    l, X = chrome_light(); res = {}
    for name in SETS:
        D = Data(name); P = led_position(l, X, D.c0)
        print(f"\n[{name}] LED 위치(mm) {np.round(P,0)}  회전중심 기준 고도각 {np.degrees(np.arcsin(P[2]/LED_DIST)):.1f}°  픽셀 {D.mask.sum()}")
        for lab, kw in (("근거리 + 주변광", {}), ("근거리, 주변광 0", dict(amb=0)), ("평행광 + 주변광", dict(near=False)),
                        ("평행광, 주변광 0 (원래 계획)", dict(near=False, amb=0)), ("근거리 + 주변광, theta 부호 반대", dict(sign=-1))):
            n, rho, cnt = D.run(P, **kw); f, dih = D.faces(n)
            print(f"  {lab}: 두 면 사이각 {dih:.1f}° | {describe(f[0][0])} / {describe(f[1][0])} | 면내 편차 {f[0][1]:.1f}/{f[1][1]:.1f}° | 사용 프레임 {cnt.min()}~{cnt.max()}")
            if not kw: res[name] = (D, P, n, rho, cnt)
        D, P, n, rho, cnt = res[name]
        gx, gy = slopes(n, D.mask); k = D.ds / PX_MM
        z = integrate_masked(gx, gy, D.mask) * k; z -= np.percentile(z[D.mask], 2)
        fc = frankot_chellappa(gx, gy) * k; fc -= np.percentile(fc[D.mask], 2)
        print(f"  높이 범위: 마스크 적분 {np.percentile(z[D.mask],99):.1f} mm, Frankot-Chellappa {np.percentile(fc[D.mask],99):.1f} mm")
        np.savez_compressed(f"{s.OUT}/{name}_result.npz", normal=n, albedo=rho, mask=D.mask, height_mm=z, height_fc_mm=fc, mm_per_px=k)
        v = [(np.clip(i / 140, 0, 1) ** .6 * 255).astype(np.uint8) for i in D.full[[0, 3, 6, 9, 12]]]
        cv2.imwrite(f"{s.OUT}/3_aligned_{name}.png", cv2.resize(np.hstack(v), None, fx=min(1, 2200/np.hstack(v).shape[1]), fy=min(1, 2200/np.hstack(v).shape[1]), interpolation=cv2.INTER_AREA))
        img = lambda a, fill=np.nan: (lambda o: (o.__setitem__(D.mask, a), o)[1])(np.full(D.mask.shape + a.shape[1:], fill, float))
        fig = plt.figure(figsize=(17, 4.2)); E = [0, D.mask.shape[1]*k, D.mask.shape[0]*k, 0]
        for i, (a, t, c) in enumerate(((img((n + 1) / 2, 1.), "normal map", None), (img(rho), "albedo (DN)", "gray"), (np.where(D.mask, z, np.nan), "height, masked LSQ (mm)", "viridis"), (np.where(D.mask, fc, np.nan), "height, Frankot-Chellappa (mm)", "viridis"))):
            q = fig.add_subplot(1, 5, i + 1); h = q.imshow(np.clip(a, 0, 1) if c is None else a, cmap=c, extent=E, vmin=0 if c == "gray" else None); q.set_title(t, fontsize=10); q.set_xlabel("mm")
            if c: fig.colorbar(h, ax=q, fraction=.04)
        q = fig.add_subplot(155, projection="3d"); yy, xx = np.mgrid[:z.shape[0], :z.shape[1]] * k
        q.plot_surface(xx, -yy, np.where(D.mask, z, np.nan), cmap="viridis", rcount=90, ccount=90); q.set_box_aspect((np.ptp(xx), np.ptp(yy), np.nanmax(z[D.mask]))); q.view_init(35, -60)
        fig.tight_layout(); fig.savefig(f"{s.OUT}/4_result_{name}.png", dpi=100); plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4)); print("\nK별 (전체 13장 결과 대비 평균 각도 차이 / 두 면 사이각)")
    for name, (D, P, n, *_ ) in res.items():
        Ks = [3, 4, 6, 8, 10, 13]; e, dd, sd = [], [], []
        for K in Ks:
            q = []
            for off in range(1 if K == 13 else 4):
                ks = np.unique((np.round(np.arange(K) * 13 / K).astype(int) + off) % 13)
                m = D.run(P, ks, iters=2)[0]; q.append((np.degrees(np.arccos(np.clip((m * n).sum(1), -1, 1))).mean(), D.faces(m)[1]))
            q = np.array(q); e.append(q[:, 0].mean()); dd.append(q[:, 1].mean()); sd.append(q[:, 1].std())
        print(f"  {name}: " + "  ".join(f"K={K}: {a:.1f}°/{b:.1f}±{c:.1f}°" for K, a, b, c in zip(Ks, e, dd, sd)))
        ax[0].plot(Ks, e, "o-", label=name); ax[1].errorbar(Ks, dd, sd, fmt="o-", capsize=3, label=name)
    ax[1].axhline(90, c="0.6", ls="--", lw=1); ax[0].set_ylabel("mean angular difference vs K=13 (deg)"); ax[1].set_ylabel("angle between two faces (deg)")
    for q in ax: q.set_xlabel("number of frames K"); q.legend()
    ax[0].set_ylim(0); fig.tight_layout(); fig.savefig(f"{s.OUT}/5_error_vs_K.png", dpi=100)


if __name__ == "__main__":
    main()
