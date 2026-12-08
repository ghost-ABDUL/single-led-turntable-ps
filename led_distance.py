"""실측·블록 가정 없이 LED 거리 추정: 크롬볼 광선 위에서, 평평한 원판의 밝기 기울기를 설명하는 거리를 찾는다"""
import numpy as np
from scipy.optimize import minimize_scalar
import step1_angles as s, step2_ps as p

def samples(name, c, radii):
    I = np.median(np.array(s.load_set(name)), 0); o = []
    for r in radii:
        for d in np.radians(np.arange(0, 360, 10)):
            x, y = (c + r*np.array([np.cos(d), np.sin(d)])).astype(int); o.append((x, y, np.median(I[y-6:y+7, x-6:x+7])))
    return np.array(o)

def fit(q, c, l, Xh, amb):
    X = np.column_stack([(q[:, :2] - c) / p.PX_MM * [1, -1], np.zeros(len(q))])
    def f(d, full=False):
        p.LED_DIST = d; P = p.led_position(l, Xh, c); r = np.linalg.norm(P - X, axis=1)
        m = P[2] / r**3; m = m / m.mean() + amb; k = (m @ q[:, 2]) / (m @ m); e = q[:, 2] - k*m
        return (e.std(), P) if full else (e**2).sum()
    d = minimize_scalar(f, bounds=(50, 1500), method="bounded").x; return d, *f(d, True)

if __name__ == "__main__":
    l, Xh = p.chrome_light()
    for name, c in (("empty", (879.5, 1112.1)), ("small", (870.6, 1158.7))):
        c = np.array(c)
        for R in ((440, 460, 480), (440,), (480,)):
            q = samples(name, c, R)
            for a in (0, .1, .17):
                d, e, P = fit(q, c, l, Xh, a); print(f"{name} 반경{R} 주변광 {a}: 거리 {d:.0f} mm (고도각 {np.degrees(np.arcsin(P[2]/d)):.1f}°) 잔차 {e:.2f} DN / 평균 {q[:,2].mean():.0f}")
    D = p.Data("small")
    for d in (90, 105, 120, 145, 170, 200):
        p.LED_DIST = float(d); n, *_ = D.run(p.led_position(l, Xh, D.c0)); print("small 사이각, 거리", d, "→ %.1f°" % D.faces(n)[1])
