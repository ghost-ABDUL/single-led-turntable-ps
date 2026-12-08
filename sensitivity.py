"""가정값(주변광, LED 거리, 고도각)에 따른 두 면 사이각 변화 + 주변광 실측"""
import numpy as np, cv2
import step1_angles as s, step2_ps as p
I = np.array(s.load_set("small")).astype(float); I = np.array([cv2.GaussianBlur(i, (0, 0), 2) for i in I]); med = np.median(I, 0)
Y, X = np.ogrid[:2048, :2048]; r = np.hypot(X - 870.6, Y - 1158.7)
for a, b in ((170, 200), (200, 230), (230, 260)):
    m = (r > a) & (r < b) & (Y < 1158) & (med > 25)          # LED 반대쪽, 홈이 아닌 밝은 띠
    q = (I.min(0) / med)[m]; print(f"원판 그림자/평상시 밝기 (반경 {a}-{b}px): 하위 5% {np.percentile(q,5):.2f}  25% {np.percentile(q,25):.2f}  중앙 {np.median(q):.2f}")
p.LED_DIST = 145.
l, Xh = p.chrome_light(); D = {n: p.Data(n) for n in p.SETS}
b = D["big"]; v = np.sort(b.I[:, b.mask], 0); print("큰 블록 픽셀별 가장 어두운 1~5번째 프레임 중앙값:", np.median(v[:5], 1).round(1), " 최대", np.median(v[-1]).round(1))
def show(t, name, P, **k):
    n, *_ = D[name].run(P, **k); f, d = D[name].faces(n); print(f"  {t}: {d:.1f}°  (기울기 {np.degrees(np.arccos(f[0][0][2])):.1f}/{np.degrees(np.arccos(f[1][0][2])):.1f})")
for n in D:
    print(f"[{n}]"); show("크롬볼 방향 그대로, 평행광, 주변광 0 (블록 가정 미사용)", n, l * p.LED_DIST, near=False, amb=0)
    for a in (0, .05, .1, .2, .3, .4): show(f"근거리 145mm, 주변광 {a}", n, p.led_position(l, Xh, D[n].c0), amb=a)
    for d in (120, 145, 170, 200, 300):
        p.LED_DIST = float(d); show(f"LED 거리 {d}mm, 주변광 0.1", n, p.led_position(l, Xh, D[n].c0))
    p.LED_DIST = 145.
    for de in (-3, 3):
        e = np.arcsin(l[2]) + np.radians(de); h = l[:2] / np.hypot(*l[:2]); show(f"크롬볼 고도각 {de:+d}°", n, p.led_position(np.array([*(h*np.cos(e)), np.sin(e)]), Xh, D[n].c0))
b.I = np.maximum(b.I - 24, 0); print("[big] 자기그림자 밝기 24 DN을 실측 주변광으로 뺀 경우")
show("근거리 145mm", "big", p.led_position(l, Xh, b.c0), amb=0); show("크롬볼 방향 그대로, 평행광", "big", l * 145, near=False, amb=0)
b.base = 0.; show("근거리 145mm, 블록 밑면 높이 0 가정", "big", p.led_position(l, Xh, b.c0), amb=0)
