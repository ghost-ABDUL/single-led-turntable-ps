"""논문용 그림 생성 → paper_figures/ (PNG 600dpi + PDF).   실행: python paper_figures.py"""
import os, re, json, cv2, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
import step1_angles as s, align as A, step2_ps as p, led_distance as ld

F = os.path.join(os.path.dirname(os.path.abspath(__file__)), "paper_figures"); PN = F + "/panels"; os.makedirs(PN, exist_ok=True)
BL, OR, INK, GR = "#2a78d6", "#eb6834", "#222222", "#8a8a8a"
plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.linewidth": .6, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 8, "legend.frameon": False,
                     "xtick.major.width": .6, "ytick.major.width": .6, "lines.linewidth": 1.4, "pdf.fonttype": 42, "axes.edgecolor": INK, "text.color": INK})
W1, W2 = 3.35, 6.9           # 1단 85mm, 2단 175mm
J = json.load(open(f"{s.OUT}/angles.json"))

def save(fig, n):
    fig.savefig(f"{F}/{n}.png", dpi=600, bbox_inches="tight", pad_inches=.03); fig.savefig(f"{F}/{n}.pdf", dpi=600, bbox_inches="tight", pad_inches=.03); plt.close(fig); print(n)
def lab(ax, t, c=INK): ax.text2D(0, 1.0, t, transform=ax.transAxes, fontsize=9, weight="bold") if hasattr(ax, "text2D") else ax.set_title(t, loc="left", fontsize=9, weight="bold", color=c)
def tone(a, mx, g=.55): return np.clip(a / mx, 0, 1) ** g
def show(ax, a, **k): h = ax.imshow(a, **({"cmap": "gray", "vmin": 0, "vmax": 1} | k)); ax.set_xticks([]); ax.set_yticks([]); [v.set_visible(False) for v in ax.spines.values()]; return h
def bar(ax, mm, px_mm, H, W, c="w"):
    ax.plot([W*.06, W*.06 + mm*px_mm], [H*.94]*2, c=c, lw=2, solid_capstyle="butt"); ax.text(W*.06 + mm*px_mm/2, H*.915, f"{mm} mm", color=c, ha="center", va="bottom", fontsize=7)
def arrow(ax, a, b, c=INK, **k): ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=8, color=c, lw=1.2, shrinkA=0, shrinkB=0, **k))

l, Xh = p.chrome_light(); D = p.Data("small"); P = p.led_position(l, Xh, D.c0); n, rho, cnt = D.run(P); k = D.ds / p.PX_MM
Z = np.load(f"{s.OUT}/small_result.npz")["height_mm"]; small, empty, big = (s.load_set(q) for q in ("small", "empty", "big"))
crop = np.s_[590:1730, 300:1440]
def img(a, fill=np.nan): o = np.full(D.mask.shape + a.shape[1:], fill, float); o[D.mask] = a; return o

# 1 개념도
fig = plt.figure(figsize=(W2, 2.7)); ax = fig.add_subplot(121); ax.set_xlim(-6, 6); ax.set_ylim(-1.8, 6.6); ax.set_aspect("equal"); ax.axis("off"); lab(ax, "(a)")
ax.add_patch(Rectangle((-.45, -1.2), .9, 1, fc="#d5d5d5", ec=INK, lw=.7)); ax.add_patch(Ellipse((0, 0), 6, 1.3, fc="#eeeeee", ec=INK, lw=.8)); ax.add_patch(Circle((2.45, -.1), .12, fc=INK))
ax.add_patch(Polygon([(-1, -.1), (0, 1.0), (1, -.1)], fc="#bcd3ee", ec=INK, lw=.8)); ax.plot([0, 0], [-1.7, 2.3], ls="-.", c=GR, lw=.7)
ax.add_patch(FancyArrowPatch((-.8, 1.75), (.8, 1.75), connectionstyle="arc3,rad=.45", arrowstyle="-|>", mutation_scale=8, color=INK, lw=1)); ax.text(1.0, 1.75, r"$\theta_k$", fontsize=9, va="center")
ax.add_patch(Rectangle((-.6, 5.3), 1.2, .9, fc="#555555", ec=INK)); ax.add_patch(Rectangle((-.35, 4.9), .7, .4, fc="#999999", ec=INK)); ax.text(.8, 5.7, "Camera (fixed)", va="center")
ax.add_patch(Circle((-4.2, 4.6), .28, fc=OR, ec=INK, lw=.7)); arrow(ax, (-3.95, 4.3), (-.85, .75), OR); ax.text(-4.2, 5.1, "Single LED (fixed)", ha="center")
ax.text(2.75, -.75, "Marker", va="center"); ax.text(-3.1, -.75, "Turntable", ha="right", va="center"); ax.text(1.15, .75, "Object")
ax = fig.add_subplot(122, projection="3d"); lab(ax, "(b)"); t = np.linspace(0, 2*np.pi, 100); ax.plot(np.cos(t)*.95, np.sin(t)*.95, 1.25, c=GR, lw=.6)
for i, th in enumerate(D.th):
    q = p.rz(np.radians(th)) @ P; q = q / np.hypot(*q[:2]) * .95; q[2] = 1.25; c = OR if i == 0 else BL
    ax.plot(*np.column_stack([q, q*.28]), c=c, lw=.8, alpha=1 if i == 0 else .6); ax.scatter(*q, c=c, s=20, edgecolors="w", linewidths=.4, depthshade=False)
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
a, b, h = .22, .16, .2; ax.add_collection3d(Poly3DCollection([[(-a, -b, 0), (0, -b, h), (0, b, h), (-a, b, 0)], [(a, -b, 0), (0, -b, h), (0, b, h), (a, b, 0)], [(-a, -b, 0), (0, -b, h), (a, -b, 0)]], fc="#bcd3ee", ec=INK, lw=.6))
ax.set_axis_off(); ax.set_box_aspect((1, 1, .65), zoom=1.35); ax.view_init(24, -60); ax.text2D(.5, .02, "Object frame: 13 virtual lights from one LED", transform=ax.transAxes, ha="center")
save(fig, "fig01_concept")

# 2 처리 흐름
fig, ax = plt.subplots(figsize=(W2, .95)); ax.set_xlim(0, 60); ax.set_ylim(0, 8); ax.axis("off")
for i, q in enumerate(("Capture\n(continuous\nrotation)", "Marker\ndetection", r"Center and" "\n" r"angle $\theta_k$", "Inverse\nrotation", "Virtual lights\n" r"$R_z(\theta_k)\,\mathbf{l}$", "Least squares\nfor normals", "Depth\nintegration")):
    x = .2 + i*8.6; ax.add_patch(FancyBboxPatch((x, 1.2), 7.2, 5.6, boxstyle="round,pad=0,rounding_size=.6", fc="#eaf2fc", ec=BL, lw=.8)); ax.text(x + 3.6, 4, q, ha="center", va="center", fontsize=6.8)
    if i: arrow(ax, (x - 1.3, 4), (x - .1, 4))
save(fig, "fig02_pipeline")

# 3 촬영 영상
ch = cv2.imread(p.CHROME, 0); fig, ax = plt.subplots(1, 3, figsize=(W2, 2.4))
for q, im, t in zip(ax, (tone(empty[0][crop], 70), tone(small[0][crop], 140), tone(ch[760:1240, 740:1220], 120)), "abc"): show(q, im); lab(q, f"({t})"); bar(q, 10 if t != "c" else 5, p.PX_MM, *im.shape)
fig.tight_layout(w_pad=.5); save(fig, "fig03_captured_images")

# 4 마커 검출
r = J["small"]; mk = np.array(r["marker"]); c = np.array(r["center"]); fig, ax = plt.subplots(2, 4, figsize=(W2, 3.6))
for q, i in zip(ax.flat, (0, 2, 4, 5, 7, 9, 11, 12)):
    show(q, tone(small[i][crop], 100)); o = np.array([300, 590]); q.add_patch(Circle(mk[i] - o, 50, fill=False, ec=OR, lw=1.3)); q.add_patch(Circle(c - o, r["radius"], fill=False, ec=BL, lw=.6, ls="--")); q.plot(*(c - o), "+", c=BL, ms=7)
    q.text(20, 1115, rf"$k$={i}, $\theta$={abs(r['theta_fixed_deg'][i]):.1f}°", color="w", fontsize=7, bbox=dict(fc="k", ec="none", pad=1.2))
fig.tight_layout(pad=.3); save(fig, "fig04_marker_detection")

# 5 궤적 / 각도
th = -np.array(r["theta_fixed_deg"]); K = np.arange(13); fig, ax = plt.subplots(1, 3, figsize=(W2, 2.3)); t = np.linspace(0, 2*np.pi, 300); R0 = r["radius"]
ax[0].plot(c[0] + R0*np.cos(t), c[1] + R0*np.sin(t), c=GR, lw=1, label="Circle fit"); ax[0].plot(*mk.T, "o", c=BL, ms=4, label="Marker"); ax[0].plot(*c, "+", c=OR, ms=9, label="Center"); ax[0].set_aspect("equal"); ax[0].invert_yaxis()
ax[0].legend(loc="center", fontsize=6.5, bbox_to_anchor=(.5, .7)); ax[0].set_xlabel("x (px)"); ax[0].set_ylabel("y (px)")
ax[1].plot(K, th, "o-", c=BL, ms=4); ax[1].set_xlabel("Frame k"); ax[1].set_ylabel("Rotation angle (deg)"); ax[1].set_yticks(range(0, 361, 90))
ax[2].plot(K[1:], np.diff(th), "o-", c=BL, ms=4); ax[2].axhline(np.diff(th).mean(), c=GR, lw=.8, ls="--"); ax[2].set_ylim(26, 30); ax[2].set_xticks(range(0, 13, 3)); ax[2].set_xlabel("Frame k"); ax[2].set_ylabel("Angle step (deg)"); ax[2].text(12, np.diff(th).mean() + .9, f"mean {np.diff(th).mean():.1f}°", ha="right", fontsize=7)
[lab(q, f"({t})") for q, t in zip(ax, "abc")]; fig.tight_layout(); save(fig, "fig05_trajectory_angle")

# 6 회전축 흔들림 보정 (큰 블록, 능선 방향 기준)
import check_angles as ca
e = ca.ridge("big"); R = J["big"]; ef = e + np.array(R["theta_deg"]) - np.array(R["theta_fixed_deg"]); ef -= np.median(ef); fig, ax = plt.subplots(figsize=(W1, 2.2))
ax.axhline(0, c=GR, lw=.6); ax.plot(K, ef, "s--", c=OR, ms=4, label=f"Fixed center (SD {ef.std():.1f}°)"); ax.plot(K, e, "o-", c=BL, ms=4, label=f"Per-frame disc center (SD {e.std():.1f}°)")
ax.set_xlabel("Frame k"); ax.set_ylabel("Difference from\nridge angle (deg)"); ax.legend(fontsize=6.8, loc="lower center", bbox_to_anchor=(.5, 1)); save(fig, "fig06_wobble_correction")

# 7 크롬볼
cb = np.array([981.1, 996.0]); hl = np.array([983.7, 1058.4]); o = np.array([740, 760]); fig, ax = plt.subplots(1, 2, figsize=(W2*.75, 2.5)); show(ax[0], tone(ch[760:1240, 740:1220], 120)); lab(ax[0], "(a)")
ax[0].add_patch(Circle(cb - o, 183, fill=False, ec=BL, lw=1, ls="--")); ax[0].plot(*(cb - o), "+", c=BL, ms=8); ax[0].plot(*(hl - o), "x", c=OR, ms=6, mew=1.5); ax[0].text(12, 40, "Ball outline from known diameter", color="w", fontsize=6.5); bar(ax[0], 5, p.PX_MM, 480, 480)
q = ax[1]; lab(q, "(b)"); q.set_aspect("equal"); q.axis("off"); q.set_xlim(-1.6, 2.6); q.set_ylim(-1.2, 2.6); q.add_patch(Circle((0, 0), 1, fc="#eeeeee", ec=INK, lw=.8)); el = np.arcsin(l[2]); z = (np.pi/2 - el)/2; h = np.array([np.sin(z), np.cos(z)])
for d, L, cc, t in ((np.array([0, 1.]), 1.2, GR, "View v"), (h, 1.55, BL, "Normal n"), (np.array([np.cos(el), np.sin(el)]), 1.6, OR, "Light l")): arrow(q, h, h + d*L, cc); q.text(*(h + d*(L + .12)), t, ha="right" if cc == GR else "center" if cc == BL else "left", va="bottom", fontsize=7.5)
q.plot([h[0], 2.1], [h[1]]*2, c=GR, lw=.6, ls=":"); q.text(1.05, h[1] + .12, f"{np.degrees(el):.1f}°", fontsize=7.5); q.plot(*h, "o", c=INK, ms=3); fig.tight_layout(); save(fig, "fig07_chrome_ball_light")

# 8 가상 광원 분포
fig = plt.figure(figsize=(W1*.85, 2.7)); ax = fig.add_subplot(projection="polar"); V = np.array([p.rz(np.radians(q)) @ P for q in D.th]); az = np.arctan2(V[:, 1], V[:, 0]); ze = np.degrees(np.arccos(V[:, 2] / p.LED_DIST)); ax.plot(az, ze, "o", c=BL, ms=5); ax.plot(az[0], ze[0], "o", c=OR, ms=6)
for i in (0, 4, 8, 12): ax.annotate(f"k={i}", (az[i], ze[i] + 11), ha="center", va="center", fontsize=7)
ax.set_rlim(0, 60); ax.set_rticks([20, 40, 60]); ax.set_yticklabels(["20°", "40°", ""], fontsize=6.5, color=GR); ax.grid(lw=.4, c="#cccccc"); ax.tick_params(labelsize=7); save(fig, "fig08_virtual_lights")

# 9 정렬 전/후
fig, ax = plt.subplots(2, 5, figsize=(W2, 2.75)); al = A.align(small, *A.poses("small")); z = np.s_[940:1380, 650:1090]
for j, i in enumerate((0, 3, 6, 9, 12)):
    show(ax[0, j], tone(small[i][z], 140)); show(ax[1, j], tone(al[i][z], 140)); ax[0, j].set_title(f"k={i}")
ax[0, 0].set_ylabel("Captured"); ax[1, 0].set_ylabel("Aligned"); fig.tight_layout(pad=.3); save(fig, "fig09_alignment")

# 10 밝기 곡선: 측정 vs 복원된 노멀의 모델 예측
fs, dih = D.faces(n); idx = np.column_stack(np.nonzero(D.mask)); fig, ax = plt.subplots(figsize=(W1, 2.2)); T = np.linspace(-345, 5, 200)
for (f, _, m), cc, mk_, t in zip(sorted(fs, key=lambda q: q[0][0]), (BL, OR), "os", ("Left face", "Right face")):
    g = np.nonzero(m)[0]; g = g[np.hypot(*(idx[g] - idx[g].mean(0)).T) < 12]; N, ro = n[g].mean(0), rho[g].mean(); N /= np.linalg.norm(N); X = np.array([*D.XY[g].mean(0), 3.])
    d = np.array([p.rz(np.radians(q)) @ P for q in T]) - X; rr = np.linalg.norm(d, axis=1); m_ = ro*np.maximum(0, d @ N / rr)*(p.LED_DIST/rr)**2 + p.AMB*P[2]/p.LED_DIST*ro*(1 + N[2])/2
    ax.plot(-T, m_, c=cc, lw=1.1); ax.plot(-D.th, D.I[:, D.mask][:, g].mean(1), mk_, c=cc, ms=4, label=t)
ax.set_xlabel("Rotation angle (deg)"); ax.set_ylabel("Intensity (DN)"); ax.set_xticks(range(0, 361, 90)); ax.set_ylim(0, 140); ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(.5, 1), fontsize=7); ax.text(.02, .03, "Symbols: measured, lines: model", transform=ax.transAxes, fontsize=6.5); save(fig, "fig10_intensity_vs_angle")

# 11 노멀/알베도/높이
E = [0, D.mask.shape[1]*k, D.mask.shape[0]*k, 0]; nm = img((n + 1)/2, 1.); hz = np.where(D.mask, Z, np.nan); fig, ax = plt.subplots(1, 4, figsize=(W2, 2.0))
h0 = [show(ax[0], tone(D.full[0], 140), extent=E), show(ax[1], np.clip(nm, 0, 1), extent=E), show(ax[2], img(rho / np.percentile(rho, 99)), extent=E), show(ax[3], hz, extent=E, cmap="viridis", vmin=0, vmax=6.2)]
for q, h, t in zip(ax, h0, ("(a) Input (k=0)", "(b) Normal map", "(c) Albedo (norm.)", "(d) Height (mm)")):
    q.set_title(t); cb_ = fig.colorbar(h, ax=q, orientation="horizontal", fraction=.05, pad=.04); cb_.outline.set_visible(False); cb_.ax.tick_params(labelsize=6.5, width=.4)
    if t[1] in "ab": cb_.ax.set_visible(False)
ax[1].plot([14, 19], [15.3]*2, c=INK, lw=2); ax[1].text(16.5, 14.9, "5 mm", ha="center", fontsize=7); fig.tight_layout(w_pad=.4); save(fig, "fig11_normal_albedo_height")
for nme, a in (("normal_map", nm), ("albedo", np.nan_to_num(img(rho/rho.max()), nan=1.))): plt.imsave(f"{PN}/{nme}.png", np.repeat(np.repeat(np.clip(a, 0, 1), 4, 0), 4, 1), cmap="gray")
plt.imsave(f"{PN}/height.png", np.repeat(np.repeat(hz, 4, 0), 4, 1), cmap="viridis", vmin=0, vmax=6.2)

# 12 3D + 단면
fig = plt.figure(figsize=(W2, 2.6)); ax = fig.add_axes([0, .02, .46, .93], projection="3d"); lab(ax, "(a)"); yy, xx = np.mgrid[:Z.shape[0], :Z.shape[1]]*k
ax.plot_surface(xx, yy.max() - yy, hz, cmap="viridis", vmin=0, vmax=6.2, rcount=150, ccount=150, lw=0, antialiased=False, rasterized=True); ax.set_box_aspect((np.ptp(xx), np.ptp(yy), 6.2), zoom=.95); ax.view_init(32, -75); ax.set_yticks([0, 5, 10, 15]); ax.set_xlabel("x (mm)", labelpad=-4); ax.set_ylabel("y (mm)", labelpad=-4); ax.set_zticks([0, 3, 6]); ax.set_zlabel("z (mm)", labelpad=-6); ax.tick_params(labelsize=6.5, pad=-2)
f = max(fs, key=lambda q: q[0][0])[0]; u = np.array([f[0], -f[1]]); u /= np.hypot(*u); m0 = idx.mean(0)[::-1]; L = np.arange(-130, 131); pr = cv2.remap(np.where(D.mask, Z, np.nan).astype(np.float32), (m0[0] + L*u[0]).astype(np.float32)[None], (m0[1] + L*u[1]).astype(np.float32)[None], 1, borderValue=np.nan)[0]
ok = np.isfinite(pr); ax = fig.add_axes([.6, .15, .4, .75]); lab(ax, "(b)"); x = (L[ok] - L[ok][0])*k; ax.plot(x, pr[ok], c=BL); ax.set_aspect("equal"); ax.set_ylim(-.8, 7.5); ax.set_xlabel("Distance across ridge (mm)"); ax.set_ylabel("Height (mm)"); ax.text(x[np.argmax(pr[ok])], pr[ok].max() + .35, f"face angle {dih:.0f}°", ha="center", fontsize=7.5); save(fig, "fig12_3d_profile")

# 13 프레임 수
txt = open(f"{s.OUT}/ps_log.txt", encoding="utf8").read(); q = re.findall(r"K=(\d+): ([\d.]+)°/([\d.]+)±([\d.]+)", re.search(r"  small: K=.*", txt)[0]); q = np.array(q, float); fig, ax = plt.subplots(1, 2, figsize=(W2*.8, 2.1))
m = q[:, 0] < 13; ax[0].plot(*q[m, :2].T, "o-", c=BL, ms=4); ax[0].set_ylim(0, 3.5); ax[0].set_ylabel("Mean angular difference\nfrom K=13 result (deg)"); ax[1].errorbar(q[:, 0], q[:, 2], q[:, 3], fmt="o-", c=BL, ms=4, capsize=2, lw=1.2); ax[1].set_ylim(90, 98); ax[1].set_ylabel("Angle between\ntwo faces (deg)")
for a, t in zip(ax, "ab"): a.set_xlabel("Number of frames K"); a.set_xticks(q[:, 0]); lab(a, f"({t})")
fig.tight_layout(); save(fig, "fig13_frame_count")

# 14 근거리 광원: 원판 밝기
c = np.array([879.5, 1112.1]); S = ld.samples("empty", c, (460,)); p.LED_DIST = 153.; Pe = p.led_position(l, Xh, c); X = np.column_stack([(S[:, :2] - c)/p.PX_MM*[1, -1], np.zeros(len(S))]); m = Pe[2]/np.linalg.norm(Pe - X, axis=1)**3; m = m/m.mean() + p.AMB; m *= (m @ S[:, 2])/(m @ m); a = np.arange(0, 360, 10)
fig, ax = plt.subplots(figsize=(W1, 2.1)); ax.plot(a, S[:, 2], "o", c=BL, ms=3.5, label="Measured"); ax.plot(a, m, c=OR, label="Point light at 153 mm"); ax.axhline(m.mean(), c=GR, lw=1, ls="--", label="Parallel light"); ax.set_ylim(0, 50); ax.set_xticks(range(0, 361, 90)); ax.set_xlabel("Image azimuth on empty disc (deg)"); ax.set_ylabel("Intensity (DN)"); ax.legend(fontsize=6.8, loc="lower right"); save(fig, "fig14_near_light")

# 15 주변광 민감도
am = np.array([0, .05, .1, .15, .2]); y = [D.faces(D.run(P, amb=v)[0])[1] for v in am]; print("ambient", dict(zip(am, np.round(y, 1)))); fig, ax = plt.subplots(figsize=(W1, 2.1)); ax.plot(am*100, y, "o-", c=BL, ms=4); ax.plot(10, y[2], "o", c=OR, ms=6); ax.annotate("used in this work", (10, y[2]), (10.8, y[2] + 1.5), fontsize=7); ax.set_ylim(80, 105); ax.set_xlabel("Assumed ambient light (% of direct)"); ax.set_ylabel("Angle between\ntwo faces (deg)"); save(fig, "fig15_ambient_sensitivity")

# 낱장
for i in range(13): cv2.imwrite(f"{PN}/small_raw_{i:02d}.png", (tone(small[i][crop], 140)*255).astype(np.uint8)); cv2.imwrite(f"{PN}/small_aligned_{i:02d}.png", (tone(al[i][z if False else np.s_[940:1380, 650:1090]], 140)*255).astype(np.uint8))
for i in (0, 2, 6, 9): cv2.imwrite(f"{PN}/block_raw_{i:02d}.png", (tone(big[i][350:1750, 150:1650], 150)*255).astype(np.uint8))
cv2.imwrite(f"{PN}/chrome_ball.png", (tone(ch[760:1240, 740:1220], 120)*255).astype(np.uint8)); cv2.imwrite(f"{PN}/empty_turntable.png", (tone(empty[0][crop], 70)*255).astype(np.uint8))
