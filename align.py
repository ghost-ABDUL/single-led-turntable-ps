"""4단계: 역회전 정렬 (물체를 frame 0 자세로). p_k = c_k + Rot(theta_k)(p_0 - c_0)"""
import json, cv2, numpy as np
import step1_angles as s


def poses(name):
    """(theta_deg[k], center[k]) — small 은 흔들림이 작아 고정 중심, 나머지는 프레임별 테두리 중심"""
    r = json.load(open(f"{s.OUT}/angles.json"))[name]
    if name == "small":
        th = np.array(r["theta_fixed_deg"]); return th, np.repeat([r["center"]], len(th), 0)
    return np.array(r["theta_deg"]), np.array(r["rim"])


def align(imgs, th, C, shift=None, dc=(0, 0)):
    """dc: 물체 높이에서의 회전 중심 보정(px), shift: 프레임별 추가 이동(px)"""
    out = []
    for k, im in enumerate(imgs):
        a = np.radians(th[k]); A = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        ck = C[k] + dc + (0 if shift is None else shift[k]); c0 = C[0] + dc
        M = np.column_stack([A, ck - A @ c0])
        out.append(cv2.warpAffine(im.astype(np.float32), M, im.shape[::-1], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP))
    return np.array(out)
