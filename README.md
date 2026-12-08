# Single-LED Turntable Photometric Stereo

**회전판 기반 단일 LED 포토메트릭 스테레오**

One fixed LED and a spinning turntable. That is all the lighting this project needs to recover surface shape.

고정된 LED 1개와 도는 회전판. 이 프로젝트가 표면 형상을 복원하는 데 필요한 조명은 이게 전부입니다.

![Concept](docs/images/concept.png)

## Idea / 아이디어

Photometric stereo normally needs many lights, switched on one at a time and synchronized with the camera.

포토메트릭 스테레오는 보통 조명이 여러 개 필요하고, 하나씩 켜면서 카메라와 동기화해야 합니다.

Here the light stays still and the object rotates. Seen from the object, the light is what moves.

여기서는 조명은 가만히 있고 물체가 돕니다. 물체 입장에서 보면 움직이는 것은 조명입니다.

So 13 frames from one rotation act like 13 different lights.

그래서 한 바퀴 동안 찍은 13장이 서로 다른 조명 13개처럼 작동합니다.

There is no encoder and no LED switching. A black dot on the turntable gives the angle of every frame.

엔코더도 LED 점등 제어도 없습니다. 회전판에 찍은 검은 점 하나로 프레임마다 각도를 잽니다.

## Hardware / 하드웨어

| Part / 부품 | Description / 설명 |
|---|---|
| Camera / 카메라 | Mono, 2048 x 2048, 8-bit, looking down / 모노, 위에서 내려다봄 |
| Light / 조명 | One fixed LED / 고정 LED 1개 |
| Turntable / 회전판 | 48 mm disc, TT gear motor at 3 V, no encoder / 지름 48 mm 원판, TT 기어모터 3 V, 엔코더 없음 |
| Marker / 마커 | One black dot near the edge / 가장자리의 검은 점 1개 |
| Calibration / 캘리브레이션 | 16 mm chrome ball, one image / 지름 16 mm 크롬볼, 영상 1장 |

## How it works / 동작 과정

![Pipeline](docs/images/pipeline.png)

**1. Find the marker in every frame and fit a circle to its path.**

**1. 프레임마다 마커를 찾고, 그 궤적에 원을 맞춥니다.**

![Marker detection](docs/images/marker.png)

**2. Compute the rotation angle.** The disc wobbles when it carries a heavy object, so its center is tracked in each frame.

**2. 회전각을 계산합니다.** 무거운 물체를 올리면 원판이 흔들리므로, 이때는 프레임마다 원판 중심을 추적합니다.

**3. Rotate every image back** so the object lines up with frame 0.

**3. 모든 영상을 거꾸로 돌려** 물체를 0번 프레임 자세에 맞춥니다.

**4. Get the LED direction from the chrome ball**, then rotate it by each frame's angle to make the virtual lights.

**4. 크롬볼로 LED 방향을 구하고**, 프레임별 각도만큼 돌려 가상 광원을 만듭니다.

**5. Solve for normals and albedo** by least squares, leaving out shadowed and saturated pixels. The LED is close, so a near-light model is used.

**5. 최소자승으로 노멀과 알베도를 구합니다.** 그림자와 포화된 픽셀은 뺍니다. LED가 가까워서 근거리 광원 모델을 씁니다.

**6. Integrate the normals** into a height map.

**6. 노멀을 적분해** 높이 지도를 만듭니다.

## Results / 결과

The test object is a small roof-shaped piece.

실험 물체는 작은 지붕 모양 시편입니다.

![Result](docs/images/result.png)

![3D shape and profile](docs/images/shape3d.png)

| Item / 항목 | Value / 값 |
|---|---|
| LED elevation at the chrome ball / 크롬볼 위치의 LED 고도각 | 50.3° |
| Estimated LED distance / 추정 LED 거리 | 153 mm |
| Angle between the two faces / 두 면 사이각 | 94° (estimate / 추정값) |
| Height / 높이 | 6.2 mm (estimate / 추정값) |
| 6 frames vs. all 13 / 6장과 13장 결과의 차이 | 0.8° |

## Limitations / 한계

There is no ground truth yet, so absolute accuracy is not verified. The 0.8° above is agreement with the 13-frame result, not error against the true shape.

아직 정답 데이터가 없어 절대 정확도는 검증하지 못했습니다. 위의 0.8°는 13장 결과와의 차이이며, 실제 형상 대비 오차가 아닙니다.

Every virtual light has the same elevation, so ambient light and surface tilt are hard to tell apart. We assume 10% ambient light. From 0% to 20%, the face angle changes from 101° to 87°.

가상 광원의 고도각이 모두 같아서 주변광과 면 기울기를 구분하기 어렵습니다. 주변광은 10%로 가정했습니다. 0%에서 20%로 바꾸면 사이각이 101°에서 87°로 변합니다.

Large, tall objects do not work well yet. A big block that should measure 90° came out as 112°.

크고 높은 물체는 아직 잘 되지 않습니다. 90°여야 할 큰 블록이 112°로 나왔습니다.

## Run it / 실행 방법

The raw images (40 BMP files, about 170 MB) are not in this repository. See [data/여기에_원본영상.txt](data/여기에_원본영상.txt) for the file names and where to put them.

원본 영상(BMP 40장, 약 170 MB)은 이 저장소에 없습니다. 파일 이름과 넣을 위치는 [data/여기에_원본영상.txt](data/여기에_원본영상.txt)에 있습니다.

On Windows, keep the project in a folder path with English letters only. OpenCV cannot read images from a path with Korean letters.

윈도우에서는 영문 경로에 두세요. 한글이 들어간 경로에서는 OpenCV가 영상을 읽지 못합니다.

```bash
pip install -r requirements.txt
python step1_angles.py
python step2_ps.py
python paper_figures.py
```

These scripts overwrite the files in `out/` and `paper_figures/`.

실행하면 `out/`과 `paper_figures/`의 파일을 덮어씁니다.

## Files / 파일 구성

| File / 파일 | Role / 역할 |
|---|---|
| `step1_angles.py` | Marker detection, circle fit, rotation angles / 마커 검출, 원 피팅, 회전각 |
| `rim.py` | Disc rim fit for wobble correction / 원판 테두리 피팅, 흔들림 보정 |
| `align.py` | Inverse rotation / 역회전 정렬 |
| `step2_ps.py` | **Solver**: light, normals, albedo, height / **솔버**: 광원, 노멀, 알베도, 높이 |
| `ps_utils.py` | Functions reused from our earlier PS code / 이전 PS 코드에서 가져온 함수 |
| `led_distance.py` | LED distance from disc shading / 원판 밝기로 LED 거리 추정 |
| `check_angles.py` | Angle check without the marker / 마커 없이 각도 교차 확인 |
| `sensitivity.py` | Effect of each assumption / 가정값에 따른 결과 변화 |
| `paper_figures.py` | Makes the figures / 그림 생성 |
| `out/` | Results and logs / 결과와 로그 |
| `paper_figures/` | 15 figures (PNG, PDF) with Korean captions / 그림 15종(PNG, PDF)과 한글 캡션 |
