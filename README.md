# 주차장 여석 판별 2D 맵 (컴퓨터비전 3조)

삼각대로 고정한 스마트폰 영상에서 차를 검출하고, 차가 놓인 위치를 Homography로 **위에서 본 2D 지도**에 옮겨
**칸마다 비었는지** 판정합니다. 원본 영상과 2D 지도를 나란히 보여 주는 결과 영상, 칸 상태 CSV, 불법주차 이벤트를 출력하며,
폰을 USB로 연결하면 **실시간**으로도 동작합니다.

![결과 화면](docs/images/result_cam1.jpg)
*왼쪽: 원본 + 칸 상태 + 검출(노란 점 = 판정 점). 오른쪽: 2D 지도 (초록 빈칸 / 빨강 점유 / 회색 판단불가).*

## 핵심 아이디어

비스듬히 찍은 영상에서 박스 중심으로 칸을 정하면, 높이가 있는 차는 카메라 반대쪽으로 밀려 **뒤 칸**에 찍힙니다.
그래서 바닥(주차선)은 Homography로 펴서 지도로 만들고, 차는 **바닥 위의 점 하나(판정 점)**만 지도로 옮겨 지도 위에서 판정합니다.

![흐름도](docs/images/flowchart.png)

| 단계 | 내용 |
|---|---|
| 설정 (삼각대 위치마다 1번) | 빈 상태 프레임에서 주차선 모서리 ↔ 지도 좌표(m) 대응 → H (검증점 오차 0.04~0.15 m). 같은 주차장 새 위치는 자동 대응점 후 사람 확인. 나무·기둥 마스크(SegFormer). |
| 검출 | YOLO26x-seg (COCO 사전학습 그대로, 학습 데이터 없음), 원본 프레임 1920px, car·bus·truck |
| 판정 점 | 마스크 볼록 껍질의 바닥 근점과, 지붕 끝을 높이 1.5 m(트럭 2.5 m) 평면으로 옮긴 원점 사이 3/4 지점 → 차 바닥 가운데쯤 |
| 점유 | 판정 점이 든 칸 + 표준 차 사각형(1.8×4.7 m)이 20% 이상 걸친 같은 줄 옆 칸 |
| 판단불가 | 화면 밖 칸, 나무에 70% 이상 가려 차가 안 보이는 칸 (추측하지 않음) |
| 시간 보정 | 최근 2.5초 다수결 |
| 불법주차 | ByteTrack 추적 → 통로 위에서 0.3 m/s 미만으로 60초 이상 + 차 전체가 보일 때(3D 박스 IoU ≥ 0.55) |

![판정 점](docs/images/decision_point.png)

## 결과 (test 23개 clip, 칸 판정 38,180건)

| 방식 | 빈칸 Precision | Accuracy | 빈자리 수 MAE | 치명 실수 (점유→빈칸) | mAP |
|---|---|---|---|---|---|
| **제안 (최종)** | **0.995** | **0.995** | **0.76** | **68** | **0.993** |
| 판정 점 칸만 (1차만) | 0.986 | 0.993 | 0.79 | 193 | 0.986 |
| 논문 ② (영상 위 박스 중심) | 0.682 | 0.821 | 6.20 | 6,266 | 0.694 |

- 빈칸 Precision = "빈칸"이라고 안내한 칸 중 실제 빈칸 비율. 차 있는 칸을 빈칸으로 안내하는 것이 가장 치명적이라 핵심 지표로 씁니다.
- 튜닝용 clip(cam3)에서만 임계값을 정했고(치명 50 / 오판 5, Acc 0.994), test는 최종 보고에만 썼습니다.
- 불법주차: 연출 1건 탐지 (지연 55.4초), 오경보 0 (3시간 영상 포함).
- 처리 속도: 검출 약 0.3초/프레임 (RTX 4060), 실시간 모드에서 판정 초당 약 3회 + 화면 30fps.

![PR 곡선과 지표](docs/images/pr_test.png)

**밝혀 둘 점** (test 결과를 본 뒤 정한 것): 나무 가림 판단불가 규칙, 트럭 기준(신뢰도 0.1·높이 2.5 m), 불법주차 3D 박스 확인,
점유 규칙(같은 줄 옆 칸만)은 test 오류를 분석한 뒤 떠올렸습니다. tune에서는 결과가 같거나 비슷했습니다.
라벨(정답)은 관리자 라벨이 기준이며, 팀원 라벨과의 일치도는 0.997입니다.

**남은 오류**: 마스크가 조각난 먼 줄 끝 차, 지붕만 보이는 차, 신뢰도가 낮은 어두운 차, 차가 들고 나는 순간(10초 이하).

![방식별·원인별 오류](docs/images/error_methods.png)

<details>
<summary>그림 더 보기: H 검수, 나무 마스크, 트럭 처리, 불법주차, 합성 실험</summary>

![H 검수](docs/images/h_overlay.jpg)
*지도 칸을 H⁻¹로 영상에 되돌려 그린 검수 그림. 칸이 실제 주차선과 맞아야 합니다.*

![나무 마스크](docs/images/occluder.jpg)
*SegFormer(ADE20K)로 만든 cam별 고정 물체(나무·기둥) 마스크 (보라).*

![트럭 처리](docs/images/truck.jpg)
*화물 트럭: 신뢰도 기준 0.1, 높이 2.5 m로 판정 점이 맞는 칸에 들어갑니다.*

![불법주차](docs/images/result_cam7_illegal.jpg)
*통로에 60초 이상 정차한 차 = 불법주차 (주황).*

![합성 실험](docs/images/synthetic.jpg)
*합성 실험: 옆면이 카메라를 향한 차에서 박스 중심은 뒤 칸, 지면 접점은 맞는 칸.*

</details>

---

## 설치

Ubuntu, Python 3.10 이상, NVIDIA GPU 권장 (RTX 4060에서 확인).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest -q          # 합성 데이터 단위 테스트
```

- 검출 모델(`yolo26x-seg.pt`)은 처음 실행할 때 `models/`에 자동으로 받아집니다.
- 데이터(`data/`), 영상, 가중치, 결과(`outputs/`)는 저장소에 없습니다 (공유 드라이브).
- 모든 설정값은 [configs/default.yaml](configs/default.yaml)에 있습니다.

## 데이터 구조

| 용어 | 뜻 |
|---|---|
| lot | 주차장. 지도(`map.json`) 1개 |
| cam | 삼각대 한 위치. Homography `H` 1개 |
| clip | 영상 1개. 같은 cam의 clip은 같은 H를 씀 |

```
data/
  lots/<lot>/map.json, map_bev.png               # 칸·통로 좌표 (m), 탑뷰 배경
  cams/<cam>/H.json, ref_frame.png, occluder.png  # 대응점·H·오차, 기준 프레임, 나무 마스크
  clips/<clip>/video.mp4, meta.json               # meta: lot, cam, condition, valid_sec, split(tune|test)
  clips/<clip>/gt_occupancy.csv, gt_events.csv    # 정답
outputs/<clip>/
  detections_10fps.jsonl                          # 검출 캐시 (한 번만)
  occupancy.csv, events.csv, split_view.mp4       # 칸 상태, 불법주차 이벤트, 결과 영상
```

## 사용법

```bash
# 1) 새 삼각대 위치 설정 (H, 나무 마스크)
python tools/setup_cam.py --clip data/clips/lotA_cam3_mid          # 주차선 모서리 클릭 + 지도 좌표 입력
python tools/setup_cam.py --clip data/clips/lotA_cam4_a --auto     # 같은 주차장 새 위치: 자동 대응점 -> 화면 확인
python tools/build_map.py --lot lotA --cam lotA_cam3               # (주차장 첫 cam) 지도 칸 만들기
python tools/make_occluder.py --cams lotA_cam4                     # 나무·기둥 마스크

# 2) 영상 처리 -> 칸 상태 CSV + 결과 영상
python -m parking.pipeline --clip data/clips/lotA_cam1_full

# 3) 정답 라벨링, 평가
python tools/sample_frames.py --clip data/clips/lotA_cam1_full --every-sec 5
python tools/label_gt.py --clip data/clips/lotA_cam1_full
python eval/evaluate.py --clips data/clips/lotA_* --split test
python eval/evaluate.py --clips data/clips/lotA_* --events          # 불법주차
python eval/compare.py --clips data/clips/lotA_* --split test       # 제안 vs 1차만 vs 논문 ② 등
python eval/pr_curve.py --clips data/clips/lotA_* --split test      # 신뢰도 기준별 PR·AP

# 4) 실시간 (폰 IP Webcam, USB)
adb forward tcp:8081 tcp:8080
python tools/live.py --cam lotA_cam9 --source http://127.0.0.1:8081/video --serve 8000   # 브라우저: http://노트북IP:8000 (다른 망: --push https://parking-live.cvteam3.workers.dev)
```

GUI 도구(setup_cam, build_map, label_gt)는 OpenCV 창으로 열리며 키 안내가 화면에 나옵니다 (`u` 되돌리기, `s` 저장, `q` 종료).

**가이드 문서**
- [docs/guide_live.md](docs/guide_live.md): 실시간 시연 (폰 USB 연결 → 새 위치 H → 실행 → 줌 화면 공유)
- [docs/guide_new_video.md](docs/guide_new_video.md): 새 영상 추가 (촬영 → 등록 → 점 찍기 → 처리 → 평가)
- [docs/guide_labeling.md](docs/guide_labeling.md): 팀원 GT 라벨링
- [docs/guide_xai.md](docs/guide_xai.md): 판정 근거 보기 (웹 칸 클릭, EigenCAM, 박스 가리기 민감도)
- [CLAUDE.md](CLAUDE.md): 설계 기준과 모든 결정의 근거·실험 수치

## 코드 구조

| 위치 | 내용 |
|---|---|
| `src/parking/homography.py` | H 계산, 재투영 오차, 점·폴리곤 변환, 가시 영역 |
| `src/parking/autoh.py` | 같은 주차장 새 위치의 자동 대응점 (SIFT + 패치 매칭) |
| `src/parking/detect.py` | YOLO-seg 추론, 검출 캐시 |
| `src/parking/contact.py` | 판정 점 (볼록 껍질 바닥 근점 + 지붕 원점) |
| `src/parking/footprint.py` | 차 바닥 사각형, 칸별 겹침 비율 |
| `src/parking/occupancy.py` | 칸 배정, 가시성, 시간 보정 |
| `src/parking/box3d.py` | H + K로 카메라 복원, 3D 박스 맞추기 |
| `src/parking/track.py`, `illegal.py` | ByteTrack 추적, 통로 정차 이벤트 |
| `src/parking/pipeline.py` | clip 단위 전체 실행 |
| `src/parking/render.py` | Split-View 그리기 |
| `src/parking/baseline.py` | 논문 ② 설정 |
| `src/parking/slot_volume.py` | (비교용) Masmoudi 외: 칸 3D 상자 가림 비율 |
| `src/parking/calibrate.py` | 체커보드 캘리브레이션 (0.5배 렌즈 측정 결과: 왜곡 무시 가능) |
| `tools/` | setup_cam, build_map, make_occluder, sample_frames, label_gt, live, 라벨링 꾸러미·반입 |
| `eval/` | evaluate (지표), compare (방식 비교), pr_curve (PR·AP) |
| `tests/` | 합성 데이터 단위 테스트 |

모든 실험 옵션(채택하지 않은 변형 포함)이 들어 있는 정리 전 코드는 태그 [`research-final`](../../tree/research-final)에 있습니다.

## 참고 논문

- ② Alshareef et al., 2025: 영상 위 칸 폴리곤 + 박스 중심 판정 (비교 기준)
- ③ Carrera García et al., 2022: 위에서 본 평면에서 칸과 차의 겹침으로 판정 (핵심 아이디어의 출발점)
- Laptiev et al., Logistics 2026; Masmoudi et al.: 비교 실험 (`eval/compare.py`의 `paper_laptiev`, `slot_volume`)
