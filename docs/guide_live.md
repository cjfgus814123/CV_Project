# 실시간 시연 가이드 (폰 + 노트북)

삼각대에 고정한 스마트폰 영상을 USB로 노트북에 받아, 영상 파일과 **같은 판정 로직**으로 칸 상태를 실시간으로 보여 줍니다.
결과는 노트북 창(Split-View) 말고도 브라우저로 볼 수 있습니다.

```
폰(IP Webcam, 삼각대) ──USB(adb)──▶ 노트북(GPU): YOLO + 판정 → Split-View 창
                                         ├─ --push  ──▶ Cloudflare ──▶ https://parking-live.cvteam3.workers.dev (어디서나)
                                         ├─ --serve ──▶ http://노트북IP:8000 (같은 와이파이, 카메라 화면 포함)
                                         └─ 줌 화면 공유 ──▶ 회의 참가자
```

**빠른 실행 (H·나무 마스크가 이미 있는 위치)**

```bash
cd ~/CV_Project && source .venv/bin/activate      # 터미널마다 먼저
adb forward tcp:8081 tcp:8080                     # 폰 USB 연결 (3단계)
python tools/live.py --cam lotA_cam9 --source http://127.0.0.1:8081/video --intrinsics data/calib/ipwebcam/calib.json \
    --push https://parking-live.cvteam3.workers.dev --serve 8000
```

보는 사람에게는 **https://parking-live.cvteam3.workers.dev** 를 보냅니다. 종료는 창에서 **q**.

## 준비물

- 안드로이드 폰 + **IP Webcam** 앱, USB 케이블 (데이터 전송 가능한 것), 삼각대, 보조배터리 또는 충전기
- 노트북: 이 저장소 설치 완료 (`README.md`), NVIDIA GPU, `adb`
  ```bash
  sudo apt install -y adb
  ```
- 폰 개발자 옵션: 설정 → 휴대전화 정보 → 소프트웨어 정보 → **빌드번호 7번 누르기** → 개발자 옵션 → **USB 디버깅 켜기**

## 1. IP Webcam 설정 (처음 1번)

| 항목 | 값 | 이유 |
|---|---|---|
| 해상도 | **1920×1080** | H.json과 같아야 함 (다르면 프로그램이 멈추고 알려 줌) |
| 카메라 | 후면 **0.5배 광각** | 촬영·캘리브레이션과 같은 렌즈 |
| 방향 | 가로 | |
| 초점 | 무한대(고정) | 자동 초점이 흔들리면 검출이 흔들림 (체커보드 촬영 때만 자동) |
| 줌 | **1배 그대로** | 바꾸면 K(화각)가 달라져 1-1을 다시 해야 함 |
| 노출 | 고정 | |
| 화면 꺼짐 방지 | 켜기 | 꺼지면 송출이 멈출 수 있음 |

## 1-1. 렌즈 왜곡 확인 (폰·앱을 바꿨을 때 1번)

기본 카메라 앱 영상은 폰이 왜곡을 이미 펴서 저장했습니다 (k1 ≈ 0.006, 가장자리 최대 약 4.5px → 보정 생략).
IP Webcam은 카메라 원본을 보낼 수 있어 다를 수 있으니 한 번 확인합니다.
3단계(USB 연결)를 먼저 하고, **초점을 자동으로** 바꾼 뒤 체커보드(내부 코너 8×6, 20mm 칸)를 40~80cm 거리에서 **화면 네 모서리·가장자리까지** 움직이며 1분 촬영:

```bash
mkdir -p data/calib/ipwebcam
ffmpeg -i http://127.0.0.1:8081/video -t 60 -c:v libx264 -pix_fmt yuv420p data/calib/ipwebcam/checker.mp4
python src/parking/calibrate.py --video data/calib/ipwebcam/checker.mp4 --pattern 8 6 --square-mm 20 \
    --out data/calib/ipwebcam/calib.json --preview data/calib/ipwebcam/checker.mp4
```

- 출력의 가장자리 커버리지 경고가 나오면 모서리를 더 덮어 다시 찍습니다 (가운데만 덮으면 가장자리 보정이 발산).
- 촬영이 끝나면 초점을 다시 무한대(고정)로.

**결과 (2026-12-12, IP Webcam 0.5배 1920×1080, 체커보드 135장, RMS 0.52px, 커버리지 89% / 가장자리 80%)**

| | 기본 카메라 앱 (촬영 영상) | IP Webcam (실시간) |
|---|---|---|
| fx (가로 화각) | 936 (91°) | **714 (107°)** |
| k1, k2 | 0.006, −0.007 | 0.021, −0.016 |
| 왜곡으로 밀리는 거리 | 화면 대부분 5px 이하 | 화면 가로·세로 바깥 5~10%를 뺀 곳 5px 이하. 맨 가장자리 16~47px, 네 모서리 약 65px (모서리는 체커보드가 안 닿아 추정값) |

- **왜곡 보정은 생략** (안쪽은 기존 영상과 같은 수준). 대신 H 대응점(4단계)을 **화면 맨 가장자리·모서리에 찍지 않습니다.**
- **화각이 다릅니다** (IP Webcam이 더 넓음, 기본 카메라 앱은 손떨림 보정으로 잘라 저장하는 것으로 보임).
  판정 점(지붕 원점)과 불법주차 3D 상자는 카메라 P = H + K를 쓰므로, 실시간에서는 **`--intrinsics data/calib/ipwebcam/calib.json`을 꼭 붙입니다** (안 붙이면 기존 영상용 K로 계산).
- `data/calib/ipwebcam/calib.json`은 git에 없으니 다른 노트북에서 할 때는 복사합니다 (토큰 파일과 같이).

## 2. 삼각대 설치

- 주차칸 줄이 **양 끝까지** 화면에 들어오게, 가능한 한 높게.
- 설치가 끝나면 **폰과 삼각대를 건드리지 않습니다.** 조금이라도 움직이면 4~5단계(H, 나무 마스크)를 다시 해야 합니다.

## 3. USB 연결 (케이블을 꽂을 때마다)

1. USB로 연결하고 폰에 뜨는 "USB 디버깅 허용" → **허용** ("항상 허용" 체크).
2. IP Webcam에서 **서버 시작**.
3. 노트북에서:
   ```bash
   adb devices                     # 기기번호 옆에 "device"가 나와야 함 ("unauthorized"면 폰에서 허용)
   adb forward tcp:8081 tcp:8080   # 노트북 8081 → USB → 폰 8080
   ```
4. 브라우저에서 `http://127.0.0.1:8081` 이 열리면 성공. 확인 후 **브라우저는 닫습니다** (같은 스트림을 하나 더 받아 느려짐).

- 앱에 보이는 `192.168.x.x` 주소는 와이파이 주소입니다. 와이파이로 받으면 1080p 스트림(약 70Mbps)이 끊기므로 쓰지 않습니다.
- 노트북의 8080 포트는 다른 프로그램이 쓰고 있어서 8081을 씁니다 (`Address already in use` 오류가 나면 다른 번호로).
- USB 시험 결과: 1920×1080, 약 29.4장/초, 프레임 간격 최대 83ms.

## 4. 새 위치의 H 만들기 (삼각대 위치마다 1번)

예시 이름은 `lotA_cam9` (위치마다 번호를 하나씩 올림). 주차선이 잘 보이는 때(빈 칸이 많을 때) 하면 좋습니다.

```bash
# 기준 영상 10초 녹화
mkdir -p data/clips/lotA_cam9_live
ffmpeg -i http://127.0.0.1:8081/video -t 10 -c:v libx264 -pix_fmt yuv420p data/clips/lotA_cam9_live/video.mp4
cat > data/clips/lotA_cam9_live/meta.json <<'EOF'
{"lot": "lotA", "cam": "lotA_cam9", "condition": "mid", "lens": "0.5x", "valid_sec": [0, 10], "split": "live"}
EOF

# 자동 대응점 → 화면에서 확인
python tools/setup_cam.py --clip data/clips/lotA_cam9_live --auto
```

- 화면에서 `m`: 지도 칸이 주차선과 맞는지 확인. 틀린 점은 **오른쪽 클릭으로 지우기 / 끌어서 옮기기**, `s` 저장.
- 자동이 실패하면 (시점이 기존 cam과 많이 다를 때) `--auto` 없이 손으로 찍습니다: 6점 이상, **줄 양 끝까지**.
- 화면 맨 가장자리(바깥 5%)·네 모서리의 점은 쓰지 않습니다 (IP Webcam 렌즈 왜곡이 큰 곳, 1-1).
- 저장 후 `data/cams/lotA_cam9/map_overlay.png`에서 칸이 선과 맞는지 한 번 더 확인.

## 5. 나무·기둥 마스크 (삼각대 위치마다 1번)

```bash
python tools/make_occluder.py --cams lotA_cam9
```

`data/cams/lotA_cam9/occluder_check.jpg`에서 나무·기둥이 보라색으로 칠해졌는지 확인합니다.
나무에 70% 이상 가린 칸은 차가 안 보이면 빈칸 대신 판단불가(회색)로 나옵니다.

## 6. 실행

```bash
python tools/live.py --cam lotA_cam9 --source http://127.0.0.1:8081/video --intrinsics data/calib/ipwebcam/calib.json
python tools/live.py --cam lotA_cam9 --source http://127.0.0.1:8081/video --intrinsics data/calib/ipwebcam/calib.json --save outputs/live_cam9.mp4   # 화면 녹화 (발표 백업)
```

- 창 이름 `live (q: quit)`, **q**로 종료.
- 다른 기기에서 보려면 `--push https://parking-live.cvteam3.workers.dev` (어디서나) / `--serve 8000` (같은 와이파이)를 붙입니다 (7단계).
- 화면: 왼쪽 원본 + 칸 색 + 검출, 오른쪽 2D 지도. 머리말에 빈자리 수 / 판정 칸 수, 판단불가 수, 차 수, 판정 1회 시간(`judge ... ms`).
- 색: 빈칸 초록 / 점유 빨강 / 판단불가 회색 / 불법주차 주황.
- 폰이 없을 때: `--source`에 영상 파일 경로를 주면 같은 화면이 실제 속도로 재생됩니다 (촬영 영상이라 `--intrinsics`는 붙이지 않음).
  ```bash
  python tools/live.py --cam lotA_cam1 --source data/clips/lotA_cam1_full/video.mp4
  ```

**동작 방식**
- 받기 스레드는 항상 **최신 프레임 1장**만 보관합니다 (밀린 프레임은 버려서 지연이 쌓이지 않음).
- 판정은 **별도 프로세스**에서 초당 약 3번 (YOLO26x-seg 1920 + 판정, 1회 약 300ms). 화면은 약 30장/초로 직전 판정 결과를 덧그립니다.
  (같은 프로세스에서 돌리면 파이썬 GIL 때문에 검출 중 화면이 멈춤.)
- 판정 로직은 오프라인 파이프라인(`pipeline.process_frame`)과 같고, 시간 보정은 최근 2.5초 다수결입니다.
  cam1 영상 파일로 시험: 같은 시점 칸 상태가 오프라인 결과와 같음 (빈칸 14 / 점유 25 / 판단불가 7).
- 지연: 화면 약 0.5초, 칸 상태 변화는 다수결 때문에 1~2초. 불법주차는 원래 60초 정차 후 표시.

## 7. 결과 보기 (다른 기기)

세 가지를 같이 켜도 됩니다. 판정은 노트북 한 곳에서만 하고, 보는 쪽은 결과만 받습니다.

| 방법 | 누가 볼 때 | 주소 | 카메라 화면 | 속도 |
|---|---|---|---|---|
| **클라우드 `--push`** (추천) | 어디서나 | https://parking-live.cvteam3.workers.dev (고정) | 없음 | 약 0.5초 |
| 웹 보기 `--serve 8000` | 같은 와이파이 | `http://노트북IP:8000` | 체크하면 1초 1장 | 약 0.5초 |
| 줌 화면 공유 | 회의 참가자 | 줌 회의 | 노트북 창 그대로 | 줌 화질 |

웹 화면(두 방법 같음): 2D 맵(칸 색 + 차 위치), 빈자리 수 / 판정 칸, 점유·판단불가·차 수·불법주차, 줄별 빈 칸 번호.
**판정 근거 (XAI)**: 지도에서 칸을 누르면 그 칸을 왜 그렇게 판정했는지 나옵니다 (다시 누르면 닫힘, 주소 끝에 `#B07`을 붙이면 그 칸을 바로 엶).
화면 가시 비율, 나무·기둥 가림 비율(기준 70%), 판정 점이 든 차(YOLO 클래스·신뢰도, 칸 경계까지 여유 m), 옆 칸 차 바닥 사각형 겹침(기준 20%),
최근 2.5초 다수결 횟수. 관련 차는 지도에서 노란 테두리. 판정 로직은 그대로이고 이미 계산된 값만 보여 줍니다. YOLO 쪽 설명(EigenCAM 등)은 [guide_xai.md](guide_xai.md).
영상이 아니라 **칸 상태(JSON 약 1~2KB)만** 보내고 지도는 브라우저가 그리므로 약한 망에서도 끊기지 않습니다. 보기 전용.

### 7-1. 클라우드 (어디서나, 고정 주소)

```bash
python tools/live.py --cam lotA_cam9 --source http://127.0.0.1:8081/video --push https://parking-live.cvteam3.workers.dev
```

- 노트북이 판정마다 칸 상태를 Cloudflare Worker로 올리고, 보는 사람은 Cloudflare에서 받습니다 (노트북으로 직접 접속하지 않음).
- 시작할 때 지도·배경을 올리므로 **cam이 바뀌어도 그대로** 씁니다. 노트북이 꺼지면 마지막 상태가 남고 "갱신 지연"이 뜹니다.
- 측정 (2026-12-12, cam7 영상): 갱신 간격 0.5초 (판정 속도와 같음).
- 올리기 토큰: `data/cloud_token.txt` (git에 안 올림). **다른 노트북에서 시연할 때는 이 파일을 복사**합니다. 토큰이 없으면 아무도 올릴 수 없습니다.
- 무료 한도 하루 10만 요청: 기본 간격 0.5초면 약 13시간. 더 오래 켤 때는 `--push-sec 2`.
- 카메라 화면은 보내지 않습니다 (공개 주소).
- Worker 코드 `cloud/` (웹 화면은 `tools/live_web.html` 그대로). 고친 뒤 다시 올리기: `cd cloud && npx wrangler deploy`
  (Cloudflare 계정 cvteam3, 처음 한 번 `npx wrangler login`).

### 7-2. 웹 보기 (같은 와이파이)

```bash
python tools/live.py --cam lotA_cam9 --source http://127.0.0.1:8081/video --serve 8000
hostname -I        # 첫 번째 주소 = 노트북 IP (예: 192.168.219.103)
```

- 같은 와이파이의 폰·노트북 브라우저에서 `http://노트북IP:8000` (같은 노트북이면 `http://127.0.0.1:8000`).
- 안 열리면: 같은 와이파이인지, 학교 와이파이가 기기끼리 연결을 막는지 (이때는 폰 핫스팟에 둘 다 연결), 방화벽 (`sudo ufw allow 8000`).
- 예비: 클라우드가 안 될 때 임시 공개 주소 (`--serve 8000`을 켠 채로 다른 터미널, 주소가 매번 바뀌고 느릴 수 있음).
  ```bash
  ssh -R 80:localhost:8000 nokey@localhost.run      # 무료 대역폭 제한이 있어 느림 (2026-12-12 시험)
  cloudflared tunnel --url http://localhost:8000    # 2026-12-12 시험 때는 429(요청 제한)로 실패
  ```

### 7-3. 줌 화면 공유

1. 계산용 노트북에서 6단계 실행.
2. 같은 노트북으로 줌 회의 → **화면 공유 → `live (q: quit)` 창** (또는 웹 보기 브라우저 창) 선택.
3. 공유 창에서 **"비디오 클립에 최적화"** 체크 (움직이는 영상이 덜 끊김).

**오래 켜 둘 때**
- 계산용 노트북은 충전기 연결 + 전원 모드 "성능".
- 절전으로 GPU가 멈추지 않게:
  ```bash
  systemd-inhibit --what=sleep:idle python tools/live.py --cam lotA_cam9 --source http://127.0.0.1:8081/video --push https://parking-live.cvteam3.workers.dev
  ```
- live.py는 q·Ctrl+C·kill·터미널 닫기 모두에서 판정 프로세스(GPU)를 정리합니다.

## 문제 해결

| 증상 | 해결 |
|---|---|
| `열 수 없음` / `프레임을 받지 못함` | IP Webcam 서버 켜졌는지, `adb forward` 다시 (케이블 뽑았다 꽂으면 다시 해야 함) |
| `스트림 해상도 ... != H.json` | IP Webcam 해상도를 1920×1080으로 |
| `adb devices`에 `unauthorized` | 폰 화면에서 USB 디버깅 허용 |
| `adb devices`에 `no permissions` | `sudo apt install adb`로 설치했는지 (udev 규칙 포함), 케이블 다시 꽂기 |
| `cannot bind listener: Address already in use` | 노트북 포트를 다른 번호로 (`adb forward tcp:8082 tcp:8080`, 주소도 8082) |
| 칸이 주차선과 어긋남 | 삼각대가 움직였거나 다른 cam의 H 사용 → 4~5단계 다시 |
| 화면이 끊김 | 브라우저로 스트림을 같이 보고 있지 않은지, 와이파이 주소가 아니라 `127.0.0.1`인지 |
| 차가 있는데 빈칸으로 깜빡임 | 어두운 차·멀리 있는 차는 YOLO 신뢰도가 낮음 (알려진 한계, cam7 A06) |
| `클라우드 전송 실패 ... 401` | `data/cloud_token.txt`가 Worker 토큰과 다름 (다른 노트북이면 파일 복사) |
| `클라우드 전송 실패 ... 403` | 요청 이름(User-Agent) 차단. live.py를 최신으로 (`git pull`) |
| 클라우드 화면이 "갱신 지연" | 노트북 live.py가 꺼졌거나 인터넷 끊김 (다시 연결되면 터미널에 "다시 연결됨") |
| 클라우드 화면에 "아직 live.py --push 가 연결되지 않음" | 한 번도 올린 적 없음 → `--push`로 실행 |
| `Address already in use` (--serve) | 다른 live.py가 8000을 쓰는 중 → 끄거나 `--serve 8001` |
