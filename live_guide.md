# 실시간 시연 가이드 (폰 + 노트북)

삼각대에 고정한 스마트폰 영상을 USB로 노트북에 받아, 영상 파일과 **같은 판정 로직**으로 칸 상태를 실시간 Split-View로 보여 줍니다.
원격에서 볼 사람에게는 줌 화면 공유로 보여 줍니다.

```
폰(IP Webcam, 삼각대) ──USB(adb)──▶ 노트북(GPU): YOLO + 판정 → Split-View 창 ──줌 화면 공유──▶ 보는 사람
```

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
| 초점 | 무한대(고정) | 자동 초점이 흔들리면 검출이 흔들림 |
| 노출 | 고정 | |
| 화면 꺼짐 방지 | 켜기 | 꺼지면 송출이 멈출 수 있음 |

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
- 저장 후 `data/cams/lotA_cam9/map_overlay.png`에서 칸이 선과 맞는지 한 번 더 확인.

## 5. 나무·기둥 마스크 (삼각대 위치마다 1번)

```bash
python tools/make_occluder.py --cams lotA_cam9
```

`data/cams/lotA_cam9/occluder_check.jpg`에서 나무·기둥이 보라색으로 칠해졌는지 확인합니다.
나무에 70% 이상 가린 칸은 차가 안 보이면 빈칸 대신 판단불가(회색)로 나옵니다.

## 6. 실행

```bash
python tools/live.py --cam lotA_cam9 --source http://127.0.0.1:8081/video
python tools/live.py --cam lotA_cam9 --source http://127.0.0.1:8081/video --save outputs/live_cam9.mp4   # 화면 녹화 (발표 백업)
```

- 창 이름 `live (q: quit)`, **q**로 종료.
- 화면: 왼쪽 원본 + 칸 색 + 검출, 오른쪽 2D 지도. 머리말에 빈자리 수 / 판정 칸 수, 판단불가 수, 차 수, 판정 1회 시간(`judge ... ms`).
- 색: 빈칸 초록 / 점유 빨강 / 판단불가 회색 / 불법주차 주황.
- 폰이 없을 때: `--source`에 영상 파일 경로를 주면 같은 화면이 실제 속도로 재생됩니다.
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

## 7. 원격 시연 (줌 화면 공유)

1. 계산용 노트북에서 6단계 실행.
2. 같은 노트북으로 줌 회의 → **화면 공유 → `live (q: quit)` 창만** 선택.
3. 공유 창에서 **"비디오 클립에 최적화"** 체크 (움직이는 영상이 덜 끊김).
4. 보는 사람은 회의에 들어오기만 하면 됩니다 (거리 무관).

- 계산용 노트북은 충전기 연결 + 전원 모드 "성능".
- 학교 와이파이가 약하면 계산용 노트북만 폰 핫스팟(LTE/5G)으로 줌에 접속해도 됩니다 (폰 영상은 USB라 무관).
- 오래 켜 둘 때는 절전으로 GPU가 멈추지 않게:
  ```bash
  systemd-inhibit --what=sleep:idle python tools/live.py --cam lotA_cam9 --source http://127.0.0.1:8081/video
  ```

## (처음 1번) 렌즈 왜곡 확인

기본 카메라 앱 영상은 폰이 왜곡을 이미 펴서 저장했습니다 (k1 ≈ 0.006, 가장자리 최대 약 4.5px → 보정 생략).
IP Webcam은 카메라 원본을 보낼 수 있어 다를 수 있으니 한 번 확인합니다.
체커보드(내부 코너 8×6, 20mm 칸)를 **화면 네 모서리·가장자리까지** 움직이며 1분 촬영:

```bash
ffmpeg -i http://127.0.0.1:8081/video -t 60 -c:v libx264 -pix_fmt yuv420p checker_ipwebcam.mp4
python src/parking/calibrate.py --video checker_ipwebcam.mp4 --pattern 8 6 --square-mm 20 --out checker_ipwebcam_calib.json
```

왜곡 계수가 0에 가까우면 그대로 사용. 크게 나오면 해당 cam의 `H.json`에서 `undistort: true`로 바꾸고 H를 다시 만듭니다.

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
