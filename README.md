# stt_qwen_test

마이크로 들어온 말을 콘솔에 실시간 자막으로 띄우고, 잡담을 뺀 내용만 텍스트로 저장하는 테스트 프로그램입니다.

```
[17:21:29] 민수: 어 그 내일 회의는 음 오후 세시로 옮기겠습니다.
  └ 저장: 민수: 내일 회의는 오후 세시로 옮기겠습니다.
[17:21:53] 지영: 점심에 김치찌개 먹었는데 너무 맛있었어요.
  └ 잡담 제외: 지영: 점심에 김치찌개 먹었는데 너무 맛있었어요.
```

## 사용한 모델

| 역할 | 모델 | 크기 |
|---|---|---|
| 음성 인식 | Cohere Transcribe 2.0 (Q8_0) | 2.35GB |
| 화자 구분 | Nemotron 3 Diarization (Q8_0) | 109MB |
| 잡담 거르기 | Qwen3-4B-Instruct-2507 (Q4_K_M) | 2.5GB |

음성 인식과 화자 구분은 [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp), Qwen은 [llama.cpp](https://github.com/ggml-org/llama.cpp)로 실행합니다.

## 개발 환경

- Windows 11, Python 3.12
- RTX 3070 8GB (세 모델을 모두 올리면 약 5.7GB 사용)

다른 환경에서는 테스트하지 않았습니다.

## 설치

1. 패키지 설치

   ```powershell
   git clone https://github.com/seunghani119/stt_qwen_test.git
   cd stt_qwen_test
   py -3.12 -m venv .venv
   .venv\Scripts\pip install -r requirements.txt huggingface_hub
   ```

2. 모델 다운로드

   ```powershell
   .venv\Scripts\hf download handy-computer/cohere-transcribe-2.0-gguf cohere-transcribe-2.0-Q8_0.gguf --local-dir C:\transcribe.cpp
   .venv\Scripts\hf download handy-computer/Nemotron-3-Diarization-gguf Nemotron-3-Diarization-Q8_0.gguf --local-dir models
   .venv\Scripts\hf download unsloth/Qwen3-4B-Instruct-2507-GGUF Qwen3-4B-Instruct-2507-Q4_K_M.gguf
   ```

   Qwen은 Hugging Face 기본 캐시에서 찾으므로 `--local-dir`을 붙이지 않습니다.

3. llama.cpp 설치

   [릴리스 페이지](https://github.com/ggml-org/llama.cpp/releases)에서 Windows용 CUDA 빌드(`llama-...-bin-win-cuda-...-x64.zip`)와 `cudart-...zip`을 받아 `C:\llama-cuda`에 함께 풉니다.

다른 위치에 설치했다면 `main.py` 위쪽의 `STT_MODEL`, `LLAMA_SERVER` 경로를 바꾸면 됩니다.

## 실행

`run.bat`을 실행하고 대화할 사람 이름을 입력합니다. 한 명씩 8초 정도 말해서 목소리를 등록하면 자막에 이름이 붙습니다. 이름 없이 Enter를 누르면 등록을 건너뛰고 `화자 1`, `화자 2`로 표시합니다.

종료는 Ctrl+C입니다.

마이크가 없을 때는 샘플 음성으로 확인할 수 있습니다.

```powershell
.\run.bat --wav samples\test_ko.wav
```

| 옵션 | 설명 | 기본값 |
|---|---|---|
| `--speakers 민수,지영` | 등록할 사람 이름 | 실행할 때 입력 |
| `--no-diarize` | 화자 구분 끄기 | |
| `--level` | 말소리로 볼 최소 음량. 주변이 시끄러우면 올림 | 0.008 |
| `--silence` | 문장을 끊는 침묵 길이(초) | 0.7 |
| `--list` | 입력 장치 목록 보기 | |
| `--device` | 사용할 입력 장치 번호 | 자동 |

## 두 대로 나눠 쓰기

GPU가 있는 PC를 서버로 켜 두고, 다른 노트북에서는 마이크와 자막만 씁니다. 두 기기 모두 [Tailscale](https://tailscale.com)에 연결돼 있어야 합니다.

1. 서버 PC: `v2` 폴더의 `run_server_tailscale.bat`을 실행합니다. 처음 실행하면 접속 키가 `v2/api_key.txt`에 만들어집니다.
2. `client_only` 폴더에 `api_key.txt`를 복사해 넣고, `run_mac.sh`와 `run_windows.bat`의 `SERVER`를 서버 PC의 Tailscale 주소로 바꿉니다.
3. `client_only` 폴더를 노트북으로 옮겨 Windows는 `run_windows.bat`, Mac은 `bash run_mac.sh`로 실행합니다.

한 번에 한 명만 접속할 수 있습니다. 한 PC에서 시험할 때는 `run_server.bat`과 `run_client.bat`을 차례로 실행하면 됩니다. Mac에서는 아직 테스트하지 않았습니다.

## v2

비슷한 목소리를 잘 구분하지 못하던 문제를 고친 버전입니다. Nemotron은 말하는 사람이 바뀌는 지점을 찾는 데 쓰고, 이름은 CAM++로 목소리를 비교해 붙입니다. `v2` 폴더의 `run.bat`으로 실행하고, 이름은 꼭 등록하는 게 좋습니다.

CAM++ 모델(28MB)을 따로 받아야 합니다. Nemotron 모델은 바깥 `models` 폴더의 것을 같이 씁니다.

```powershell
mkdir v2\models
curl.exe -L -o v2\models\campplus_zh_en_advanced.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx
```

## 저장되는 파일

실행할 때마다 `logs` 폴더에 파일이 두 개 생깁니다.

- `날짜_시각_raw.txt`: 인식한 문장 전부
- `날짜_시각_clean.txt`: 잡담과 "어", "음" 같은 군말을 뺀 내용

Qwen이 문장을 바꿔 쓰는 일이 있어서, 결과에 원문에 없는 글자가 섞이면 버리고 원문에서 군말만 지워 저장합니다.

## 알려진 문제

- 시작할 때 모델을 준비하느라 10~30초 정도 걸립니다.
- 목소리가 비슷하거나 마이크에서 멀면 화자가 섞입니다. 짧은 대답이나 동시에 하는 말도 자주 틀립니다.
- 잡담 판정이 완벽하지 않습니다. 빠진 내용은 raw 파일에서 확인할 수 있습니다.

기록에는 실제 대화가 그대로 남으니, 다른 사람과 쓸 때는 미리 알려 주시길 바랍니다.
