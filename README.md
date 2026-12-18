# stt_qwen_test

마이크로 들어온 말을 콘솔에 실시간 자막으로 띄우고, 잡담을 뺀 내용만 텍스트로 저장하고 번역하는 테스트 프로그램입니다.

```
[17:21:29] 민수: 어 그 내일 회의는 음 오후 세시로 옮기겠습니다.
  └ 저장: 민수: 내일 회의는 오후 세시로 옮기겠습니다.
  └ 번역: We'll move tomorrow's meeting to 3 p.m.
[17:21:53] 지영: 점심에 김치찌개 먹었는데 너무 맛있었어요.
  └ 잡담 제외: 지영: 점심에 김치찌개 먹었는데 너무 맛있었어요.
```

## 사용한 모델

| 역할 | 모델 | 크기 |
|---|---|---|
| 음성 인식 | Cohere Transcribe 2.0 (Q4_K_M) | 1.4GB |
| 말하는 사람이 바뀌는 지점 찾기 | Nemotron 3 Diarization (Q8_0) | 109MB |
| 목소리 비교해 이름 붙이기 | ERes2Net-base (3D-Speaker, CPU) | 40MB |
| 잡담 거르기 | Qwen3.5-4B (Q4_K_M) | 2.7GB |
| 번역 | Hy-MT2-1.8B (Q8_0) | 1.9GB |

Cohere와 Nemotron은 [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp), ERes2Net은 [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx), Qwen과 Hy-MT2는 [llama.cpp](https://github.com/ggml-org/llama.cpp)로 실행합니다. 모두 켜면 그래픽카드 메모리를 7GB 가까이 씁니다.

## 개발 환경

- Windows 11, Python 3.12
- RTX 3070 8GB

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
   .venv\Scripts\hf download handy-computer/cohere-transcribe-2.0-gguf cohere-transcribe-2.0-Q4_K_M.gguf --local-dir C:\transcribe.cpp
   .venv\Scripts\hf download handy-computer/Nemotron-3-Diarization-gguf Nemotron-3-Diarization-Q8_0.gguf --local-dir models
   curl.exe -L -o models\eres2net_base_zh-cn.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx
   .venv\Scripts\hf download unsloth/Qwen3.5-4B-GGUF Qwen3.5-4B-Q4_K_M.gguf
   .venv\Scripts\hf download tencent/Hy-MT2-1.8B-GGUF Hy-MT2-1.8B-Q8_0.gguf --local-dir models
   ```

   Qwen은 Hugging Face 기본 캐시에서 찾으므로 `--local-dir`을 붙이지 않습니다.

3. llama.cpp 설치

   [릴리스 페이지](https://github.com/ggml-org/llama.cpp/releases)에서 Windows용 CUDA 빌드(`llama-...-bin-win-cuda-...-x64.zip`)와 `cudart-...zip`을 받아 `C:\llama-cuda`에 함께 풉니다.

다른 위치에 설치했다면 `core.py` 위쪽의 `STT_MODEL`, `LLAMA_SERVER` 경로를 바꾸면 됩니다.

## 실행

`run.bat`을 실행하고 대화할 사람 이름을 입력합니다. 한 명씩 8초 정도 말해서 목소리를 등록합니다. 한 사람이 끝날 때마다 멈추고, Enter를 누르면 다음 사람으로 넘어갑니다. 모두 등록한 뒤 Enter를 한 번 더 누르면 회의가 시작됩니다. 멈춰 있는 동안 한 말은 기록하지 않습니다.

등록한 사람은 자막에 이름이 붙습니다. 이름 뒤에 `?`가 붙으면 확신이 없다는 뜻이고, 등록하지 않은 사람은 `미등록`으로 나옵니다.

이름 없이 Enter를 누르면 등록을 건너뛰고 `화자 1`, `화자 2`로 표시하지만 많이 틀립니다.

이름이 틀리게 나오면 번호를 치고 Enter를 누릅니다. 번호는 등록한 순서이고, 0은 `미등록`입니다.

| 입력 | 뜻 |
|---|---|
| `2` Enter | 방금 한 말은 두 번째로 등록한 사람 |
| `2 1` Enter | 그보다 하나 앞의 말은 두 번째로 등록한 사람 |

고치면 저장된 기록도 바뀌고, 그 목소리를 기준에 더해 다음부터 더 잘 맞힙니다. 따로 고치지 않아도 확실하게 알아들은 긴 말로 기준을 조금씩 보강합니다.

회의 중에 Enter만 누르면 일시정지하고, 다시 누르면 이어서 기록합니다. 멈춰 있는 동안 한 말은 기록하지 않습니다. 종료는 Ctrl+C입니다.

마이크가 없을 때는 샘플 음성으로 확인할 수 있습니다.

```powershell
.\run.bat --wav samples\test_ko.wav
```

| 옵션 | 설명 | 기본값 |
|---|---|---|
| `--speakers 민수,지영` | 등록할 사람 이름 | 실행할 때 입력 |
| `--no-diarize` | 화자 구분 끄기 | |
| `--translate` | 번역할 언어 (`en`, `ja`, `zh` 등). `off`면 번역 안 함 | en |
| `--level` | 말소리로 볼 최소 음량. 주변이 시끄러우면 올림 | 0.008 |
| `--silence` | 문장을 끊는 침묵 길이(초) | 0.7 |
| `--list` | 입력 장치 목록 보기 | |
| `--device` | 사용할 입력 장치 번호 | 자동 |

## 두 대로 나눠 쓰기

GPU가 있는 PC를 서버로 켜 두고, 다른 노트북에서는 마이크와 자막만 씁니다. 두 기기 모두 [Tailscale](https://tailscale.com)에 연결돼 있어야 합니다.

1. 서버 PC: `run_server_tailscale.bat`을 실행합니다. 처음 실행하면 접속 키가 `api_key.txt`에 만들어집니다.
2. `client_only` 폴더에 `api_key.txt`를 복사해 넣고, `run_mac.sh`와 `run_windows.bat`의 `SERVER`를 서버 PC의 Tailscale 주소로 바꿉니다.
3. `client_only` 폴더를 노트북으로 옮겨 Windows는 `run_windows.bat`, Mac은 `bash run_mac.sh`로 실행합니다.

번역 언어는 서버를 켤 때 정합니다 (`run_server_tailscale.bat --translate ja`). 한 번에 한 명만 접속할 수 있습니다. 한 PC에서 시험할 때는 `run_server.bat`과 `run_client.bat`을 차례로 실행하면 됩니다. Mac에서는 이름을 별도 입력창으로 받습니다. 아직 끝까지 테스트하지는 않았습니다.

## 저장되는 파일

실행할 때마다 `logs` 폴더에 파일이 생깁니다.

- `날짜_시각_raw.txt`: 인식한 문장 전부
- `날짜_시각_clean.txt`: 잡담과 "어", "음" 같은 군말을 뺀 내용
- `날짜_시각_en.txt`: clean 내용의 번역 (언어에 따라 `_ja`, `_zh`)

제품 이름이나 팀 용어는 `glossary_en.txt`에 `화자 분리 = speaker diarization`처럼 적어 두면 그 단어로 번역합니다. 다른 언어는 `glossary_ja.txt`처럼 만듭니다.

Qwen이 문장을 바꿔 쓰는 일이 있어서, 결과에 원문에 없는 글자가 섞이면 버리고 원문에서 군말만 지워 저장합니다.

## 알려진 문제

- 시작할 때 모델을 준비하느라 10~30초 정도 걸립니다.
- 목소리가 비슷하거나 마이크에서 멀면 화자가 섞입니다. 짧은 대답이나 동시에 하는 말도 자주 틀립니다.
- 잡담 판정이 완벽하지 않습니다. 빠진 내용은 raw 파일에서 확인할 수 있습니다.

기록에는 실제 대화가 그대로 남으니, 다른 사람과 쓸 때는 미리 알려 주시길 바랍니다.
