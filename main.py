"""마이크 -> Cohere STT 실시간 자막 + Nemotron 화자분리 -> Qwen 잡담 정제 -> 텍스트 로그.

  python main.py                마이크 (연결될 때까지 대기)
  python main.py --wav a.wav    WAV 파일을 실시간 속도로 흘려 테스트
  python main.py --list         입력 장치 목록
  python main.py --speakers 민수,지영   목소리를 먼저 등록하고 이름으로 표시
  python main.py --no-diarize   화자분리 끄기
"""
import argparse
import collections
import contextlib
import ctypes
import glob
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import unicodedata
import urllib.request
import wave
from datetime import datetime
from pathlib import Path

import numpy as np
import sounddevice as sd
import transcribe_cpp

HERE = Path(__file__).resolve().parent
STT_MODEL = r"C:\transcribe.cpp\cohere-transcribe-2.0-Q8_0.gguf"
DIAR_MODEL = HERE / "models/Nemotron-3-Diarization-Q8_0.gguf"
LLAMA_SERVER = r"C:\llama-cuda\llama-server.exe"
HF_HUB = Path.home() / ".cache/huggingface/hub"
QWEN_MODELS = {
    "qwen3": "models--unsloth--Qwen3-4B-Instruct-2507-GGUF/snapshots/*/*.gguf",
    "qwen3.5": "models--unsloth--Qwen3.5-4B-GGUF/snapshots/*/*.gguf",
}

RATE = 16000
BLOCK = 480                # 30ms
PREROLL = 10               # 발화 시작 전 포함할 블록 수 (300ms)
ONSET = 3                  # 연속 90ms 이상 소리가 나야 발화로 판정
SOFT_MAX_SEC = 12          # 이보다 길면 짧은 쉼에서도 문장을 끊음
HARD_MAX_SEC = 25          # 무조건 끊음
PARTIAL_SEC = 0.5          # 임시 자막 갱신 주기
PARTIAL_MIN_SEC = 1.0      # 이보다 짧은 조각은 오인식이 잦아 임시 자막을 띄우지 않음
DIAR_FEED = 5              # 화자분리 모델에 한 번에 넘기는 블록 수 (150ms)
DIAR_FLUSH_SEC = 1.5       # 입력이 끝났을 때 지연분(최대 1.06초)을 밀어내는 무음 길이
MIN_TURN_MS = 400          # 이보다 짧게 끼어든 화자 전환은 오차로 보고 앞사람 말에 합침
ENROLL_SEC = 8             # 목소리 등록에 필요한 1인당 말하기 길이
MIC_TIMEOUT = 3            # 이 시간 동안 입력이 없으면 마이크가 끊긴 것으로 판단

SYSTEM_PROMPT = """너는 음성인식 기록을 거르는 서기다. [현재 발화] 하나를 판정하고, 필요 없는 말을 지운다.

keep=false (잡담): 인사, 날씨·식사·취미 같은 사담, 농담, 감탄사나 맞장구, 혼잣말, 한두 단어뿐이라 내용을 알 수 없는 조각.
keep=true (기록): 업무·학습·일정·결정·할 일·요청·질문·문제·정보 등 나중에 다시 볼 가치가 있는 말.

text 작성 규칙: 지우기만 한다. 고쳐 쓰지 않는다.
- [현재 발화]를 그대로 베끼되 "어", "음", "아" 같은 군말, 말더듬, 잡담 부분만 지운다.
- 남긴 단어는 한 글자도 바꾸지 않는다. 어미, 말투, 어순, 외국어도 그대로 둔다. 번역하지 않는다.
- 단어를 새로 넣지 않는다. 끊긴 말은 끊긴 채로 둔다. 질문에 답하지 않는다.
- [이전 발화]는 판정할 때만 참고하고 text에 절대 옮기지 않는다. 맨 앞의 "이름:"은 말한 사람이다.
- keep=false이면 text는 빈 문자열이다.

예시:
"어 그 내일 회의는 음 세 시로 세 시로 옮기죠" -> {"keep": true, "text": "내일 회의는 세 시로 옮기죠"}
"아 배고프다 점심 뭐 먹지" -> {"keep": false, "text": ""}
"하하 진짜 웃기네 아 맞다 서버 재시작 해야 돼" -> {"keep": true, "text": "서버 재시작 해야 돼"}
"아예 다른 모델로 좀 조정 해달라고." -> {"keep": true, "text": "아예 다른 모델로 좀 조정 해달라고."}"""

SCHEMA = {
    "type": "object",
    "properties": {"keep": {"type": "boolean"}, "text": {"type": "string"}},
    "required": ["keep", "text"],
    "additionalProperties": False,
}


# ---------------------------------------------------------------- 콘솔 출력
def char_width(c):
    return 2 if unicodedata.east_asian_width(c) in "WF" else 1


class Console:
    """확정된 줄은 위로 쌓고, 인식 중인 자막은 맨 아랫줄에서 계속 갱신한다."""

    def __init__(self):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        self.live = sys.stdout.isatty()
        if self.live:
            os.system("")  # Windows 콘솔의 ANSI 처리 활성화
        self.lock = threading.Lock()
        self.text = ""

    def _draw(self):
        if not self.live:
            return
        room = shutil.get_terminal_size().columns - 5
        tail, used = [], 0
        for c in reversed(self.text):  # 한 줄을 넘으면 최근 내용만 표시
            used += char_width(c)
            if used > room:
                break
            tail.append(c)
        body = "\033[93m▶ " + "".join(reversed(tail)) + "\033[0m" if self.text else ""
        sys.stdout.write("\r\033[2K" + body)
        sys.stdout.flush()

    def partial(self, text):
        with self.lock:
            if not self.live and text and text != self.text:
                print("▶", text, flush=True)
            self.text = text
            self._draw()

    def line(self, text, color="0"):
        with self.lock:
            if self.live:
                sys.stdout.write(f"\r\033[2K\033[{color}m{text}\033[0m\n")
                self._draw()
            else:
                print(text, flush=True)


# ---------------------------------------------------------------- 오디오 입력
def mic_candidates():
    # WDM-KS는 잭이 비어 있어도 장치를 보여주므로 제외한다.
    apis = sd.query_hostapis()
    for wanted in ("Windows WASAPI", "MME"):
        for api in apis:
            if api["name"] == wanted and api["default_input_device"] >= 0:
                yield api["default_input_device"], wanted


def open_mic(device, audio):
    """성공하면 (stream, 이름), 쓸 수 있는 마이크가 없으면 None."""
    sd._terminate()  # 새로 꽂은 장치를 인식하려면 PortAudio를 다시 초기화해야 한다
    sd._initialize()
    if device is not None:
        info = sd.query_devices(device)
        candidates = [(device, sd.query_hostapis(info["hostapi"])["name"])]
    else:
        candidates = list(mic_candidates())

    def callback(indata, frames, t, status):
        audio.put(indata[:, 0].copy())

    for index, api in candidates:
        extra = sd.WasapiSettings(auto_convert=True) if api == "Windows WASAPI" else None
        try:
            stream = sd.InputStream(device=index, samplerate=RATE, channels=1, dtype="float32",
                                    blocksize=BLOCK, callback=callback, extra_settings=extra)
            stream.start()
            return stream, f"{sd.query_devices(index)['name']} ({api})"
        except sd.PortAudioError as e:
            if device is not None:
                raise SystemExit(f"입력 장치 {device}번을 열 수 없습니다: {e}")
    return None


def mic_blocks(device, ui):
    while True:
        audio = queue.Queue()
        opened = open_mic(device, audio)
        if opened is None:
            ui.line("마이크를 기다리는 중... 연결하면 자동으로 시작합니다. (Ctrl+C 종료)", "90")
            while opened is None:
                time.sleep(2)
                opened = open_mic(device, audio)
        stream, name = opened
        ui.line(f"듣는 중: {name}  (Ctrl+C 종료)", "92")
        try:
            while True:
                yield audio.get(timeout=MIC_TIMEOUT), audio.empty()
        except queue.Empty:
            ui.line("마이크 입력이 끊겼습니다. 다시 연결합니다.", "91")
            yield None, True  # 말하던 문장을 마무리
        finally:
            stream.close(ignore_errors=True)


def wav_blocks(path, ui):
    with wave.open(path) as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (RATE, 1, 2):
            raise SystemExit("WAV는 16kHz / 모노 / 16bit여야 합니다: "
                             "ffmpeg -i 입력 -ar 16000 -ac 1 -c:a pcm_s16le 출력.wav")
        pcm = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
    ui.line(f"WAV 재생: {path}", "92")
    start = time.monotonic()
    for i in range(0, len(pcm) - BLOCK + 1, BLOCK):
        ahead = (i + BLOCK) / RATE - (time.monotonic() - start)
        if ahead > 0:
            time.sleep(ahead)
        yield pcm[i:i + BLOCK], ahead > 0
    yield None, True


# ---------------------------------------------------------------- 발화 구간 검출
class Segmenter:
    """주변 소음에 맞춰 기준이 움직이는 음량 기반 발화 검출기."""

    def __init__(self, min_level, silence_sec):
        self.min_level = min_level
        self.silence = round(silence_sec * RATE / BLOCK)
        self.floor = min_level / 3
        self.position = 0  # 지금까지 들어온 샘플 수 (화자분리와 공유하는 시간축)
        self.reset()

    def reset(self):
        self.pre = collections.deque(maxlen=PREROLL + ONSET)
        self.blocks, self.loud, self.quiet = [], 0, 0

    @property
    def speaking(self):
        return bool(self.blocks)

    def audio(self):
        return np.concatenate(self.blocks)

    def feed(self, block):
        """발화가 끝나면 (오디오, 시작 샘플, 말이 끝난 샘플)을, 아니면 None을 반환."""
        if block is None:
            return self._finish() if self.speaking else None
        self.position += len(block)
        rms = float(np.sqrt(np.mean(block * block)))
        loud = rms > max(self.floor * 3, self.min_level)
        rate = 0.1 if rms < self.floor else 0.001 if self.speaking else 0.02
        self.floor += (rms - self.floor) * rate

        if not self.speaking:
            self.pre.append(block)
            self.loud = self.loud + 1 if loud else 0
            if self.loud >= ONSET:
                self.blocks, self.quiet = list(self.pre), 0
            return None

        self.blocks.append(block)
        self.quiet = 0 if loud else self.quiet + 1
        sec = len(self.blocks) * BLOCK / RATE
        limit = self.silence if sec < SOFT_MAX_SEC else min(self.silence, 7)
        if self.quiet >= limit or sec >= HARD_MAX_SEC:
            return self._finish()
        return None

    def _finish(self):
        audio = self.audio()
        result = audio, self.position - len(audio), self.position - self.quiet * BLOCK
        self.reset()
        return result


# ---------------------------------------------------------------- 화자분리
class Diarizer:
    """마이크 소리를 끊김 없이 받아 '누가 언제 말했는지'를 추적한다.

    시간축은 Segmenter.position과 같다. 화자 번호는 먼저 말한 순서이며
    프로그램이 켜져 있는 동안 유지된다.
    """

    def __init__(self, session):
        options = transcribe_cpp.Nemotron3DiarDiarizeOptions(preset="low_latency")
        self.stream = session.stream(family=options)
        self.pending = []
        self.turns, self.processed_ms = (), 0
        self.fed = 0     # 지금까지 넘긴 샘플 수
        self.names = {}  # 화자 번호 -> 등록한 이름

    def feed(self, block):
        self.pending.append(block)
        self.fed += len(block)
        if len(self.pending) >= DIAR_FEED:
            self._push()

    def _push(self):
        update = self.stream.feed(np.concatenate(self.pending))
        self.pending = []
        self.turns, self.processed_ms = update.segments, update.processed_ms

    def feed_silence(self, sec):
        for _ in range(round(sec * RATE / BLOCK)):
            self.feed(np.zeros(BLOCK, np.float32))

    def enroll(self, blocks, names, level, ui):
        """한 명씩 말하게 해 목소리를 익힌다. 같은 스트림을 이어 쓰므로 번호가 유지된다."""
        need = round(ENROLL_SEC * RATE / BLOCK)
        windows = []
        for name in names:
            ui.line(f"[목소리 등록] {name}님만 말해 주세요. {ENROLL_SEC}/{ENROLL_SEC}초가 될 때까지 계속 말하면 됩니다.", "96")
            voice, start, got = Segmenter(level, 0.3), self.fed, 0
            pause = round(0.5 * RATE / BLOCK)           # 이만큼 조용해진 뒤에 시작
            patience = round(5 * RATE / BLOCK)          # 시끄러워도 5초 뒤에는 시작
            for block, _ in blocks:
                if block is None:
                    continue
                voice.feed(block)
                if pause > 0 and patience > 0:  # 앞사람 말이 섞이지 않게 멈출 때까지 버린다
                    pause = round(0.5 * RATE / BLOCK) if voice.speaking else pause - 1
                    patience -= 1
                elif voice.speaking:
                    self.feed(block)
                    got += 1
                    if got % 33 == 0:
                        ui.partial(f"{name}: {got * BLOCK // RATE}/{ENROLL_SEC}초")
                if got >= need:
                    break
            windows.append((name, start * 1000 / RATE, self.fed * 1000 / RATE))
            self.feed_silence(0.5)
        self.feed_silence(DIAR_FLUSH_SEC)
        ui.partial("")
        by_id = {}
        for name, t0, t1 in windows:
            by_id.setdefault(self._speaker(self.turns, t0, t1), []).append(name)
        missed = by_id.pop(None, [])
        for same in by_id.values():
            if len(same) > 1:
                ui.line(f"주의: {', '.join(same)}님의 목소리를 구분하지 못했습니다. "
                        "한 명만 말했는지 확인하고 다시 실행해 보세요.", "91")
        if missed:
            ui.line(f"주의: {', '.join(missed)}님의 목소리를 등록하지 못했습니다.", "91")
        self.names = {i: "/".join(same) for i, same in by_id.items()}
        ui.line(f"등록 완료: {', '.join(self.names.values()) or '없음'}", "92")

    def name(self, speaker):
        return self.names.get(speaker, f"화자 {speaker}") if speaker else None

    @staticmethod
    def _speaker(turns, t0, t1):
        """구간과 가장 많이 겹치는 화자. 겹치는 사람이 없으면 가장 가까운 화자."""
        overlap = collections.Counter()
        nearest, gap = None, 1000
        for turn in turns:
            shared = min(t1, turn.t1_ms) - max(t0, turn.t0_ms)
            if shared > 0:
                overlap[turn.speaker_id] += shared
            elif -shared < gap:
                nearest, gap = turn.speaker_id, -shared
        return overlap.most_common(1)[0][0] if overlap else nearest

    def split(self, text, words, start_ms):
        """확정된 문장을 [(화자 이름 또는 None, 텍스트)]로 나눈다."""
        # turns는 시간순이 아니라 화자별로 묶여 있으므로 시간으로 골라낸다
        end_ms = start_ms + max((w.t1_ms for w in words), default=0)
        turns = [t for t in self.turns if t.t1_ms > start_ms - 1000 and t.t0_ms < end_ms + 1000]
        runs = []  # [화자, 시작, 끝, 단어들]
        for w in words:
            t0, t1 = start_ms + w.t0_ms, start_ms + w.t1_ms
            speaker = self._speaker(turns, t0, max(t1, t0 + 1))
            if runs and speaker in (runs[-1][0], None):
                runs[-1][2] = t1
                runs[-1][3].append(w.text.strip())
            else:
                runs.append([speaker, t0, t1, [w.text.strip()]])
        merged = []
        for run in runs:
            short = run[2] - run[1] < MIN_TURN_MS
            if merged and (short or run[0] == merged[-1][0]):
                merged[-1][2] = run[2]
                merged[-1][3] += run[3]
            elif merged and merged[-1][2] - merged[-1][1] < MIN_TURN_MS:
                merged[-1] = [run[0], merged[-1][1], run[2], merged[-1][3] + run[3]]
            else:
                merged.append(run)
        if len(merged) <= 1:
            return [(self.name(merged[0][0]) if merged else None, text)]
        return [(self.name(speaker), " ".join(parts)) for speaker, _, _, parts in merged]


def label(speaker, text):
    return f"{speaker}: {text}" if speaker else text


# ---------------------------------------------------------------- Qwen
def kill_with_parent(proc):
    """콘솔 창을 그냥 닫아도 llama-server가 남지 않도록 Job Object에 묶는다."""
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateJobObjectW.restype = ctypes.c_void_p
    k32.SetInformationJobObject.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
    k32.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    job = k32.CreateJobObjectW(None, None)
    info = (ctypes.c_byte * 144)()  # JOBOBJECT_EXTENDED_LIMIT_INFORMATION (x64)
    ctypes.c_uint32.from_buffer(info, 16).value = 0x2000  # KILL_ON_JOB_CLOSE
    ok = k32.SetInformationJobObject(job, 9, info, len(info)) and \
        k32.AssignProcessToJobObject(job, int(proc._handle))
    if not ok:
        raise ctypes.WinError(ctypes.get_last_error())
    return job  # 핸들은 프로세스가 끝날 때 OS가 닫는다


FILLERS = {"어", "음", "엄", "흠", "아", "으음"}


def letters(text):
    """공백과 문장부호를 뺀 글자만."""
    return "".join(c for c in text.lower() if c.isalnum())


def only_deleted(original, result):
    """result가 original에서 글자를 지우기만 해서 만들어졌는가 (추가·변경·순서 바꿈 없음)."""
    rest = iter(letters(original))
    return all(c in rest for c in letters(result))


def strip_fillers(text):
    """Qwen 결과를 쓸 수 없을 때: 원문에서 군말과 바로 반복된 단어만 지운다."""
    kept = []
    for word in text.split():
        if letters(word) in FILLERS:
            continue
        if kept and letters(word) and letters(word) == letters(kept[-1]):
            kept[-1] = word
        else:
            kept.append(word)
    return " ".join(kept)


class Qwen:
    def __init__(self, model, port, log_path):
        self.url = f"http://127.0.0.1:{port}"
        self.log = open(log_path, "w", encoding="utf-8")
        self.proc = subprocess.Popen(
            [LLAMA_SERVER, "-m", model, "--host", "127.0.0.1", "--port", str(port),
             "-ngl", "all", "-c", "4096", "-np", "1", "--reasoning", "off", "--no-ui"],
            stdout=self.log, stderr=subprocess.STDOUT,
            # Ctrl+C가 서버에 전달되면 남은 문장을 정제할 수 없으므로 그룹을 분리
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
        self.job = kill_with_parent(self.proc)

    def wait_ready(self, timeout=120):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                break
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=2):
                    return
            except OSError:
                time.sleep(0.3)
        raise SystemExit(f"llama-server를 시작하지 못했습니다. 로그: {self.log.name}")

    def refine(self, text, context):
        before = "\n".join(context) or "(없음)"
        body = {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"[이전 발화]\n{before}\n\n[현재 발화]\n{text}"},
            ],
            "temperature": 0,
            "max_tokens": 512,
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "refined", "strict": True, "schema": SCHEMA}},
        }
        req = urllib.request.Request(self.url + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            out = json.loads(json.load(r)["choices"][0]["message"]["content"])
        if not out["keep"]:
            return ""
        result = out["text"].strip()
        return result if result and only_deleted(text, result) else strip_fillers(text)

    def close(self):
        self.proc.terminate()
        self.proc.wait(10)
        self.log.close()


def append(path, when, text):
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"[{when:%H:%M:%S}] {text}\n")


def refine_worker(qwen, jobs, clean_path, ui):
    context = collections.deque(maxlen=3)
    while (job := jobs.get()) is not None:
        when, speaker, text = job
        try:
            result = qwen.refine(text, context)
        except Exception as e:  # 정제에 실패해도 내용은 잃지 않는다
            ui.line(f"  ! Qwen 오류, 원문 저장: {e}", "91")
            append(clean_path, when, f"(미정제) {label(speaker, text)}")
        else:
            if result:
                append(clean_path, when, label(speaker, result))
                ui.line(f"  └ 저장: {label(speaker, result)}", "92")
            else:
                ui.line(f"  └ 잡담 제외: {label(speaker, text)}", "90")
        context.append(label(speaker, text))


# ---------------------------------------------------------------- 메인
def main():
    ap = argparse.ArgumentParser(description="실시간 자막 + Qwen 잡담 정제 로그")
    ap.add_argument("--wav", help="마이크 대신 쓸 16kHz 모노 WAV")
    ap.add_argument("--device", type=int, help="입력 장치 번호 (--list 참고)")
    ap.add_argument("--list", action="store_true", help="입력 장치 목록만 출력")
    ap.add_argument("--lang", default="ko")
    ap.add_argument("--qwen", choices=QWEN_MODELS, default="qwen3")
    ap.add_argument("--speakers", help="목소리를 등록할 사람 이름 (쉼표로 구분, 최대 8명)")
    ap.add_argument("--no-diarize", action="store_true", help="화자분리 끄기")
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--level", type=float, default=0.008, help="발화로 볼 최소 음량 (작을수록 민감)")
    ap.add_argument("--silence", type=float, default=0.7, help="문장을 끊는 침묵 길이(초)")
    args = ap.parse_args()

    ui = Console()
    if args.list:
        print(sd.query_devices())
        return

    found = glob.glob(str(HF_HUB / QWEN_MODELS[args.qwen]))
    diar_files = [] if args.no_diarize else [DIAR_MODEL]
    for path in (STT_MODEL, LLAMA_SERVER, *diar_files, *(found or [QWEN_MODELS[args.qwen]])):
        if not os.path.exists(path):
            raise SystemExit(f"파일이 없습니다: {path}")

    if args.speakers is None and not args.no_diarize and not args.wav and sys.stdin.isatty():
        args.speakers = input("대화할 사람 이름을 쉼표로 입력하세요 (예: 민수,지영 / 등록 없이 시작하려면 Enter): ")
    names = list(dict.fromkeys(n.strip() for n in (args.speakers or "").split(",") if n.strip()))
    if len(names) > 8:
        raise SystemExit("화자는 최대 8명까지 등록할 수 있습니다.")

    logs = HERE / "logs"
    logs.mkdir(exist_ok=True)
    stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
    raw_path, clean_path = logs / f"{stamp}_raw.txt", logs / f"{stamp}_clean.txt"

    transcribe_cpp.set_log_callback(lambda *a: None)
    ui.line("모델 로딩 중... (첫 추론 준비에 20~30초 걸립니다)", "90")
    qwen = Qwen(found[0], args.port, logs / "llama-server.log")
    jobs = queue.Queue()
    worker = None
    try:
        with contextlib.ExitStack() as stack:
            model = stack.enter_context(transcribe_cpp.Model(STT_MODEL))
            session = stack.enter_context(model.session())
            diarizer = None
            if not args.no_diarize:
                diar_model = stack.enter_context(transcribe_cpp.Model(str(DIAR_MODEL)))
                diar_session = stack.enter_context(diar_model.diarize_session())
                # 셰이더를 미리 준비한다. 아래에서 스트림을 새로 열므로 기록은 남지 않는다.
                warm_diar = Diarizer(diar_session)
                for _ in range(100):
                    warm_diar.feed(np.zeros(BLOCK, np.float32))
                diarizer = Diarizer(diar_session)

            def stt(audio, timestamps="none"):
                return session.run(audio, language=args.lang, timestamps=timestamps)

            warm = np.random.default_rng(0).normal(0, 0.01, RATE * 10).astype(np.float32)
            for sec in (10, 3, 1):
                stt(warm[:RATE * sec])
            qwen.wait_ready()
            qwen.refine("안녕하세요", [])
            ui.line(f"준비 완료: STT {model.device.description} / Qwen {Path(found[0]).name}"
                    f" / 화자분리 {'켜짐' if diarizer else '꺼짐'}", "92")

            worker = threading.Thread(target=refine_worker, args=(qwen, jobs, clean_path, ui))
            worker.start()

            waiting = collections.deque()  # 화자 판정을 기다리는 확정 문장

            def finalize(audio, start, speech_end):
                result = stt(audio, "word" if diarizer else "none")
                text = result.text.strip()
                ui.partial(text)
                if text:
                    ms = 1000 / RATE
                    waiting.append((datetime.now(), text, result.words, start * ms, speech_end * ms))

            def emit_ready():
                """화자분리가 문장 끝까지 따라온 것부터 순서대로 출력한다."""
                while waiting and (diarizer is None or diarizer.processed_ms >= waiting[0][4]):
                    when, text, words, start_ms, _ = waiting.popleft()
                    parts = diarizer.split(text, words, start_ms) if diarizer else [(None, text)]
                    if not waiting and not seg.speaking:
                        ui.partial("")
                    for speaker, part in parts:
                        ui.line(f"[{when:%H:%M:%S}] {label(speaker, part)}")
                        append(raw_path, when, label(speaker, part))
                        jobs.put((when, speaker, part))

            def feed(block):
                """블록 하나를 처리한다. None이면 말하던 문장과 대기 중인 문장을 모두 마무리."""
                done = seg.feed(block)
                if done is not None:
                    finalize(*done)
                if diarizer and block is not None:
                    diarizer.feed(block)
                elif diarizer and waiting:
                    diarizer.feed_silence(DIAR_FLUSH_SEC)
                    seg.position = diarizer.fed
                emit_ready()
                return done is not None

            seg = Segmenter(args.level, args.silence)
            last = 0.0
            blocks = wav_blocks(args.wav, ui) if args.wav else mic_blocks(args.device, ui)
            try:
                if diarizer and names:
                    diarizer.enroll(blocks, names, args.level, ui)
                    seg.position = diarizer.fed
                    ui.line("이제 자유롭게 대화하세요.", "92")
                for block, caught_up in blocks:
                    if feed(block):
                        continue
                    if (caught_up and len(seg.blocks) * BLOCK >= PARTIAL_MIN_SEC * RATE
                            and time.monotonic() - last >= PARTIAL_SEC):
                        ui.partial(stt(seg.audio()).text.strip())
                        last = time.monotonic()
            except KeyboardInterrupt:
                feed(None)
            finally:
                blocks.close()
    except KeyboardInterrupt:
        pass
    finally:
        if worker:
            if jobs.qsize():
                ui.line("남은 문장을 정제하는 중...", "90")
            jobs.put(None)
            worker.join()
        qwen.close()
    if raw_path.exists():
        ui.line(f"원문:   {raw_path}\n정제본: {clean_path if clean_path.exists() else '(저장할 내용 없음)'}", "92")


if __name__ == "__main__":
    main()
