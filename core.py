"""모델과 음성 처리. main.py와 server.py가 함께 쓴다 (Windows 전용)."""
import collections
import contextlib
import ctypes
import glob
import json
import os
import queue
import re
import subprocess
import threading
import time
import urllib.request
from datetime import datetime
from pathlib import Path

import numpy as np
import transcribe_cpp

from common import BLOCK, HERE, RATE, Fix, label, notice
from speakers import CAMPP_MODEL, Speakers, Turns, load_campp

LOGS = HERE / "logs"
STT_MODEL = r"C:\transcribe.cpp\cohere-transcribe-2.0-Q8_0.gguf"
DIAR_MODEL = HERE / "models/Nemotron-3-Diarization-Q8_0.gguf"
LLAMA_SERVER = r"C:\llama-cuda\llama-server.exe"
HF_HUB = Path.home() / ".cache/huggingface/hub"
QWEN_MODELS = {
    "qwen3": "models--unsloth--Qwen3-4B-Instruct-2507-GGUF/snapshots/*/*.gguf",
    "qwen3.5": "models--unsloth--Qwen3.5-4B-GGUF/snapshots/*/*.gguf",
}

PREROLL = 10               # 발화 시작 전 포함할 블록 수 (300ms)
ONSET = 3                  # 연속 90ms 이상 소리가 나야 발화로 판정
SOFT_MAX_SEC = 12          # 이보다 길면 짧은 쉼에서도 문장을 끊음
HARD_MAX_SEC = 25          # 무조건 끊음
PARTIAL_SEC = 0.5          # 임시 자막 갱신 주기
PARTIAL_MIN_SEC = 1.0      # 이보다 짧은 조각은 오인식이 잦아 임시 자막을 띄우지 않음
DIAR_FLUSH_SEC = 1.5       # 입력이 끝났을 때 지연분(최대 1.06초)을 밀어내는 무음 길이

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


class Transcript:
    """대화 하나의 기록 파일 두 개. 이름을 고치면 이미 저장한 줄도 바꾼다."""

    def __init__(self, raw_path, clean_path):
        self.raw_path, self.clean_path = raw_path, clean_path
        self.lock = threading.Lock()  # 음성 스레드와 정제 스레드가 함께 쓴다
        self.lines = {}               # 번호 -> {when, speaker, raw, clean, mark}

    def _format(self, line, kind):
        mark = line["mark"] if kind == "clean" else ""
        return f"[{line['when']:%H:%M:%S}] {mark}{label(line['speaker'], line[kind])}\n"

    def _append(self, path, line, kind):
        with open(path, "a", encoding="utf-8") as f:
            f.write(self._format(line, kind))

    def add(self, number, when, speaker, text):
        with self.lock:
            self.lines[number] = line = {"when": when, "speaker": speaker, "raw": text, "clean": "", "mark": ""}
            self._append(self.raw_path, line, "raw")

    def add_clean(self, number, text, mark=""):
        with self.lock:
            line = self.lines[number]
            line["clean"], line["mark"] = text, mark
            self._append(self.clean_path, line, "clean")

    def speaker(self, number):
        with self.lock:
            return self.lines[number]["speaker"]

    def rename(self, number, speaker):
        """이름을 바꾸고 파일을 다시 쓴다."""
        with self.lock:
            line = self.lines[number]
            if line["speaker"] == speaker:
                return
            line["speaker"] = speaker
            for path, kind in ((self.raw_path, "raw"), (self.clean_path, "clean")):
                if line[kind]:
                    new = path.with_suffix(".tmp")  # 쓰다가 꺼져도 원래 파일은 남는다
                    new.write_text("".join(self._format(x, kind) for x in self.lines.values() if x[kind]),
                                   encoding="utf-8", newline=os.linesep)
                    os.replace(new, path)


def refine_worker(qwen, jobs, transcript, emit):
    context = collections.deque(maxlen=3)
    while (job := jobs.get()) is not None:
        number, text = job
        try:
            result = qwen.refine(text, context)
        except Exception as e:  # 정제에 실패해도 내용은 잃지 않는다
            emit(notice(f"  ! Qwen 오류, 원문 저장: {e}", "warn"))
            transcript.add_clean(number, text, "(미정제) ")
        else:
            if result:
                transcript.add_clean(number, result)
            emit({"type": "refined", "id": number, "speaker": transcript.speaker(number),
                  "keep": bool(result), "text": result or text})
        context.append(label(transcript.speaker(number), text))


# ---------------------------------------------------------------- 대화 흐름으로 이름 짐작
# Qwen에게 물어봤더니 이야기에 나오기만 한 이름도 말한 사람으로 찍어서, 부르는 말투만 규칙으로 찾는다.
ASKING = re.compile(r"(\?|주세요|주실래요|드립니다|드려요|주시겠어요|봐요|돼|줘|해라|하세요)[.?! ]*$")


def called(text, names):
    """(이 말이 직접 부른 사람, 스스로 이름을 밝힌 사람). 없으면 None."""
    to = me = None
    for name in names:
        n = re.escape(name[-2:])  # 성을 빼고 부르는 경우
        if re.search(rf"(^|\s)(저|저는|전|나|나는|네)\s+{n}(이고|이에요|인데|입니다|이라고|이야|예요)", text):
            me = name
        elif ASKING.search(text) and re.search(
                rf"(^|[\s,.]){n}(님|씨|\s씨|아|야|이)?(,|은 어|은 다|는 어|이 [^ ]+해 "
                r"|\s(이거|이것|혹시|잠|다음|이번|오늘|내일|그거|좀|같이|소리|언제|어떻게|지금))", text):
            to = name
    return to, me


def guess_by_talk(text, last_speaker, last_text, names):
    """목소리가 비슷한 두 사람 중 누가 말했는지 대화 흐름으로 짐작한다. 단서가 없으면 None."""
    to, me = called(text, names)
    if me:
        return me
    if to:  # 자기를 부르며 말하지는 않는다
        return names[1 - names.index(to)]
    to, _ = called(last_text, names)
    return to if to != last_speaker.rstrip("?") else None


# ---------------------------------------------------------------- 엔진
class Engine:
    """모델을 한 번 올려 두고 대화(run)를 차례로 처리한다. run은 한 번에 하나만 부를 것.

    emit(event)로 내보내는 이벤트:
      partial  text                        인식 중인 자막 (빈 문자열이면 지움)
      final    id, time, speaker, text     확정된 문장
      refined  id, speaker, keep, text     같은 id 문장의 정제 결과
      hold     text                        사용자가 Enter를 누르기를 기다리는 중
      started                              등록을 마치고 회의 기록을 시작함
      notice   level, text                 안내문
    emit은 정제 스레드에서도 불리며, 예외를 내면 안 된다.
    """

    def __init__(self, emit, qwen="qwen3", qwen_port=8099, diarize=True):
        found = glob.glob(str(HF_HUB / QWEN_MODELS[qwen]))
        diar_files = [DIAR_MODEL, CAMPP_MODEL] if diarize else []
        for path in (STT_MODEL, LLAMA_SERVER, *diar_files, *(found or [QWEN_MODELS[qwen]])):
            if not os.path.exists(path):
                raise SystemExit(f"파일이 없습니다: {path}")
        LOGS.mkdir(exist_ok=True)
        transcribe_cpp.set_log_callback(lambda *a: None)
        emit(notice("모델 로딩 중... (첫 추론 준비에 20~30초 걸립니다)"))
        with contextlib.ExitStack() as stack:  # 준비하다 실패하면 올린 것을 모두 내린다
            self.qwen = Qwen(found[0], qwen_port, LOGS / "llama-server.log")
            stack.callback(self.qwen.close)
            model = stack.enter_context(transcribe_cpp.Model(STT_MODEL))
            self.session = stack.enter_context(model.session())
            self.diar_session = self.campp = None
            if diarize:
                diar_model = stack.enter_context(transcribe_cpp.Model(str(DIAR_MODEL)))
                self.diar_session = stack.enter_context(diar_model.diarize_session())
                # 셰이더를 미리 준비한다. 대화마다 스트림을 새로 열므로 기록은 남지 않는다.
                warm_diar = Turns(self.diar_session)
                for _ in range(100):
                    warm_diar.feed(np.zeros(BLOCK, np.float32))
                warm_diar.stream.reset()
                self.campp = load_campp()
            warm = np.random.default_rng(0).normal(0, 0.01, RATE * 10).astype(np.float32)
            for sec in (10, 3, 1):
                self.session.run(warm[:RATE * sec], language="ko", timestamps="none")
            self.qwen.wait_ready()
            self.qwen.refine("안녕하세요", [])
            self.stack = stack.pop_all()
        emit(notice(f"준비 완료: STT {model.device.description} / Qwen {Path(found[0]).name}"
                    f" / 화자분리 {'켜짐' if diarize else '꺼짐'}", "ok"))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stack.close()

    def run(self, blocks, emit, names=(), lang="ko", level=0.008, silence=0.7, diarize=True,
            go=None):
        """대화 하나를 끝까지 처리하고 (원문 경로, 정제본 경로)를 반환한다.

        blocks는 (30ms 오디오 또는 None 또는 Fix, 밀린 입력이 없는지)를 내는 제너레이터.
        None은 말하던 문장을 마무리하라는 뜻, Fix는 이름을 고치라는 뜻이다.
        go를 주면 한 사람을 등록할 때마다 hold를 내보내고, go()가 참이 될 때까지
        들어온 소리를 버리며 기다린다. go()는 신호 하나에 한 번만 참이어야 한다.
        """
        stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
        raw_path, clean_path = LOGS / f"{stamp}_raw.txt", LOGS / f"{stamp}_clean.txt"
        turns = Turns(self.diar_session) if diarize and self.diar_session else None
        speakers = Speakers(self.campp) if turns else None
        seg = Segmenter(level, silence)
        transcript = Transcript(raw_path, clean_path)
        recent = collections.deque(maxlen=20)  # 이름을 고칠 수 있는 최근 말 (번호, 텍스트, 소리)
        jobs = queue.Queue()
        waiting = collections.deque()  # Nemotron이 따라오기를 기다리는 확정 문장
        count = 0

        def stt(audio, timestamps="none"):
            return self.session.run(audio, language=lang, timestamps=timestamps)

        def partial(text):
            emit({"type": "partial", "text": text})

        def finalize(audio, start, speech_end):
            result = stt(audio, "word" if turns else "none")
            text = result.text.strip()
            partial(text)
            if text:
                ms = 1000 / RATE
                waiting.append((datetime.now(), text, result.words, audio, start * ms, speech_end * ms))

        def emit_ready():
            """Nemotron이 문장 끝까지 따라온 것부터 순서대로 내보낸다."""
            nonlocal count
            while waiting and (turns is None or turns.processed_ms >= waiting[0][5]):
                when, text, words, audio, start_ms, end_ms = waiting.popleft()
                parts = (speakers.split(audio, text, words, turns.cuts(start_ms, end_ms)) if speakers
                         else [(None, text, None)])
                if not waiting and not seg.speaking:
                    partial("")
                for speaker, part, voice in parts:
                    if speakers and speakers.enrolled and speaker.endswith("?") and recent:
                        two, (key, last, _) = speakers.candidates(voice), recent[-1]
                        if len(two) == 2 and (found := guess_by_talk(part, transcript.speaker(key), last, two)):
                            speaker = f"{found}?"  # 짐작일 뿐이므로 ?를 남기고 목소리 기준에도 반영하지 않는다
                    count += 1
                    transcript.add(count, when, speaker, part)
                    recent.append((count, part, voice))
                    emit({"type": "final", "id": count, "time": f"{when:%H:%M:%S}",
                          "speaker": speaker, "text": part})
                    jobs.put((count, part))

        def feed(block):
            """블록 하나를 처리한다. None이면 말하던 문장과 대기 중인 문장을 모두 마무리."""
            done = seg.feed(block)
            if done is not None:
                finalize(*done)
            if turns and block is not None:
                turns.feed(block)
            elif turns and waiting:
                turns.feed_silence(DIAR_FLUSH_SEC)
                seg.position = turns.fed
            emit_ready()
            return done is not None

        def fix(number, back):
            """사용자가 알려준 대로 이름과 기록을 고치고, 그 목소리를 기준에 반영한다."""
            if not (speakers and speakers.enrolled):
                return emit(notice("목소리를 등록했을 때만 이름을 고칠 수 있습니다.", "warn"))
            if not 0 <= number <= len(speakers.names):
                return emit(notice(f"{number}번은 없습니다. 0~{len(speakers.names)} 중에서 고르세요.", "warn"))
            if not 0 <= back < len(recent):
                return emit(notice("고칠 말을 찾지 못했습니다.", "warn"))
            key, text, voice = recent[-1 - back]
            before, after = transcript.speaker(key), speakers.names[number - 1] if number else "미등록"
            transcript.rename(key, after)
            learned = speakers.teach(key, number - 1 if number else None, voice)
            change = f"이름 고침: {before} → {after}" if before != after else f"이름 확인: {after}"
            emit(notice(f"{change}: {text}"
                        + ("" if learned or not number else "  (짧아서 목소리 기준에는 넣지 않음)"), "ok"))

        def wait(text):
            """go 신호가 오면 True, 기다리다 입력이 끝나면 False."""
            if go is None:
                return True
            emit({"type": "hold", "text": text})
            return any(go() for _ in blocks)

        worker = threading.Thread(target=refine_worker, args=(self.qwen, jobs, transcript, emit))
        worker.start()
        last = 0.0
        try:
            if turns and names:
                speakers.enroll(blocks, names, lambda: Segmenter(level, 0.3), turns, emit, wait)
                seg.position = turns.fed
                if len(speakers.names) == len(names) and wait(
                        "모두 등록했습니다. 회의를 시작하겠습니까? 준비되면 Enter를 누르세요."):
                    emit(notice("회의를 시작합니다. 이제 자유롭게 대화하세요.", "ok"))
                    if go:
                        people = ", ".join(f"{i} {n}" for i, n in enumerate([*speakers.names], 1))
                        emit(notice(f"이름이 틀리면 번호 + Enter: {people}, 0 미등록  "
                                    "(하나 앞의 말은 '2 1'처럼 뒤에 1을 붙임)"))
            emit({"type": "started"})
            for block, caught_up in blocks:
                if isinstance(block, Fix):
                    fix(*block)
                    continue
                if feed(block):
                    continue
                if (caught_up and len(seg.blocks) * BLOCK >= PARTIAL_MIN_SEC * RATE
                        and time.monotonic() - last >= PARTIAL_SEC):
                    partial(stt(seg.audio()).text.strip())
                    last = time.monotonic()
        except KeyboardInterrupt:
            feed(None)
        finally:
            blocks.close()
            if jobs.qsize():
                emit(notice("남은 문장을 정제하는 중..."))
            jobs.put(None)
            worker.join()
            if turns:
                turns.stream.reset()
        return raw_path, clean_path
