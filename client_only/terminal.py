"""콘솔 화면과 마이크. main.py와 client.py가 함께 쓴다 (Windows, Mac)."""
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import unicodedata
import wave

import numpy as np
import sounddevice as sd

from common import BLOCK, RATE, Fix, label

MIC_TIMEOUT = 3            # 이 시간 동안 입력이 없으면 마이크가 끊긴 것으로 판단
COLORS = {"info": "90", "ok": "92", "warn": "91", "guide": "96"}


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


# ---------------------------------------------------------------- 키 입력
typing = []                # Windows에서 아직 Enter를 누르지 않은 글자


def typed_lines():
    """기다리지 않고 확인한다. 지난번 확인 뒤로 Enter까지 친 줄들을 돌려준다."""
    lines = []
    if os.name == "nt":
        import msvcrt
        while msvcrt.kbhit():
            key = msvcrt.getwch()
            if key == "\x03":
                raise KeyboardInterrupt
            elif key in "\r\n":
                lines.append("".join(typing).strip())
                typing.clear()
            elif key == "\b":
                del typing[-1:]
            elif key in "\x00\xe0":  # 방향키 같은 특수 키는 두 글자로 들어온다
                msvcrt.getwch()
            else:
                typing.append(key)
    else:
        import select
        while select.select([sys.stdin], [], [], 0)[0]:
            data = os.read(sys.stdin.fileno(), 1024)  # 터미널은 Enter를 눌러야 입력을 넘겨준다
            if not data:
                break
            lines += [x.strip() for x in data.decode("utf-8", "replace").splitlines()]
    return lines


def enter_pressed():
    return bool(typed_lines())


# ---------------------------------------------------------------- 오디오 입력
def mic_candidates():
    # WDM-KS는 잭이 비어 있어도 장치를 보여주므로 제외한다.
    apis = sd.query_hostapis()
    for wanted in ("Windows WASAPI", "MME", "Core Audio", "ALSA"):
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


def pausable(blocks, ui, started):
    """회의가 시작된 뒤 Enter를 누르면 멈추고, 다시 누르면 이어간다. 멈춘 동안의 소리는 버린다.

    숫자를 치고 Enter를 누르면 Fix를 내보낸다 (멈춘 동안에도).
    """
    ready = paused = False
    try:
        for item in blocks:
            if started.is_set() and not ready:
                ready = True
                enter_pressed()  # 시작하기 전에 눌린 Enter는 무시한다
                ui.line("Enter: 일시정지 / 다시 시작,  Ctrl+C: 종료", "90")
            for typed in typed_lines() if ready else ():
                if typed:
                    if re.fullmatch(r"[0-9]( +[0-9])?", typed):
                        number, _, back = typed.partition(" ")
                        yield Fix(int(number), int(back or 0)), True
                    else:
                        ui.line("알 수 없는 입력입니다. 이름을 고치려면 번호만 치고 Enter를 누르세요.", "90")
                    continue
                paused = not paused
                if paused:
                    ui.line("일시정지했습니다. 지금부터 하는 말은 기록하지 않습니다. 다시 시작하려면 Enter를 누르세요.", "93")
                    yield None, True  # 말하던 문장을 마무리
                else:
                    ui.line("다시 시작합니다.", "92")
            if not paused:
                yield item
    finally:
        blocks.close()


# ---------------------------------------------------------------- 이벤트 표시
def show(ui, event):
    """core.Engine이 내보낸 이벤트를 화면에 그린다. 서버를 거쳐 와도 모양이 같다."""
    kind = event["type"]
    if kind == "partial":
        ui.partial(event["text"])
    elif kind == "final":
        ui.line(f"[{event['time']}] {label(event['speaker'], event['text'])}")
    elif kind == "refined":
        text = label(event["speaker"], event["text"])
        ui.line(f"  └ 저장: {text}" if event["keep"] else f"  └ 잡담 제외: {text}",
                "92" if event["keep"] else "90")
    elif kind == "translated":
        ui.line(f"  └ 번역: {event['text']}", "96")
    elif kind == "hold":
        enter_pressed()  # 물어보기 전에 눌린 Enter는 무시한다
        ui.line(event["text"], "93")
    elif kind == "notice":
        ui.line(event["text"], COLORS.get(event["level"], "0"))


def ask_names_mac():
    """입력창을 띄워 받는다. 터미널 앱이 한글을 치는 순간 꺼지는 Mac이 있어서다. 창을 못 띄우면 None."""
    print("이름 입력창을 띄웠습니다. 안 보이면 다른 창 뒤를 확인하세요.", flush=True)
    script = ("try", "tell current application to activate", "end try",
              'text returned of (display dialog "대화할 사람 이름을 쉼표로 입력하세요.\n예: 민수,지영\n\n'
              '비워 두면 등록 없이 시작합니다." default answer "" with title "실시간 자막" '
              'buttons {"종료", "확인"} default button "확인" cancel button "종료")')
    try:
        done = subprocess.run(["osascript", *(x for line in script for x in ("-e", line))], capture_output=True)
    except OSError:
        return None
    if b"-128" in done.stderr:  # 종료 버튼
        raise SystemExit("종료했습니다.")
    return done.stdout.decode("utf-8", "replace").strip() if done.returncode == 0 else None


def ask_names():
    if sys.platform == "darwin":
        names = ask_names_mac()
        if names is not None:
            return names
    print("대화할 사람 이름을 쉼표로 입력하세요 (예: 민수,지영 / 등록 없이 시작하려면 Enter)")
    if os.name == "nt":
        return input("이름> ")
    os.system("stty iutf8 2>/dev/null")  # 지우기 키가 한글을 바이트가 아니라 글자 단위로 지우게 한다
    while True:
        print("이름> ", end="", flush=True)
        try:
            return sys.stdin.buffer.readline().decode("utf-8")
        except UnicodeDecodeError:  # input()은 여기서 프로그램이 죽는다
            print("글자가 깨져서 들어왔습니다. 다시 입력해 주세요.")
