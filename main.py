"""마이크 -> Cohere STT 실시간 자막 + Nemotron + ERes2Net 화자 구분 -> Qwen 잡담 정제 -> 텍스트 로그.

한 PC에서 혼자 실행하는 버전. 두 대로 나눠 쓰려면 server.py와 client.py를 실행한다.

  python main.py                마이크 (연결될 때까지 대기)
  python main.py --wav a.wav    WAV 파일을 실시간 속도로 흘려 테스트
  python main.py --list         입력 장치 목록
  python main.py --speakers 민수,지영   목소리를 먼저 등록하고 이름으로 표시
  python main.py --no-diarize   화자분리 끄기
"""
import argparse
import sys
import threading

import sounddevice as sd

from common import parse_names
from core import LANGUAGES, QWEN_MODELS, Engine
from terminal import Console, ask_names, enter_pressed, mic_blocks, pausable, show, wav_blocks


def main():
    ap = argparse.ArgumentParser(description="실시간 자막 + Qwen 잡담 정제 로그")
    ap.add_argument("--wav", help="마이크 대신 쓸 16kHz 모노 WAV")
    ap.add_argument("--device", type=int, help="입력 장치 번호 (--list 참고)")
    ap.add_argument("--list", action="store_true", help="입력 장치 목록만 출력")
    ap.add_argument("--lang", default="ko")
    ap.add_argument("--qwen", choices=QWEN_MODELS, default="qwen3.5")
    ap.add_argument("--speakers", help="목소리를 등록할 사람 이름 (쉼표로 구분, 최대 8명)")
    ap.add_argument("--no-diarize", action="store_true", help="화자분리 끄기")
    ap.add_argument("--port", type=int, default=8099, help="llama-server가 쓸 포트")
    ap.add_argument("--level", type=float, default=0.008, help="발화로 볼 최소 음량 (작을수록 민감)")
    ap.add_argument("--silence", type=float, default=0.7, help="문장을 끊는 침묵 길이(초)")
    ap.add_argument("--translate", default="en", choices=[*LANGUAGES, "off"],
                    help="저장한 문장을 번역할 언어 (off: 번역 안 함)")
    args = ap.parse_args()

    ui = Console()
    if args.list:
        print(sd.query_devices())
        return
    if args.speakers is None and not args.no_diarize and not args.wav and sys.stdin.isatty():
        args.speakers = ask_names()
    names = parse_names(args.speakers)

    started = threading.Event()

    def emit(event):
        show(ui, event)
        if event["type"] == "started":
            started.set()

    try:
        with Engine(emit, args.qwen, args.port, not args.no_diarize,
                    None if args.translate == "off" else args.translate) as engine:
            blocks = wav_blocks(args.wav, ui) if args.wav else mic_blocks(args.device, ui)
            go = None
            if not args.wav and sys.stdin.isatty():
                go = enter_pressed
                blocks = pausable(blocks, ui, started)
            raw, clean, trans = engine.run(blocks, emit, names, args.lang, args.level, args.silence, go=go)
    except KeyboardInterrupt:
        return
    if raw.exists():
        ui.line(f"원문:   {raw}\n정제본: {clean if clean.exists() else '(저장할 내용 없음)'}"
                + (f"\n번역:   {trans}" if trans.exists() else ""), "92")


if __name__ == "__main__":
    main()
