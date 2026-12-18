"""마이크 소리를 server.py로 보내고 돌아온 자막을 표시한다. 모델과 GPU가 필요 없다 (Windows, Mac).

  python client.py                          같은 PC의 서버에 접속
  python client.py --server 100.x.y.z       다른 PC의 서버에 접속
  python client.py --wav samples/test_ko.wav   마이크 대신 WAV로 테스트

접속 키는 환경변수 STT_API_KEY, api_key.txt, 직접 입력 순서로 찾는다.
"""
import argparse
import getpass
import json
import sys
import threading

import numpy as np
import sounddevice as sd
from websockets.exceptions import ConnectionClosed, InvalidStatus
from websockets.sync.client import connect

from common import PORT, Fix, parse_names, saved_key
from terminal import Console, ask_names, enter_pressed, mic_blocks, pausable, show, wav_blocks


def to_pcm(block):
    return np.clip(np.round(block * 32768), -32768, 32767).astype("<i2").tobytes()


def receive(ws, ui, state):
    """서버가 보낸 결과를 연결이 닫힐 때까지 표시한다."""
    try:
        for message in ws:
            event = json.loads(message)
            if event["type"] in ("done", "error"):
                state["end"] = event
            elif event["type"] == "ready":
                state["ready"].set()
            else:
                show(ui, event)
                if event["type"] in ("hold", "started"):
                    state[event["type"]].set()
    except ConnectionClosed:
        pass
    finally:
        state["closed"].set()
        state["ready"].set()


def main():
    ap = argparse.ArgumentParser(description="실시간 자막 클라이언트")
    ap.add_argument("--server", default="127.0.0.1", help="서버 PC의 주소")
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--wav", help="마이크 대신 쓸 16kHz 모노 WAV")
    ap.add_argument("--device", type=int, help="입력 장치 번호 (--list 참고)")
    ap.add_argument("--list", action="store_true", help="입력 장치 목록만 출력")
    ap.add_argument("--lang", default="ko")
    ap.add_argument("--speakers", help="목소리를 등록할 사람 이름 (쉼표로 구분, 최대 8명)")
    ap.add_argument("--no-diarize", action="store_true", help="화자분리 끄기")
    ap.add_argument("--level", type=float, default=0.008, help="발화로 볼 최소 음량 (작을수록 민감)")
    ap.add_argument("--silence", type=float, default=0.7, help="문장을 끊는 침묵 길이(초)")
    args = ap.parse_args()

    ui = Console()
    if args.list:
        print(sd.query_devices())
        return
    key = saved_key() or getpass.getpass("접속 키: ").strip()
    if args.speakers is None and not args.no_diarize and not args.wav and sys.stdin.isatty():
        args.speakers = ask_names()
    start = {"type": "start", "names": parse_names(args.speakers), "lang": args.lang,
             "level": args.level, "silence": args.silence, "diarize": not args.no_diarize,
             "hold": not args.wav and sys.stdin.isatty()}

    try:
        ws = connect(f"ws://{args.server}:{args.port}", additional_headers={"Authorization": f"Bearer {key}"},
                     compression=None, proxy=None)
    except InvalidStatus as e:
        raise SystemExit("접속 키가 올바르지 않습니다." if e.response.status_code == 401
                         else f"서버가 접속을 거부했습니다: {e}")
    except (OSError, TimeoutError) as e:
        raise SystemExit(f"서버에 연결하지 못했습니다 ({args.server}:{args.port}). "
                         f"서버 화면에 '접속 대기 중'이 떠 있는지 확인하세요.\n{e}")

    state = {"ready": threading.Event(), "closed": threading.Event(),
             "hold": threading.Event(), "started": threading.Event(), "end": None}
    with ws:
        threading.Thread(target=receive, args=(ws, ui, state), daemon=True).start()
        blocks = None
        try:
            ws.send(json.dumps(start))
            while not state["ready"].wait(0.2):
                pass
            if not state["closed"].is_set():
                ui.line(f"서버에 연결됨: {args.server}:{args.port}", "92")
                blocks = wav_blocks(args.wav, ui) if args.wav else mic_blocks(args.device, ui)
                if start["hold"]:
                    blocks = pausable(blocks, ui, state["started"])
                for block, _ in blocks:
                    if state["hold"].is_set() and enter_pressed():
                        state["hold"].clear()
                        ws.send(json.dumps({"type": "go"}))
                    if isinstance(block, Fix):
                        ws.send(json.dumps({"type": "fix", **block._asdict()}))
                    else:
                        ws.send(json.dumps({"type": "flush"}) if block is None else to_pcm(block))
        except (KeyboardInterrupt, ConnectionClosed):
            pass
        finally:
            if blocks:
                blocks.close()
        try:
            if blocks and not state["closed"].is_set():
                ui.line("남은 문장을 기다리는 중...", "90")
                ws.send(json.dumps({"type": "stop"}))
            while not state["closed"].wait(0.2):  # Ctrl+C를 다시 누르면 기다리지 않고 종료
                pass
        except (KeyboardInterrupt, ConnectionClosed):
            pass

    ui.partial("")
    end = state["end"]
    if end is None:
        ui.line("서버와 연결이 끊겼습니다. 그때까지 보낸 내용은 서버의 logs 폴더에 저장됩니다.", "91")
    elif end["type"] == "error":
        ui.line(end["text"], "91")
    else:
        ui.line(f"서버에 저장됨: {end['raw'] or '(인식된 말 없음)'} / {end['clean'] or '(정제본 없음)'}"
                + (f" / {end['translated']}" if end.get("translated") else ""), "92")


if __name__ == "__main__":
    main()
