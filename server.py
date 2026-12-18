"""모델을 올려 두고 클라이언트(client.py)의 접속을 기다린다. GPU가 있는 Windows PC에서 실행.

  python server.py                     이 PC 안에서만 접속 가능 (테스트용)
  python server.py --host 100.x.y.z    Tailscale 주소로 열기

접속 키는 처음 실행할 때 api_key.txt에 만들어진다. 한 번에 한 명만 접속할 수 있다.

주고받는 메시지 (WebSocket)
  클라이언트 -> 서버   start(설정) 한 번, 이어서 16kHz 모노 int16 PCM(바이너리),
                       flush(마이크가 끊김: 말하던 문장 마무리), stop(종료),
                       fix(number, back: 이름 고치기),
                       go(hold에 대한 답으로 계속 진행. start에 hold=true를 넣었을 때만)
  서버 -> 클라이언트   ready, core.Engine의 이벤트들, error, done
"""
import argparse
import hmac
import ipaddress
import json
import secrets
import threading
import time

import numpy as np
from websockets.exceptions import ConnectionClosed
from websockets.sync.server import serve

from common import BLOCK, Fix, KEY_FILE, MAX_SPEAKERS, PORT, label, notice, saved_key
from core import LANGUAGES, QWEN_MODELS, Engine

MAX_QUEUE = 2000           # 처리가 밀릴 때 쌓아 둘 메시지 수 (30ms씩 약 60초)


def load_or_create_key():
    key = saved_key()
    if key is None:
        key = secrets.token_urlsafe(32)
        KEY_FILE.write_text(key + "\n", encoding="utf-8")
        print(f"접속 키를 새로 만들었습니다: {KEY_FILE}")
    return key


def check_host(host):
    """통신이 암호화되지 않으므로 인터넷에 바로 노출되는 주소로는 열지 않는다."""
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        raise SystemExit(f"--host에는 IP 주소를 넣어 주세요: {host}")
    tailscale = ip.version == 4 and ip in ipaddress.ip_network("100.64.0.0/10")
    if ip.is_unspecified or not (ip.is_private or tailscale):
        raise SystemExit(f"{host}(으)로 열면 음성과 접속 키가 암호화되지 않은 채 인터넷에 노출될 수 있습니다.\n"
                         "Tailscale 주소(100.x.y.z)나 공유기 안쪽 주소를 쓰세요.")


def read_settings(message):
    """클라이언트가 보낸 start 메시지를 확인해 Engine.run에 넘길 값으로 바꾼다."""
    data = json.loads(message)
    if data["type"] != "start":
        raise ValueError("start가 먼저 와야 합니다")
    names = ["".join(c for c in str(n) if c.isprintable()).strip()[:20] for n in data.get("names", [])]
    names = list(dict.fromkeys(n for n in names if n))
    level, silence = float(data.get("level", 0.008)), float(data.get("silence", 0.7))
    if len(names) > MAX_SPEAKERS or not 0 < level < 1 or not 0.1 <= silence <= 10:
        raise ValueError("설정값이 범위를 벗어났습니다")
    return {"names": names, "lang": str(data.get("lang", "ko")), "level": level,
            "silence": silence, "diarize": bool(data.get("diarize", True)),
            "hold": bool(data.get("hold", False))}


def client_blocks(ws, go):
    """받은 소리를 30ms씩 내보낸다. 종료나 연결 끊김이면 말하던 문장을 마무리하고 끝낸다."""
    size = BLOCK * 2
    buffer, ahead = b"", None
    try:
        while True:
            message = ws.recv() if ahead is None else ahead
            try:
                ahead = ws.recv(timeout=0)
            except TimeoutError:
                ahead = None
            if isinstance(message, bytes):
                buffer += message
                while len(buffer) >= size:
                    pcm, buffer = np.frombuffer(buffer[:size], "<i2"), buffer[size:]
                    yield pcm.astype(np.float32) / 32768, ahead is None and len(buffer) < size
                continue
            data = json.loads(message)
            kind = data["type"]
            if kind == "stop":
                break
            elif kind == "go":
                go.release()
            elif kind == "fix":
                yield Fix(int(data["number"]), int(data["back"])), True
            else:
                yield None, True
    except ConnectionClosed:
        pass
    yield None, True


def main():
    ap = argparse.ArgumentParser(description="실시간 자막 서버")
    ap.add_argument("--host", default="127.0.0.1", help="접속을 받을 이 PC의 주소")
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--qwen", choices=QWEN_MODELS, default="qwen3.5")
    ap.add_argument("--qwen-port", type=int, default=8099, help="llama-server가 쓸 포트")
    ap.add_argument("--no-diarize", action="store_true", help="화자분리 모델을 올리지 않음")
    ap.add_argument("--translate", default="en", choices=[*LANGUAGES, "off"],
                    help="저장한 문장을 번역할 언어 (off: 번역 안 함)")
    args = ap.parse_args()
    check_host(args.host)
    expected = f"Bearer {load_or_create_key()}".encode()
    in_use = threading.Lock()

    def say(event):
        """서버 화면에는 상태만 남긴다. 대화 내용은 표시하지 않는다."""
        if event["type"] == "notice":
            print(event["text"], flush=True)

    def check_key(ws, request):
        given = request.headers.get("Authorization", "").encode("utf-8", "replace")
        if not hmac.compare_digest(given, expected):
            say(notice(f"접속 거부 (키가 다름): {ws.remote_address[0]}"))
            return ws.respond(401, "접속 키가 올바르지 않습니다.\n")

    def handle(ws):
        def emit(event):
            try:
                ws.send(json.dumps(event, ensure_ascii=False))
            except ConnectionClosed:
                pass  # 연결이 끊겨도 남은 문장은 끝까지 저장한다

        if not in_use.acquire(blocking=False):
            emit({"type": "error", "text": "다른 사람이 사용 중입니다. 잠시 뒤 다시 접속해 주세요."})
            return
        who = ws.remote_address[0]
        try:
            try:
                settings = read_settings(ws.recv(timeout=10))
            except (ValueError, KeyError, TypeError, AttributeError, TimeoutError) as e:
                emit({"type": "error", "text": f"접속 설정이 잘못됐습니다: {e}"})
                return
            say(notice(f"접속: {who}"))
            emit({"type": "ready"})
            go = threading.Semaphore(0)
            hold = settings.pop("hold")  # 이 값을 보내지 않는 예전 클라이언트는 멈추지 않고 진행한다
            raw, clean, trans = engine.run(client_blocks(ws, go), emit, **settings,
                                    go=(lambda: go.acquire(blocking=False)) if hold else None)
            emit({"type": "done", "raw": raw.name if raw.exists() else None,
                  "clean": clean.name if clean.exists() else None,
                  "translated": trans.name if trans.exists() else None})
            say(notice(f"종료: {label(who, raw.name if raw.exists() else '저장할 내용 없음')}"))
        except ConnectionClosed:
            pass
        except Exception as e:  # 한 대화가 실패해도 서버는 계속 돈다
            say(notice(f"오류: {type(e).__name__}: {e}"))
            emit({"type": "error", "text": "서버에서 처리하지 못했습니다. 서버 화면을 확인해 주세요."})
        finally:
            in_use.release()

    try:
        with Engine(say, args.qwen, args.qwen_port, not args.no_diarize,
                    None if args.translate == "off" else args.translate) as engine:
            with serve(handle, args.host, args.port, process_request=check_key, compression=None,
                       max_size=2 ** 16, max_queue=MAX_QUEUE) as server:
                # Windows에서는 serve_forever가 Ctrl+C를 막으므로 다른 스레드에서 돌린다
                threading.Thread(target=server.serve_forever, daemon=True).start()
                say(notice(f"접속 대기 중: {args.host}:{args.port}  (Ctrl+C 종료)"))
                while True:
                    time.sleep(0.5)
    except KeyboardInterrupt:
        print("서버를 종료했습니다.")


if __name__ == "__main__":
    main()
