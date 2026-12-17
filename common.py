"""서버와 클라이언트가 함께 쓰는 값. 모델이나 마이크 라이브러리는 여기서 부르지 않는다."""
import os
import unicodedata
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
KEY_FILE = HERE / "api_key.txt"

RATE = 16000
BLOCK = 480                # 30ms
PORT = 8765
MAX_SPEAKERS = 8


class Fix(NamedTuple):
    """사용자가 이름을 고쳐 달라고 한 것. 소리 블록 사이에 끼워 보낸다."""
    number: int            # 등록한 순서 (1부터). 0이면 미등록
    back: int              # 몇 번째 전 말인지 (0이면 방금 한 말)


def saved_key():
    """환경변수 STT_API_KEY, 없으면 api_key.txt. 둘 다 없으면 None."""
    key = os.environ.get("STT_API_KEY", "").strip()
    if not key and KEY_FILE.exists():
        key = KEY_FILE.read_text(encoding="utf-8").strip()
    return key or None


def parse_names(text):
    text = unicodedata.normalize("NFC", text or "")  # Mac에서 복사한 한글은 자모가 풀려 있을 수 있다
    names = list(dict.fromkeys(n.strip() for n in text.split(",") if n.strip()))
    if len(names) > MAX_SPEAKERS:
        raise SystemExit(f"화자는 최대 {MAX_SPEAKERS}명까지 등록할 수 있습니다.")
    return names


def label(speaker, text):
    return f"{speaker}: {text}" if speaker else text


def notice(text, level="info"):
    return {"type": "notice", "level": level, "text": text}
