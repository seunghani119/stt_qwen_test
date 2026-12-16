#!/bin/bash
# 실행: 터미널에서  bash run_mac.sh
cd "$(dirname "$0")" || exit 1
SERVER=100.90.116.98   # 서버 PC의 Tailscale 주소
if [ ! -f .venv/ready ]; then
  echo "처음 한 번만 필요한 것을 설치합니다..."
  python3 -c 'import sys; sys.exit(sys.version_info < (3, 9))' || { echo "Python 3.9 이상이 필요합니다: https://www.python.org/downloads/"; exit 1; }
  python3 -m venv .venv && .venv/bin/python -m pip install -q -r requirements.txt && touch .venv/ready || { echo "설치하지 못했습니다."; exit 1; }
fi
exec .venv/bin/python client.py --server "$SERVER" "$@"
