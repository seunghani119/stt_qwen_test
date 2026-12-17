#!/bin/bash
# 실행: 터미널에서  bash run_mac.sh
# 이름을 입력할 때 문제가 생기면  bash run_mac.sh --speakers 민수,지영
(  # source로 실행해도 터미널 창이 함께 닫히지 않게 괄호로 묶는다
cd "$(dirname "${BASH_SOURCE:-$0}")" || exit 1
SERVER=100.117.43.44   # 서버 PC의 Tailscale 주소
if [ ! -f .venv/ready ] || [ ! -x .venv/bin/python ]; then
  rm -rf .venv   # 윈도우에서 복사해 온 .venv는 맥에서 쓸 수 없다
  echo "처음 한 번만 필요한 것을 설치합니다..."
  python3 -c 'import sys; sys.exit(sys.version_info < (3, 9))' || { echo "Python 3.9 이상이 필요합니다: https://www.python.org/downloads/"; exit 1; }
  python3 -m venv .venv && .venv/bin/python -m pip install -q -r requirements.txt && touch .venv/ready || { echo "설치하지 못했습니다."; exit 1; }
fi
.venv/bin/python -X faulthandler client.py --server "$SERVER" "$@"
code=$?
[ $code -eq 0 ] || echo "프로그램이 오류로 끝났습니다 (코드 $code). 위에 나온 글을 그대로 보내 주세요."
exit $code
)
