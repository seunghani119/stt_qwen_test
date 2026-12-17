"""누가 말했는지 판단한다.

  Nemotron (GPU)  소리를 이어 들으며 말하는 사람이 바뀌는 시점을 찾는다 -> Turns
  ERes2Net (CPU)  목소리를 지문(벡터)으로 바꿔 등록한 사람과 비교해 이름을 붙인다 -> Speakers
"""
import numpy as np
import sherpa_onnx
import transcribe_cpp

from common import BLOCK, HERE, MAX_SPEAKERS, RATE, notice

# 3D-Speaker ERes2Net-base. 한국어 화자 26명으로 18개 모델을 비교해 가장 잘 맞힌 모델
VOICE_MODEL = HERE / "models/eres2net_base_zh-cn.onnx"

DIAR_FEED = 5              # Nemotron에 한 번에 넘기는 블록 수 (150ms)
ENROLL_SEC = 8             # 목소리 등록에 필요한 1인당 말하기 길이
ENROLL_TRIES = 3           # 등록이 잘 안 됐을 때 같은 사람에게 시키는 횟수 (처음 포함)

WINDOW = 50                # 문장 안에서 목소리를 비교하는 창 (블록 수, 1.5초)
HOP = 8                    # 창을 옮기는 간격 (0.24초)
SWITCH_COST = 0.1          # 클수록 한 문장을 여러 화자로 덜 나눔
UNKNOWN = 0.37             # 문장을 나눌 때 '모르는 목소리'에 주는 점수
MIN_PIECE = 10             # 이보다 짧게는 나누지 않음 (0.3초)

SAME_PERSON = 0.62         # 등록한 두 지문이 이보다 비슷하면 같은 사람일 수 있음
STEADY = 0.50              # 등록 음성의 앞뒤가 이보다 다르면 여러 명이 섞였을 수 있음
STRANGER = 0.35            # 누구와도 이만큼 비슷하지 않으면 등록하지 않은 사람
SURE = 0.40                # 이름을 확신하는 최소 유사도
MARGIN = 0.05              # 2등과 이만큼 차이 나야 확신
LONG_ENOUGH = 50           # 새 화자로 판단하려면 필요한 말 길이 (1.5초)

# 회의 중 목소리 기준 보강. 한국어 화자 13명으로 고르고 다른 13명으로 확인한 값
LEARN_SURE = 0.50          # 이만큼 비슷하고
LEARN_LONG = 100           # 이만큼 길게 말했을 때만 스스로 보강한다 (3초)
LEARN_WEIGHT = 0.3         # 스스로 들은 말의 비중. 나머지는 처음 등록한 목소리
LEARN_KEEP = 8             # 최근 몇 문장을 쓸지
TEACH_LONG = 33            # 사용자가 고쳐 준 말이 이보다 짧으면 이름만 바꾼다 (1초)
TEACH_WEIGHT = 0.5         # 사용자가 고쳐 준 말의 비중
TEACH_KEEP = 5


def load_voice_model():
    return sherpa_onnx.SpeakerEmbeddingExtractor(
        sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(VOICE_MODEL), num_threads=2))


class Turns:
    """Nemotron에 소리를 끊김 없이 넘기고 화자가 바뀌는 시점을 얻는다.

    시간축은 Segmenter.position과 같다. 비슷한 목소리를 한 사람으로 묶는 일이 잦아
    화자 번호는 쓰지 않고 바뀌는 시점만 쓴다.
    """

    def __init__(self, session):
        options = transcribe_cpp.Nemotron3DiarDiarizeOptions(preset="low_latency")
        self.stream = session.stream(family=options)
        self.pending = []
        self.turns, self.processed_ms = (), 0
        self.fed = 0  # 지금까지 넘긴 샘플 수

    def feed(self, block):
        self.pending.append(block)
        self.fed += len(block)
        if len(self.pending) >= DIAR_FEED:
            update = self.stream.feed(np.concatenate(self.pending))
            self.pending = []
            self.turns, self.processed_ms = update.segments, update.processed_ms

    def feed_silence(self, sec):
        for _ in range(round(sec * RATE / BLOCK)):
            self.feed(np.zeros(BLOCK, np.float32))

    def cuts(self, start_ms, end_ms):
        """구간 안에서 화자가 바뀌는 시각들 (구간 시작부터 잰 초)."""
        # turns는 시간순이 아니라 화자별로 묶여 있으므로 시간으로 골라낸다
        near = [t for t in self.turns if t.t1_ms > start_ms and t.t0_ms < end_ms]
        found, before, seen = [], None, 0
        for now in np.arange(start_ms, end_ms, 40):
            active = [t for t in near if t.t0_ms <= now < t.t1_ms]
            if not active:
                continue
            speaker = max(active, key=lambda t: t.t0_ms).speaker_id  # 겹치면 늦게 시작한 사람
            if before not in (None, speaker):
                found.append(((seen + now) / 2 - start_ms) / 1000)
            before, seen = speaker, now
        return found


def unit(vector):
    return vector / np.linalg.norm(vector)


def voiced_blocks(audio):
    """(소리가 있는 블록들, 각 블록의 원래 번호). 쉼과 앞뒤 침묵은 지문을 흐리므로 뺀다."""
    blocks = audio[:len(audio) // BLOCK * BLOCK].reshape(-1, BLOCK)
    if not len(blocks):
        return blocks, np.array([], int)
    rms = np.sqrt(np.mean(blocks * blocks, axis=1))
    smooth = np.convolve(rms, np.ones(5) / 5, "same")[:len(rms)]
    index = np.flatnonzero(smooth > 0.15 * np.percentile(smooth, 90))
    return blocks[index], index


class Speakers:
    """대화 하나 동안의 화자 이름과 목소리 지문."""

    def __init__(self, model):
        self.model = model
        self.names, self.prints = [], []
        self.enrolled = False
        self.base = []     # 처음 등록한 지문. 보강해도 항상 남겨 둔다
        self.heard = []    # 사람마다 스스로 확신한 말의 지문들
        self.taught = {}   # 문장 번호 -> (사람 번호, 사용자가 고쳐 준 말의 지문)

    def embed(self, blocks):
        stream = self.model.create_stream()
        stream.accept_waveform(RATE, np.ascontiguousarray(blocks).reshape(-1))
        stream.input_finished()
        vector = np.array(self.model.compute(stream))
        return unit(vector)

    # ------------------------------------------------------------ 등록
    def enroll(self, blocks, names, make_segmenter, turns, emit, wait):
        """한 명씩 말하게 해 지문을 저장한다. 문제가 있으면 그 사람만 다시 등록한다."""
        for i, name in enumerate(names):
            if i and not wait(f"다음 사람({name}님) 목소리를 등록하겠습니까? 준비되면 Enter를 누르세요."):
                return
            for attempt in range(1, ENROLL_TRIES + 1):
                emit(notice(f"[목소리 등록] {name}님만 말해 주세요. {ENROLL_SEC}/{ENROLL_SEC}초가 될 때까지 "
                            "계속 말하면 됩니다.", "guide"))
                audio = self._listen(blocks, name, make_segmenter(), turns, emit)
                emit({"type": "partial", "text": ""})
                if audio is None:
                    emit(notice(f"주의: 소리가 끊겨 {name}님을 등록하지 못했습니다.", "warn"))
                    return
                vector, problem = self._check(audio)
                if problem is None:
                    break
                after = ("그대로 진행하지만 이름이 틀릴 수 있습니다." if attempt == ENROLL_TRIES
                         else f"{name}님만 다시 등록합니다.")
                emit(notice(f"주의: {problem} {after}", "warn"))
            self.names.append(name)
            self.prints.append(vector)
            self.base.append(vector)
            self.heard.append([])
            self.enrolled = True
            emit(notice(f"{name}님 등록 완료", "ok"))

    @staticmethod
    def _listen(blocks, name, voice, turns, emit):
        need = round(ENROLL_SEC * RATE / BLOCK)
        pause = round(0.5 * RATE / BLOCK)      # 앞사람 말이 섞이지 않게 이만큼 조용해진 뒤 시작
        patience = round(5 * RATE / BLOCK)     # 시끄러워도 5초 뒤에는 시작
        heard = []
        for block, _ in blocks:
            if not isinstance(block, np.ndarray):
                continue
            voice.feed(block)
            turns.feed(block)
            if pause > 0 and patience > 0:
                pause = round(0.5 * RATE / BLOCK) if voice.speaking else pause - 1
                patience -= 1
            elif voice.speaking:
                heard.append(block)
                if len(heard) % 33 == 0:
                    emit({"type": "partial", "text": f"{name}: {len(heard) * BLOCK // RATE}/{ENROLL_SEC}초"})
                if len(heard) >= need:
                    return np.concatenate(heard)
        return None

    def _check(self, audio):
        blocks, _ = voiced_blocks(audio)
        vector, half = self.embed(blocks), len(blocks) // 2
        if float(self.embed(blocks[:half]) @ self.embed(blocks[half:])) < STEADY:
            return vector, "여러 목소리가 섞였거나 소리가 또렷하지 않습니다."
        for name, other in zip(self.names, self.prints):
            if float(vector @ other) > SAME_PERSON:
                return vector, f"{name}님과 목소리가 거의 같게 들립니다."
        return vector, None

    # ------------------------------------------------------------ 회의 중 보강
    def _rebuild(self, who):
        """처음 등록한 지문에 스스로 들은 말과 사용자가 고쳐 준 말을 섞어 지금 쓸 지문을 만든다."""
        vector = self.base[who]
        if self.heard[who]:
            vector = unit((1 - LEARN_WEIGHT) * vector + LEARN_WEIGHT * np.mean(self.heard[who], axis=0))
        taught = [v for w, v in self.taught.values() if w == who][-TEACH_KEEP:]
        if taught:
            vector = unit((1 - TEACH_WEIGHT) * vector + TEACH_WEIGHT * np.mean(taught, axis=0))
        self.prints[who] = vector

    def teach(self, key, who, audio):
        """사용자가 문장 key의 주인을 알려줬다. who가 None이면 등록하지 않은 사람. 지문에 반영했으면 True."""
        blocks, _ = voiced_blocks(audio)
        self.taught.pop(key, None)
        if len(blocks) >= TEACH_LONG:
            vector = self.embed(blocks)
            # 다른 사람의 말로 잘못 보강해 둔 것이 있으면 뺀다
            self.heard = [h if i == who else [v for v in h if float(v @ vector) < 0.95]
                          for i, h in enumerate(self.heard)]
            if who is not None:
                self.taught[key] = who, vector
        for i in range(len(self.base)):
            self._rebuild(i)
        return key in self.taught

    def candidates(self, audio):
        """목소리가 가장 비슷한 두 사람."""
        blocks, _ = voiced_blocks(audio)
        if len(self.names) < 2 or not len(blocks):
            return []
        scores = np.array(self.prints) @ self.embed(blocks)
        return [self.names[i] for i in scores.argsort()[::-1][:2]]

    # ------------------------------------------------------------ 판정
    def segments(self, audio, hints=()):
        """문장 하나를 [(이름, 시작 초, 끝 초)]로 나눈다. hints는 Nemotron이 찾은 전환 시각."""
        blocks, index = voiced_blocks(audio)
        n = len(blocks)
        if n < MIN_PIECE:
            return [("화자 ?", 0.0, len(audio) / RATE)]
        cuts = [0]
        hinted = np.searchsorted(index, [h * RATE / BLOCK for h in hints])
        for c in sorted({*self._changes(blocks), *(int(h) for h in hinted)}):
            if c - cuts[-1] >= MIN_PIECE and n - c >= MIN_PIECE:
                cuts.append(c)
        pieces = [[self._name(self.embed(blocks[a:b]), b - a, len(cuts) > 1), a, b]
                  for a, b in zip(cuts, cuts[1:] + [n])]
        merged = []
        for piece in pieces:
            # 짧고 애매한 조각은 따로 떼지 않고 앞사람 말에 붙인다
            vague = piece[0].endswith("?") and piece[2] - piece[1] < LONG_ENOUGH
            if merged and (vague or merged[-1][0].rstrip("?") == piece[0].rstrip("?")):
                if not vague:
                    merged[-1][0] = min(merged[-1][0], piece[0], key=len)
                merged[-1][2] = piece[2]
            elif len(merged) == 1 and merged[0][0].endswith("?") and merged[0][2] < LONG_ENOUGH:
                merged[0] = [piece[0], 0, piece[2]]
            else:
                merged.append(piece)
        return [(name, index[a] * BLOCK / RATE, (index[b - 1] + 1) * BLOCK / RATE) for name, a, b in merged]

    def _changes(self, blocks):
        """지문을 짧은 창으로 비교해 목소리가 바뀌는 블록 번호들을 찾는다."""
        n = len(blocks)
        if n < WINDOW + 2 * HOP or not self.prints:
            return []
        starts = list(range(0, n - WINDOW + 1, HOP))
        known = np.array([self.embed(blocks[s:s + WINDOW]) for s in starts]) @ np.array(self.prints).T
        scores = np.column_stack([known, np.full(len(starts), UNKNOWN)])
        # 칸마다 그 칸을 덮는 창들의 평균 점수
        cell = np.array([scores[[i for i, s in enumerate(starts) if s <= c < s + WINDOW] or [-1]].mean(axis=0)
                         for c in range(0, n, HOP)])
        # 화자를 바꿀 때마다 벌점을 주고 점수 합이 가장 큰 순서를 찾는다 (Viterbi)
        total, back = cell[0], []
        for row in cell[1:]:
            best = int(total.argmax())
            move = total[best] - SWITCH_COST > total
            back.append(np.where(move, best, np.arange(len(total))))
            total = np.where(move, total[best] - SWITCH_COST, total) + row
        path = [int(total.argmax())]
        for step in reversed(back):
            path.append(int(step[path[-1]]))
        path.reverse()
        return [i * HOP for i in range(1, len(path)) if path[i] != path[i - 1]]

    def _name(self, vector, length, partial):
        """가장 비슷한 사람의 이름. 확신이 없으면 뒤에 ?를 붙인다."""
        scores = np.array([float(vector @ p) for p in self.prints])
        order = scores.argsort()[::-1]
        if not len(scores) or scores[order[0]] < STRANGER:
            if self.enrolled:
                return "미등록" if length >= LONG_ENOUGH else f"{self.names[order[0]]}?"
            if (length >= LONG_ENOUGH or not self.names and not partial) and len(self.names) < MAX_SPEAKERS:
                self.names.append(f"화자 {len(self.names) + 1}")
                self.prints.append(vector)
                return self.names[-1]
            if not self.names:
                return "화자 ?"
        best = order[0]
        sure = scores[best] >= SURE and (len(order) < 2 or scores[best] - scores[order[1]] >= MARGIN)
        if sure and not self.enrolled and length >= LONG_ENOUGH:  # 등록하지 않았으면 들을수록 지문을 다듬는다
            self.prints[best] = unit(self.prints[best] * 0.8 + vector * 0.2)
        elif sure and self.enrolled and length >= LEARN_LONG and scores[best] >= LEARN_SURE:
            self.heard[best] = [*self.heard[best], vector][-LEARN_KEEP:]
            self._rebuild(best)
        return self.names[best] + ("" if sure else "?")

    def split(self, audio, text, words, hints):
        """확정된 문장을 [(이름, 텍스트, 소리)]로 나눈다. 단어는 가운데 시각을 보고 나눠 담는다."""
        parts = self.segments(audio, hints)
        if len(parts) == 1 or not words:
            return [(max(parts, key=lambda p: p[2] - p[1])[0], text, audio)]
        edges = [(a[2] + b[1]) / 2 for a, b in zip(parts, parts[1:])]
        groups = [[] for _ in parts]
        for w in words:
            middle = (w.t0_ms + w.t1_ms) / 2000
            groups[sum(middle >= e for e in edges)].append(w.text.strip())
        return [(p[0], " ".join(g), audio[int(p[1] * RATE):int(p[2] * RATE)]) for p, g in zip(parts, groups) if g]
