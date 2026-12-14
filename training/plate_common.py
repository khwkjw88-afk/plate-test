"""번호판 학습 도구 공용 코드: 글자 목록, 두 줄 번호판을 한 줄로 이어 붙이는 함수."""
import numpy as np
from PIL import Image

DIGITS = list("0123456789")
# 번호판에 쓰이는 한글 (자가용 + 영업용 일부). 필요하면 추가하세요.
HANGUL = list("가나다라마거너더러머버서어저고노도로모보소오조구누두루무부수우주하허호바사아자배")
CHARS = DIGITS + HANGUL            # 모델이 읽는 글자
BLANK = 0                          # CTC 빈 칸은 0번, 글자는 1번부터
IMG_H, IMG_W = 48, 224             # 모델 입력 크기 (한 줄로 이어 붙인 번호판)


def encode(text):
    return [CHARS.index(c) + 1 for c in text if c in CHARS]


def decode_greedy(indices):
    out, prev = [], -1
    for i in indices:
        if i != prev and i != BLANK:
            out.append(CHARS[i - 1])
        prev = i
    return "".join(out)


def split_two_rows(gray):
    """두 줄 번호판(numpy 흑백 배열)을 윗줄/아랫줄로 나눔. 줄 사이의 빈 틈(글자 경계가 가장 적은 곳)을 찾음."""
    h, w = gray.shape
    g = gray.astype(np.float32)
    edge = (np.abs(g[:, 2:] - g[:, :-2]) > 40).sum(axis=1).astype(np.float32)
    edge = np.concatenate([[0], edge, [0]])
    sm = np.convolve(edge, np.ones(5) / 5, mode="same")
    lo, hi = int(h * 0.28), int(h * 0.62)
    ys = lo + int(np.argmin(sm[lo:hi + 1]))
    top_max, bot_max = sm[:ys].max(initial=0), sm[ys:].max(initial=0)
    if not (sm[ys] < 0.55 * min(top_max, bot_max)):
        ys = int(h * 0.42)
    return gray[: ys + 2], gray[max(0, ys - 2):]


def _fit_height(img, h):
    w = max(1, round(img.width * h / img.height))
    return img.resize((w, h), Image.BILINEAR)


def linearize(img, layout):
    """번호판 그림을 모델 입력(IMG_H x IMG_W 흑백)으로 바꿈.
    layout: 'one' = 한 줄, 'two' = 두 줄(윗줄과 아랫줄을 옆으로 이어 붙여 한 줄로 만듦)."""
    img = img.convert("L")
    if layout == "two":
        top, bot = split_two_rows(np.asarray(img))
        top, bot = Image.fromarray(top), Image.fromarray(bot)
        half = IMG_H
        top, bot = _fit_height(top, half), _fit_height(bot, half)
        line = Image.new("L", (top.width + bot.width + 4, half), 255)
        line.paste(top, (0, 0))
        line.paste(bot, (top.width + 4, 0))
    else:
        line = _fit_height(img, IMG_H)
    # 가로 길이를 IMG_W에 맞춰 줄이고 남는 곳은 흰색으로 채움
    scale = min(1.0, IMG_W / line.width)
    nw = max(1, round(line.width * scale))
    line = line.resize((nw, IMG_H), Image.BILINEAR)
    out = Image.new("L", (IMG_W, IMG_H), 255)
    out.paste(line, (0, 0))
    return out
