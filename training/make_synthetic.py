"""합성 한국 번호판 사진을 만듭니다. (실제 사진이 모이기 전에 모델의 기초를 잡는 용도)
사용 예:  python make_synthetic.py --out synth --n 20000 --fonts /usr/share/fonts/truetype/nanum/NanumGothicBold.ttf
만들어지는 것: synth/0000001.png ... 와 synth/labels.csv (file,text,layout)
주의: 실제 번호판 글꼴이 아니라서, 합성 데이터만으로는 실제 사진 정확도가 낮아요. 현장 사진을 섞어 학습하세요."""
import argparse, csv, os, random
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageEnhance
from plate_common import DIGITS, HANGUL


def rand_plate(layout):
    pre = random.choice([2, 3]) if layout == "one" else 2
    return "".join(random.choice(DIGITS) for _ in range(pre)) + random.choice(HANGUL) + "".join(random.choice(DIGITS) for _ in range(4))


def font(path, size):
    return ImageFont.truetype(path, size)


def draw_centered(d, text, box, fnt, fill):
    x0, y0, x1, y1 = box
    l, t, r, b = d.textbbox((0, 0), text, font=fnt)
    d.text((x0 + (x1 - x0 - (r - l)) / 2 - l, y0 + (y1 - y0 - (b - t)) / 2 - t), text, font=fnt, fill=fill)


def render(text, layout, fonts):
    fp = random.choice(fonts)
    scheme = random.choice([("white", (245, 245, 245), (20, 20, 20)), ("white", (245, 245, 245), (20, 20, 20)),
                            ("green", (36, 110, 62), (235, 240, 235)), ("yellow", (240, 200, 40), (20, 20, 20))])
    _, bg, fg = scheme
    if layout == "one":
        W, H = 520, 110
        img = Image.new("RGB", (W, H), bg); d = ImageDraw.Draw(img)
        d.rounded_rectangle((2, 2, W - 3, H - 3), 8, outline=fg, width=3)
        size = 96   # 글자가 번호판 폭에 들어가도록 크기를 줄여 가며 맞춤
        while size > 30 and d.textbbox((0, 0), text, font=font(fp, size))[2] > W - 44:
            size -= 4
        draw_centered(d, text, (20, 4, W - 20, H - 4), font(fp, size), fg)
    else:
        W, H = 335, 155
        img = Image.new("RGB", (W, H), bg); d = ImageDraw.Draw(img)
        d.rounded_rectangle((2, 2, W - 3, H - 3), 8, outline=fg, width=3)
        for x in (18, W - 18):
            d.ellipse((x - 6, 18, x + 6, 30), outline=fg, width=2)
        draw_centered(d, text[:-4], (35, 8, W - 35, 62), font(fp, 50), fg)
        draw_centered(d, text[-4:], (12, 60, W - 12, H - 8), font(fp, 92), fg)
    return img


def augment(img):
    w, h = img.size
    # 기울기·원근
    dx = lambda: random.uniform(-0.06, 0.06) * w
    dy = lambda: random.uniform(-0.08, 0.08) * h
    quad = (dx(), dy(), dx(), h + dy(), w + dx(), h + dy(), w + dx(), dy())
    img = img.transform((w, h), Image.QUAD, quad, Image.BILINEAR, fillcolor=(90, 90, 90))
    img = img.rotate(random.uniform(-4, 4), resample=Image.BILINEAR, expand=True, fillcolor=(90, 90, 90))
    # 주변 여백(번호판 틀·범퍼)
    pad = random.randint(0, 12)
    canvas = Image.new("RGB", (img.width + 2 * pad, img.height + 2 * pad), tuple(random.randint(20, 120) for _ in range(3)))
    canvas.paste(img, (pad, pad)); img = canvas
    # 밝기(밤), 대비, 흐림
    img = ImageEnhance.Brightness(img).enhance(random.choice([random.uniform(0.25, 0.7), random.uniform(0.8, 1.3)]))
    img = ImageEnhance.Contrast(img).enhance(random.uniform(0.5, 1.3))
    if random.random() < 0.7:
        img = img.filter(ImageFilter.GaussianBlur(random.uniform(0.3, 2.2)))
    a = np.asarray(img).astype(np.float32)
    if random.random() < 0.4:   # 모니터를 찍은 듯한 줄무늬
        yy = np.arange(a.shape[0])[:, None, None]
        a += np.sin(yy * random.uniform(0.8, 2.5)) * random.uniform(4, 18)
    a += np.random.normal(0, random.uniform(0, 12), a.shape)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="synth"); ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--fonts", nargs="+", required=True, help="한글이 들어 있는 글꼴 파일 경로(여러 개 가능)")
    ap.add_argument("--two_row_ratio", type=float, default=0.35, help="두 줄 번호판 비율")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "labels.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f); wr.writerow(["file", "text", "layout"])
        for i in range(a.n):
            layout = "two" if random.random() < a.two_row_ratio else "one"
            text = rand_plate(layout)
            img = augment(render(text, layout, a.fonts))
            name = f"{i:07d}.png"; img.save(os.path.join(a.out, name))
            wr.writerow([name, text, layout])
    print("완료:", a.out, a.n, "장")


if __name__ == "__main__":
    main()
