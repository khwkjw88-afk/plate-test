"""번호판 전용 인식 모델(작은 CRNN + CTC) 학습 스크립트.
합성 번호판 + 현장에서 모은 실제 번호판 사진을 섞어서 학습하고, 브라우저/윈도우에서 쓸 ONNX 파일로 저장합니다.

사용 예 (Colab GPU 권장):
  python train_ctc.py --synth /content/synth --real /content/real --real_repeat 10 --epochs 30 --out /content/out

폴더 형식: 폴더 안에 이미지 파일들과 labels.csv (열: file,text,layout). layout은 one(한 줄) 또는 two(두 줄).
"""
import argparse, csv, json, os, random
import numpy as np
from PIL import Image, ImageFilter, ImageOps
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, ConcatDataset, random_split
from plate_common import CHARS, IMG_H, IMG_W, encode, decode_greedy, linearize


class PlateSet(Dataset):
    def __init__(self, folder, train=True, repeat=1):
        self.folder, self.train = folder, train
        rows = list(csv.DictReader(open(os.path.join(folder, "labels.csv"), encoding="utf-8")))
        ok = [r for r in rows if r["text"] and all(c in CHARS for c in r["text"])]
        if len(ok) < len(rows):
            print(f"[{folder}] 글자 목록에 없는 글자가 있어 {len(rows) - len(ok)}개 제외")
        self.items = ok * repeat

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        r = self.items[i]
        img = Image.open(os.path.join(self.folder, r["file"]))
        x = linearize(img, r.get("layout", "one"))
        if self.train:
            if random.random() < 0.5:
                x = x.filter(ImageFilter.GaussianBlur(random.uniform(0.2, 1.2)))
            a = np.asarray(x).astype(np.float32)
            a = 255 * (a / 255) ** random.uniform(0.6, 1.6)          # 어둡게/밝게
            a += np.random.normal(0, random.uniform(0, 8), a.shape)  # 잡음
            x = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
        x = ImageOps.autocontrast(x, cutoff=1)                       # 웹페이지와 같은 대비 보정
        t = torch.from_numpy(np.asarray(x).astype(np.float32) / 255.0).unsqueeze(0)
        return t, torch.tensor(encode(r["text"]), dtype=torch.long), r["text"]


def collate(batch):
    xs = torch.stack([b[0] for b in batch])
    ys = torch.cat([b[1] for b in batch])
    lens = torch.tensor([len(b[1]) for b in batch], dtype=torch.long)
    return xs, ys, lens, [b[2] for b in batch]


class CRNN(nn.Module):
    def __init__(self, n_class):
        super().__init__()
        def blk(i, o): return [nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True)]
        self.cnn = nn.Sequential(
            *blk(1, 32), nn.MaxPool2d(2, 2),            # 24 x 112
            *blk(32, 64), nn.MaxPool2d(2, 2),           # 12 x 56
            *blk(64, 128), *blk(128, 128), nn.MaxPool2d((2, 1), (2, 1)),   # 6 x 56
            *blk(128, 192), nn.MaxPool2d((2, 1), (2, 1)),                  # 3 x 56
        )
        self.proj = nn.Linear(192 * 3, 128)
        self.rnn = nn.GRU(128, 96, bidirectional=True, batch_first=True)
        self.out = nn.Linear(192, n_class + 1)          # 0번 = CTC 빈 칸

    def forward(self, x):                               # x: [B,1,48,224]
        f = self.cnn(x)                                 # [B,192,3,56]
        b, c, h, w = f.shape
        f = f.permute(0, 3, 1, 2).reshape(b, w, c * h)  # [B,56,576]
        f, _ = self.rnn(F.relu(self.proj(f)))
        return F.log_softmax(self.out(f), dim=-1)       # [B,56,C+1]


@torch.no_grad()
def evaluate(model, loader, dev):
    model.eval(); ok = n = 0
    for x, _, _, texts in loader:
        pred = model(x.to(dev)).argmax(-1).cpu().numpy()
        for p, t in zip(pred, texts):
            ok += decode_greedy(p) == t; n += 1
    return ok / max(1, n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth"); ap.add_argument("--real")
    ap.add_argument("--real_repeat", type=int, default=10, help="실제 사진을 몇 배로 반복해 섞을지")
    ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3); ap.add_argument("--out", default="out")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    parts = []
    if a.synth: parts.append(PlateSet(a.synth, True))
    if a.real: parts.append(PlateSet(a.real, True, a.real_repeat))
    assert parts, "--synth 또는 --real 폴더를 지정하세요"
    full = ConcatDataset(parts)
    n_val = max(50, len(full) // 20)
    tr, va = random_split(full, [len(full) - n_val, n_val], generator=torch.Generator().manual_seed(0))
    dl = DataLoader(tr, a.bs, shuffle=True, collate_fn=collate, num_workers=2, drop_last=True)
    vl = DataLoader(va, a.bs, collate_fn=collate)
    # 실제 사진만으로 따로 정확도를 봄 (합성 점수에 속지 않기 위해)
    real_vl = None
    if a.real:
        rv = PlateSet(a.real, False)
        real_vl = DataLoader(rv, a.bs, collate_fn=collate)
    model = CRNN(len(CHARS)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * len(dl))
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    best = -1
    for ep in range(1, a.epochs + 1):
        model.train(); tot = 0
        for x, y, ly, _ in dl:
            lp = model(x.to(dev))                                   # [B,T,C]
            T = lp.shape[1]
            loss = ctc(lp.permute(1, 0, 2), y.to(dev), torch.full((lp.shape[0],), T, dtype=torch.long), ly)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5); opt.step(); sched.step()
            tot += loss.item()
        acc = evaluate(model, vl, dev)
        racc = evaluate(model, real_vl, dev) if real_vl else float("nan")
        print(f"epoch {ep}/{a.epochs} loss {tot / len(dl):.3f}  검증 정확도 {acc:.3f}  실제 사진 정확도 {racc:.3f}", flush=True)
        score = racc if real_vl else acc
        if score > best:
            best = score; torch.save(model.state_dict(), os.path.join(a.out, "best.pt"))
    # ONNX로 저장
    model.load_state_dict(torch.load(os.path.join(a.out, "best.pt"), map_location=dev)); model.eval().cpu()
    dummy = torch.zeros(1, 1, IMG_H, IMG_W)
    path = os.path.join(a.out, "plate_crnn.onnx")
    kw = dict(input_names=["image"], output_names=["log_probs"], dynamic_axes={"image": {0: "batch"}, "log_probs": {0: "batch"}}, opset_version=17)
    try: torch.onnx.export(model, dummy, path, dynamo=False, **kw)
    except TypeError: torch.onnx.export(model, dummy, path, **kw)
    json.dump({"chars": "".join(CHARS), "blank": 0, "height": IMG_H, "width": IMG_W, "layout_two_row": "윗줄과 아랫줄을 옆으로 이어 붙여 한 줄로 만든 뒤 입력",
               "preprocess": "흑백, autocontrast(cutoff=1), 0~1"}, open(os.path.join(a.out, "charset.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("저장 완료:", path)


if __name__ == "__main__":
    main()
