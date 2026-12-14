# 번호판 전용 인식 모델 학습 도구

현장에서 모은 번호판 사진으로 작은 인식 모델(CRNN+CTC)을 직접 학습하고 ONNX 파일로 저장합니다.
한 줄 번호판(예: 12가3456)과 두 줄 번호판(윗줄 03수 / 아랫줄 5379)을 모두 다룹니다.
(두 줄은 윗줄과 아랫줄을 옆으로 이어 붙여 한 줄로 만든 뒤 읽습니다.)

> 이 스크립트들은 아직 **실제로 학습을 돌려보지 못했어요.** 작성한 환경에 GPU와 PyTorch가 없었습니다.
> 문법 검사와 합성 번호판 생성, 두 줄 이어 붙이기만 확인했습니다. 처음 돌릴 때 오류가 나면 문구를 알려주세요.

## 파일
- `plate_common.py` 글자 목록, 두 줄을 한 줄로 이어 붙이는 함수 (웹페이지와 같은 방식)
- `make_synthetic.py` 합성 번호판 사진 생성 (밤·흐림·줄무늬·기울기 포함)
- `train_ctc.py` 학습과 ONNX 저장

## 1. 합성 사진만으로 기초 학습 (현장 사진 없이 먼저)
Colab(https://colab.research.google.com)에서 새 노트북을 만들고, 메뉴 "런타임 > 런타임 유형 변경"에서 GPU를 고른 뒤 칸마다 실행합니다.

```
!git clone https://github.com/khwkjw88-afk/plate-test
%cd plate-test/training
!pip -q install torch pillow numpy onnx
!apt-get -qq install fonts-nanum
!python make_synthetic.py --out /content/synth --n 30000 --fonts /usr/share/fonts/truetype/nanum/NanumGothicBold.ttf /usr/share/fonts/truetype/nanum/NanumGothicExtraBold.ttf
!python train_ctc.py --synth /content/synth --epochs 30 --out /content/out
```

끝나면 `/content/out/plate_crnn.onnx`와 `charset.json`이 생깁니다. 왼쪽 폴더 아이콘에서 내려받으세요.
합성 데이터는 실제 번호판 글꼴이 아니라서 실제 사진 정확도가 낮을 수 있어요. 2번으로 보강하세요.

## 2. 현장 사진으로 보강 (정확도가 가장 크게 오르는 단계)
1. 카메라에서 차량이 지나갈 때의 사진을 모읍니다. **낮, 밤, 비 오는 날, 빠르게 들어오는 차, 소방차 같은 큰 차**를 골고루 넣어 주세요.
2. 번호판 부분만 잘라서 한 폴더에 모읍니다. (번호판 말고 차 전체 사진은 필요 없어요.)
3. 같은 폴더에 `labels.csv`를 만듭니다. 엑셀이나 구글 시트에서 만들어 CSV(UTF-8)로 저장하면 됩니다.

```
file,text,layout
a001.png,43구7981,one
a002.png,03수5379,two
```

- `text` 번호판 글자 전부 (지역명은 빼고 숫자+한글+숫자). 
- `layout` 한 줄이면 `one`, 두 줄이면 `two`.
- 글자 목록(`plate_common.py`의 `HANGUL`)에 없는 한글이 있으면 그 줄은 제외됩니다. 필요한 글자를 추가해 주세요.

4. 폴더를 압축(zip)해서 Colab에 올리고 풀어서 학습합니다.

```
!unzip -q real.zip -d /content/real
!python train_ctc.py --synth /content/synth --real /content/real --real_repeat 10 --epochs 40 --out /content/out
```

학습 중에 `실제 사진 정확도`가 나옵니다. 이 숫자가 모델이 실제로 얼마나 읽는지를 보여주는 값이에요. (합성 정확도는 무시하세요.)
실제 사진은 최소 수백 장, 가능하면 천 장 이상이 좋아요.

## 3. 개인정보와 보관 주의
- 번호판 사진은 개인정보가 될 수 있어요. 현장 관리 주체의 허락을 받고, 이 저장소처럼 **공개된 곳에 올리지 마세요.**
- Colab에 올리면 Google 서버로 사진이 갑니다. 이게 어렵다면 GPU가 있는 PC에서 같은 스크립트를 오프라인으로 돌리면 됩니다.

## 4. 학습 후
만들어진 `plate_crnn.onnx`와 `charset.json`을 Claude에게 전달하면 시험 웹페이지와 현장 윈도우 프로그램에 붙입니다.
