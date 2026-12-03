# ai_training

LLM이 어떻게 동작하는지 이해하기 위해 언어 모델을 밑바닥부터 한 단계씩 직접 만들어 보는 저장소.

## 단계

| 단계 | 폴더 | 내용 | val loss |
|---|---|---|---|
| 1 | [bigram](bigram/) | 앞 토큰 하나만 보는 표 모델, 학습 파이프라인 완성 | 2.46 |

## 데이터

학습 데이터는 저작권이 있는 책을 변환한 것이라 저장소에 포함하지 않는다.
직접 가진 PDF를 `data/` 폴더에 Markdown으로 변환해 넣으면 된다.

```powershell
python tools/pdf2md.py <입력.pdf> data/modoo_c.md
```

`tools/pdf2md.py`는 LaTeX로 만든 특정 책의 글꼴 구성(본문/코드/실행 결과)에 맞춰 작성한 변환기라서, 다른 PDF에는 조정이 필요할 수 있다.

## 환경

- Python 3.12, PyTorch (CUDA 12.8 이상 빌드, RTX 50 시리즈 / RTX PRO 6000 Blackwell 대응)
