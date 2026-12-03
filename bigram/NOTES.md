# Bigram 정리 노트

1단계에서 배운 개념과 코드를 정리한 노트. 결과 요약은 [README.md](README.md)에 있다.

---

## 1. Bigram이란

**바로 앞 토큰 하나만 보고 다음 토큰을 예측하는 언어 모델.**

```
P(다음 토큰 | 바로 앞 토큰)
```

그보다 앞의 문맥은 전혀 보지 않는다.

### 예시: 세어서 만드는 Bigram

학습 데이터가 `나는 너를 나는 나를`이라면, 연속된 두 글자 쌍을 센다 (`␣`는 공백).

| 앞 | 다음 | 횟수 |
|---|---|---|
| 나 | 는 | 2 |
| 나 | 를 | 1 |
| ␣ | 나 | 2 |
| ␣ | 너 | 1 |
| ... | ... | ... |

행마다 확률로 바꾸면 모델이 된다. "나" 다음은 `는` 2/3, `를` 1/3.
생성할 때는 표를 보고 다음 글자를 뽑고, 뽑은 글자로 다시 표를 보는 걸 반복한다.

### 신경망 Bigram

이 프로젝트의 Bigram은 표를 **세는 대신 경사하강법으로 학습**한다.
충분히 학습하면 세어서 만든 표와 거의 같아진다.

굳이 신경망으로 하는 이유: **바깥 코드(데이터, loss, 학습 루프, 생성)를 먼저 완성하기 위해서.**
다음 단계에서는 표를 트랜스포머로 바꿔 끼우기만 하면 된다. 입력 `[B, T]` → 출력 `[B, T, V]` 모양은 그대로다.

### N-gram 가족과 한계

| 이름 | 보는 문맥 | 표 크기 (어휘 V) |
|---|---|---|
| Unigram | 없음 | V |
| Bigram | 앞 1개 | V² |
| Trigram | 앞 2개 | V³ |
| N-gram | 앞 N−1개 | Vᴺ |

문맥을 늘리면 표가 기하급수로 커지고, 대부분의 칸은 데이터에 한 번도 안 나와서 채울 수 없다.
트랜스포머는 모든 문맥을 표로 외우는 대신, **어떤 문맥이 와도 다음 토큰 점수를 계산하는 함수**를 학습해서 이 문제를 푼다.

---

## 2. 데이터 준비

### 토크나이저: UTF-8 바이트

```python
text = open(DATA_PATH, encoding="utf-8").read()
b = text.encode("utf-8")                         # str → bytes
data = torch.tensor(list(b), dtype=torch.long)   # bytes → 0~255 정수 → 텐서
```
[bigram.py:19-21](bigram.py#L19-L21)

```
str  ──(encode)──→  bytes  ──(각 원소가 0~255 정수)──→  torch.tensor(long)
"안녕"              b'\xec\x95\x88\xeb\x85\x95'          [236, 149, 136, 235, 133, 149]
```

- 어휘 크기 **V = 256**. 모르는 글자가 없다.
- 한글 한 글자 = 3바이트 → 시퀀스가 글자 수의 약 3배로 길어진다.
- `long`(int64)인 이유: `nn.Embedding`과 `F.cross_entropy`가 인덱스로 정수형을 요구한다.
- 전체 데이터는 **CPU에 두고**, 배치만 GPU로 보낸다. 데이터가 커져도 GPU 메모리에 다 올릴 필요가 없다.

### 학습/검증 분할: 연속으로 자르기

```python
n = int(data.size(0) * 0.9)
train_data, val_data = data[:n], data[n:]
```
[bigram.py:24-25](bigram.py#L24-L25)

- 검증 데이터 = 책의 마지막 10% (21장 후반 ~ 22장).
- 텍스트는 **무작위로 섞어서 나누면 안 된다.** 바로 옆 문장이 학습 데이터에 들어가서 검증 데이터를 미리 본 셈이 된다 (데이터 누수).

### 배치 만들기: `get_batch`

```python
def get_batch(split):
    d = train_data if split == "train" else val_data
    ix = torch.randint(0, len(d) - block_size, (batch_size,))
    x = torch.stack([d[i : i + block_size] for i in ix])
    y = torch.stack([d[i+1 : i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)
```
[bigram.py:27-32](bigram.py#L27-L32)

**B와 T의 차이**

```
데이터:  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            ↑i₁                ↑i₂          ↑i₃
            [━━ T개 ━━]        [━━ T개 ━━]  [━━ T개 ━━]   ... 이런 조각을 B개
```

- **block_size (T)**: 조각 하나의 길이 (64)
- **batch_size (B)**: 조각의 개수 (32)
- 시작 위치는 서로 독립적으로 무작위로 뽑는다. 간격이 일정하지 않고 겹쳐도 괜찮다.

**x와 y: 한 칸 밀기**

```
x = d[i   : i+T]
y = d[i+1 : i+T+1]   ← 각 위치의 정답 = 바로 다음 토큰
```

창문 전체를 오른쪽으로 한 칸 옮기는 것이라 **시작과 끝을 둘 다 +1** 한다.

**위쪽 경계: 왜 `len(d) - block_size`인가**

데이터 길이 10, T = 4인 예:

```
인덱스:  0  1  2  3  4  5  6  7  8  9

i = 5 (최대):
x:                      [5  6  7  8]
y:                         [6  7  8  9]   ← 끝까지 딱 맞음

i = 6 (넘어감):
x:                         [6  7  8  9]
y:                            [7  8  9  ?]   ← 인덱스 10이 없음
```

- `y`가 `x`보다 한 칸 더 필요하므로 `i`의 최댓값은 `len(d) - T - 1`.
- `torch.randint`의 위쪽 값은 **포함되지 않으므로** `high = len(d) - T`로 주면 딱 맞다.
- 경계를 잘못 잡으면 파이썬 슬라이싱은 에러 없이 **짧은 조각**을 돌려주고, 나중에 `torch.stack`에서 크기가 다르다는 에러가 난다.

---

## 3. 모델

```python
class Bigram(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        logits = self.table(idx)                          # [B, T] → [B, T, V]
        loss = None
        if targets is not None:
            B, T, V = logits.shape
            loss = F.cross_entropy(logits.view(B * T, V), targets.view(B * T))
        return logits, loss
```
[bigram.py:42-53](bigram.py#L42-L53)

### 모델 = 256 × 256 표

```
           다음 토큰 → 0    1    2   ...  255
현재 토큰 ↓
    0              [ 점수 점수 점수 ... 점수 ]
    1              [ 점수 점수 점수 ... 점수 ]
   ...
   255             [ 점수 점수 점수 ... 점수 ]
```

- `nn.Embedding(256, 256)` = "번호를 주면 그 행을 꺼내 주는" 표.
- 현재 토큰 번호로 행을 꺼내면, 그게 곧 다음 토큰 256개에 대한 점수.
- 파라미터 65,536개.

### logits와 V

- **V** = 어휘 크기 = 256.
- **logits** = 각 위치에서 "다음 토큰이 0번일 점수, 1번일 점수, …, 255번일 점수". softmax 전의 정규화되지 않은 점수.
- `[B, T]` 번호가 들어가면 행들이 `[B, T, V]` 모양으로 나온다.

### loss: cross-entropy

각 위치에서 **정답 토큰에 얼마나 높은 확률을 줬나**를 잰다.

```
logits 한 위치: [점수 256개] → softmax → 정답 152번 자리의 확률 p → loss = -log(p)
```

**왜 펴는가**

`F.cross_entropy`는 `입력 [N, C]`, `정답 [N]` 모양을 기대한다.
B×T개 위치 하나하나가 독립된 "256지선다 문제"이므로 앞의 두 차원을 합친다.

```
logits:  [B, T, V]  → [B*T, V]    (2048, 256)
targets: [B, T]     → [B*T]       (2048,)
```

- 첫 번째 인자 = **예측** (logits), 두 번째 인자 = **정답** (targets). 둘 다 logits를 넣으면 정답 정보가 없어서 학습이 안 된다.
- 펼친 logits를 `logits` 변수에 덮어쓰지 않는다. `generate`에서 `[B, T, V]` 모양이 필요하다.

### 초기 loss: 왜 5.55가 아니라 약 6인가

- **5.55 = ln 256**: 256개 토큰에 완전히 똑같은 점수를 줄 때의 loss.
- `nn.Embedding`은 가중치를 **N(0, 1)**로 초기화한다. 점수가 들쭉날쭉해서 softmax가 균등하지 않고, 정답은 대부분 우연히 낮은 확률을 받는다.
- 점수의 표준편차가 σ일 때 초기 loss ≈ **ln V + σ²/2** → σ = 1이면 약 6.05. 실측 6.18.
- `nn.init.zeros_(self.table.weight)`로 0 초기화하면 정확히 5.545가 나온다.
- 단, 층이 여러 개인 모델을 전부 0으로 초기화하면 모든 뉴런이 똑같이 움직여서 학습이 안 된다.
  GPT-2 같은 모델은 표준편차를 **0.02 정도로 작게** 잡는다.

---

## 4. 학습 루프

```python
model = Bigram(256).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

for step in range(max_steps):
    xb, yb = get_batch("train")
    logits, loss = model(xb, yb)   # 1. forward
    optimizer.zero_grad()          # 2. 이전 기울기 지우기
    loss.backward()                # 3. 기울기 계산
    optimizer.step()               # 4. 가중치 업데이트
```
[bigram.py:87-110](bigram.py#L87-L110)

| 단계 | 하는 일 |
|---|---|
| forward | 예측과 loss 계산 |
| zero_grad | 이전 스텝의 기울기 지우기 |
| backward | loss로부터 각 가중치의 기울기 계산 |
| step | 기울기 방향으로 가중치를 조금 고치기 |

- `model(xb, yb)`로 부른다. `model.forward(...)`를 직접 부르면 `nn.Module.__call__`의 hook 처리가 건너뛰어진다.
- 반환값 `logits, loss`를 받아야 한다. `backward`는 loss에서 출발한다.
- PyTorch는 기울기를 **덮어쓰지 않고 누적**한다. `zero_grad`가 backward보다 먼저 와야 한다.

### 학습률 실험

| lr | 결과 |
|---|---|
| 1e-3 | 3,000스텝 후에도 300스텝마다 0.2~0.3씩 내려가는 중 (수렴 안 됨) |
| 1e-2 | 약 900스텝에서 바닥(≈2.25)에 도달 |

- AdamW는 한 스텝에 각 가중치를 **대략 lr만큼** 움직인다. 초기값이 ±1~2 크기라 lr = 0.001이면 수천 스텝이 필요하다.
- 배치에 등장하지 않은 바이트의 행은 그 스텝에서 거의 업데이트되지 않는다.
- lr을 너무 키우면 최저점을 지나쳐서 loss가 들쭉날쭉하거나 올라간다.

---

## 5. 평가: `estimate_loss`

```python
@torch.no_grad()
def estimate_loss(model, iters=50):
    model.eval()
    out = {}
    for split in ["train", "val"]:
        losses = torch.zeros(iters)
        for k in range(iters):
            xb, yb = get_batch(split)
            _, loss = model(xb, yb)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out
```
[bigram.py:72-84](bigram.py#L72-L84)

- **배치 하나의 loss는 흔들린다** (2.18 ~ 2.35). 코드가 많은 구간이 뽑히면 낮고, 한국어 설명이 많으면 높다.
  그래서 배치 50개를 평균 내야 모델끼리 비교할 수 있다.
- **train과 val을 따로** 잰다.
- `@torch.no_grad()`: 평가에서는 backward를 안 하므로, 기울기 계산용 정보를 저장하지 않게 해서 메모리와 시간을 아낀다.
- `model.eval()` / `model.train()`: Bigram에는 차이가 없지만 Dropout 같은 층이 생기면 중요하다.

---

## 6. 생성: `generate`

```python
@torch.no_grad()
def generate(self, idx, max_new_tokens):
    for _ in range(max_new_tokens):
        logits, _ = self(idx)
        logits = logits[:, -1, :]                         # [B, T, V] → [B, V]
        probs = F.softmax(logits, dim=-1)                 # 점수 → 확률
        next_id = torch.multinomial(probs, num_samples=1) # 확률대로 하나 뽑기 → [B, 1]
        idx = torch.cat([idx, next_id], dim=1)            # 뒤에 붙이기
    return idx
```
[bigram.py:55-63](bigram.py#L55-L63)

- **마지막 위치만** 쓰는 이유: 원하는 건 "지금까지의 문장 **다음** 토큰"이다. 앞 위치들의 예측은 이미 아는 토큰에 대한 것.
- `multinomial`은 가장 높은 것만 고르지 않고 **확률에 따라** 뽑는다. 그래서 실행할 때마다 결과가 다르다.
- 시작 토큰은 **줄바꿈(10)**. 바이트 0은 데이터에 한 번도 안 나와서 표의 0번 행은 학습되지 않은 무작위 값이다.
- 디코딩할 때 `errors="replace"`가 없으면 UTF-8 규칙에 안 맞는 바이트 조합에서 에러로 죽는다.

---

## 7. 결과 해석

```
final | train 2.2567 | val 2.4574
```

### perplexity

loss를 e의 지수로 올린 값. "매번 평균 몇 개 중에서 헷갈리고 있나"로 읽는다.

| | loss | perplexity |
|---|---|---|
| 균등하게 찍기 | 5.55 | 256 |
| Bigram 학습 후 | 2.26 | 약 9.5 |

앞 바이트 하나로 후보를 256개 → 약 10개로 좁혔다. 상당 부분은 **UTF-8 구조** 덕분이다.
한글의 첫 바이트 다음에는 규칙상 64개 범위의 바이트만 올 수 있다.

### val이 train보다 높은 이유

과적합이 아니다. 파라미터 6.5만 개로는 외울 능력이 없다.
검증 구간(책 마지막 장들)의 내용 분포가 학습 구간과 달라서 생긴 차이이고, 학습 초반부터 계속 일정하게 유지됐다.

### 생성 결과

```
/* 우 ("%di 말옕��� 나 putf(",y 로우��자��이코 �보에. );
}
```

- **배운 것**: `/*`, `("%d`, `putf(`, `);` 다음 줄 `}` 같은 두 바이트짜리 C 코드 패턴.
- **못 배운 것**: 한글이 �로 많이 깨진다.
  한글은 `[첫 바이트][이어지는 바이트][이어지는 바이트]`인데, 이어지는 바이트를 보고 있을 때 그게 2번째인지 3번째인지 앞 바이트 하나로는 구분할 수 없다.
  그래서 4바이트를 만들거나 2바이트에서 끊어 버려 UTF-8 규칙이 깨진다.

→ **문맥(앞의 여러 토큰)을 보는 구조가 필요하다는 직접적인 증거.** 다음 단계의 동기.

---

## 8. 실수 노트

직접 짜면서 실제로 겪은 것들.

| 증상 | 원인 | 해결 |
|---|---|---|
| `TypeError: new(): invalid data type 'str'` | `torch.tensor(text)`: 문자열은 숫자가 아님. `[text]`로 감싸도 "문자열 하나짜리 리스트"일 뿐 | `text.encode("utf-8")` → `list()` → `torch.tensor` |
| 시작 위치 경계를 `batch_size`로 계산 | B(조각 개수)와 T(조각 길이) 혼동 | 경계는 조각 길이 T로 계산 |
| `torch.randint(..., batch_size)` | 크기 인자는 튜플이어야 함 | `(batch_size,)` (쉼표 주의) |
| `randint` 위쪽에 `-1`을 한 번 더 | 위쪽 값이 이미 제외됨을 놓침 | `len(d) - block_size` (버그는 아니고 위치 하나를 안 쓸 뿐) |
| `y` 모양이 `[32, 62]` | `d[i+1 : i+T-1]`: 끝을 −1로 해서 양쪽이 줄어듦 | 시작·끝 둘 다 +1: `d[i+1 : i+T+1]` |
| `UserWarning: To copy construct from a tensor...` | 이미 텐서인 슬라이스를 `torch.tensor()`로 다시 감쌈 | 감싸지 말고 `d[i:i+T]` 그대로 |
| `train_data`로 직접 슬라이싱 | `d`를 골라 놓고 안 씀 → `get_batch("val")`도 학습 데이터에서 뽑힘 (에러 없는 조용한 버그) | `d` 사용 |
| `F.cross_entropy(logits.view(B*T, V))` | 정답 인자를 빠뜨림 | `targets.view(B*T)` 추가 |
| `F.cross_entropy(..., logits.view(B*T))` | 정답 자리에 예측을 넣음 + 원소 수가 안 맞아 shape 에러 | 두 번째 인자는 `targets` |
| `model.forward(xb, yb)` | 반환값을 버림, `.forward` 직접 호출 | `logits, loss = model(xb, yb)` |

---

## 9. 다음 단계

Bigram 기준값 **train 2.26 / val 2.46** 을 넘는 것이 목표. 아래 순서로 하나씩 추가하면서 val loss를 기록한다.

1. 위치 임베딩
2. Self-Attention 헤드 1개 ← 여기서 loss가 크게 떨어지고 �가 줄어들 것
3. Multi-Head Attention
4. MLP
5. Residual 연결 + LayerNorm
6. 블록 여러 층 쌓기 → GPT-2 구조 (기준 모델)
