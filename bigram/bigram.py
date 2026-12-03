from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.functional import cross_entropy

# ── 1. 설정 ─────────────────────────────
batch_size = 32       # B
block_size = 64       # T (한 번에 보는 길이)
max_steps  = 10000
eval_every = 300
lr         = 1e-2
device     = "cuda"
torch.manual_seed(42)

# ── 2. 데이터 ───────────────────────────
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "modoo_c.md"  # 어디서 실행해도 프로젝트 루트의 data를 찾음
text = open(DATA_PATH, encoding="utf-8").read()
b = text.encode("utf-8")
data = torch.tensor(list(b), dtype=torch.long)
print(data)

n = int (data.size(0) * 0.9)
train_data, val_data = data[:n], data[n:]

def get_batch(split):
    d = train_data if split == "train" else val_data
    ix = torch.randint(0, len(d) - block_size,(batch_size,))          # TODO: 시작 위치 B개를 무작위로 (범위 주의!)
    x = torch.stack([d[i : i + block_size] for i in ix])          # TODO: [B, T]
    y = torch.stack([d[i+1 : i + block_size + 1] for i in ix])           # TODO: [B, T], x보다 한 칸 뒤
    return x.to(device), y.to(device)


xb, yb = get_batch("train")
print(xb.shape, yb.shape)          # torch.Size([32, 64]) 두 번 나와야 함
print(xb[0, :10].tolist())
print(yb[0, :10].tolist())         # xb[0]을 한 칸 왼쪽으로 민 모양이어야 함
print(bytes(xb[0].tolist()).decode("utf-8", errors="replace"))

# ── 3. 모델 ─────────────────────────────
class Bigram(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.table = nn.Embedding(vocab_size, vocab_size)  # 각 토큰 → 다음 토큰 점수

    def forward(self, idx, targets=None):
        logits = self.table(idx)          # TODO: idx [B, T] → logits [B, T, V]
        loss = None
        if targets is not None:
            B, T, V = logits.shape
            loss = F.cross_entropy(logits.view(B * T,V),targets.view(B * T))       # TODO: cross_entropy. 힌트: [B*T, V]와 [B*T]로 펴기
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, _ = self(idx)
            logits = logits[:, -1, :]                  # [B, T, V] → [B, V]: 마지막 위치의 점수만 다음 토큰 예측에 씀
            probs = F.softmax(logits, dim=-1)          # 점수 → 확률 (V개의 합이 1)
            next_id = torch.multinomial(probs, num_samples=1)  # 확률대로 하나 뽑기 → [B, 1]
            idx = torch.cat([idx, next_id], dim=1)
        return idx


model = Bigram(256).to(device)
xb, yb = get_batch("train")
logits, loss = model(xb, yb)
print(logits.shape, loss.item())

# ── 4. 평가 함수 ─────────────────────────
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
        out[split] = losses.mean().item()      # 배치 iters개 평균 → 배치마다 흔들리는 값을 안정시킴
    model.train()
    return out

# ── 5. 학습 루프 ─────────────────────────
model = Bigram(256).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

# TODO: 학습 전 loss 출력 → 5.55 근처인지 확인

for step in range(max_steps):
    if step % eval_every == 0:
        est = estimate_loss(model)
        print(f"step {step:5d} | train {est['train']:.4f} | val {est['val']:.4f}")
    xb, yb = get_batch("train")

    # TODO: forward → zero_grad → backward → step

    #forward
    logits, loss = model(xb,yb)

    #zero_grad
    optimizer.zero_grad()

    #backward
    loss.backward()

    #step
    optimizer.step()

est = estimate_loss(model)
print(f"final      | train {est['train']:.4f} | val {est['val']:.4f}")


# ── 6. 생성 ─────────────────────────────
# 시작 토큰: 줄바꿈(10). 바이트 0은 데이터에 한 번도 안 나와서 그 행은 학습되지 않은 무작위 값임
start = torch.full((1, 1), 10, dtype=torch.long, device=device)
out = model.generate(start, max_new_tokens=300)[0].tolist()
print(bytes(out).decode("utf-8", errors="replace"))   # 깨진 바이트는 �로 표시