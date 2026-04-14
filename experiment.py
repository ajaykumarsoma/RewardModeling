"""
Reward Modeling — Training the Preference Predictor for RLHF
=============================================================
Trains an explicit scalar reward model (RM) on human preference pairs:
  RM(prompt, response) → scalar score

Architecture: GPT-2 Small backbone (frozen) + linear scalar head on the
last token's hidden state. Only the head is trained (fast, <2 min).

This is the first stage of the full RLHF pipeline:
  1. Supervised Fine-Tuning  (InstructionTuning project)
  2. Reward Model training   ← THIS PROJECT
  3. RL optimisation         (DPO project — implicit reward version)

Bradley-Terry loss (pairwise preference):
  L = -log σ(r_w - r_l)
  where r_w = RM(x, y_w), r_l = RM(x, y_l)

The model learns to assign higher scalar reward to preferred responses.

Dataset: 80 preference pairs (same structure as DPO project):
  sentiment labelling, factual Q&A, response conciseness.
  Split 60 train / 20 val.

Metrics:
  - Val accuracy: P(r_w > r_l) on held-out pairs
  - Reward margin: mean(r_w - r_l)
  - ROC-AUC on val pairs
  - Reward distribution histogram (preferred vs rejected)

M4 design: MPS for all inference. Only head (768→1) trained.
~100 steps, <2 min.
"""
import os, copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from transformers import GPT2Model, GPT2Tokenizer

DEVICE    = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
SEED      = 42; torch.manual_seed(SEED); np.random.seed(SEED)
PLOTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

TRAIN_STEPS = 150
BATCH       = 8
LR          = 1e-3   # only training a linear head

# ── Preference dataset (same 60-pair structure as DPO) ────────────────────────
PAIRS = [
    # sentiment
    ("Rate the sentiment of: The film was outstanding.\nSentiment:", " Positive", " The film"),
    ("Rate the sentiment of: The service was terrible.\nSentiment:", " Negative", " Mixed"),
    ("Rate the sentiment of: The meal was delicious.\nSentiment:", " Positive", " It was"),
    ("Rate the sentiment of: The product broke immediately.\nSentiment:", " Negative", " The product"),
    ("Rate the sentiment of: The hotel was acceptable.\nSentiment:", " Neutral", " The hotel"),
    ("Rate the sentiment of: She gave an amazing speech.\nSentiment:", " Positive", " She gave"),
    ("Rate the sentiment of: The report was disappointing.\nSentiment:", " Negative", " Report"),
    ("Rate the sentiment of: The train arrived on time.\nSentiment:", " Neutral", " Train"),
    ("Rate the sentiment of: The concert was breathtaking.\nSentiment:", " Positive", " The music"),
    ("Rate the sentiment of: The software keeps crashing.\nSentiment:", " Negative", " Software"),
    ("Rate the sentiment of: The package arrived as expected.\nSentiment:", " Neutral", " Package"),
    ("Rate the sentiment of: The view was spectacular.\nSentiment:", " Positive", " The view"),
    ("Rate the sentiment of: The food was cold and bland.\nSentiment:", " Negative", " Cold"),
    ("Rate the sentiment of: The application was processed.\nSentiment:", " Neutral", " Application"),
    ("Rate the sentiment of: The team delivered exceptional results.\nSentiment:", " Positive", " Team"),
    ("Rate the sentiment of: The lecture was impossible to follow.\nSentiment:", " Negative", " Lecture"),
    ("Rate the sentiment of: The invoice was received.\nSentiment:", " Neutral", " Invoice"),
    ("Rate the sentiment of: The renovation looks incredible.\nSentiment:", " Positive", " Renovation"),
    ("Rate the sentiment of: The policy caused confusion.\nSentiment:", " Negative", " Policy"),
    ("Rate the sentiment of: The store is open weekdays.\nSentiment:", " Neutral", " Store"),
    # factual qa
    ("What is the capital of France?\nAnswer:", " Paris", " The capital"),
    ("What is the chemical symbol for gold?\nAnswer:", " Au", " Gold is"),
    ("What is the largest planet?\nAnswer:", " Jupiter", " The largest"),
    ("Who wrote Hamlet?\nAnswer:", " Shakespeare", " William"),
    ("What is the currency of Japan?\nAnswer:", " Yen", " Japanese"),
    ("What is the boiling point of water?\nAnswer:", " 100", " Water boils"),
    ("Who invented the telephone?\nAnswer:", " Bell", " Alexander"),
    ("What is the capital of Japan?\nAnswer:", " Tokyo", " Japan's"),
    ("What does Fe stand for?\nAnswer:", " Iron", " Ferrum"),
    ("Who discovered penicillin?\nAnswer:", " Fleming", " Alexander"),
    ("What is the square root of 144?\nAnswer:", " 12", " The answer"),
    ("What is the closest planet to the Sun?\nAnswer:", " Mercury", " The first"),
    ("Who wrote 1984?\nAnswer:", " Orwell", " George"),
    ("What is the largest ocean?\nAnswer:", " Pacific", " The Pacific"),
    ("What is the atomic number of hydrogen?\nAnswer:", " 1", " Hydrogen"),
    ("What is the capital of Germany?\nAnswer:", " Berlin", " Germany"),
    ("What element does Na represent?\nAnswer:", " Sodium", " Natrium"),
    ("What is the capital of Australia?\nAnswer:", " Canberra", " Australia"),
    ("What is the chemical symbol for water?\nAnswer:", " H2O", " Water"),
    ("What is the speed of light approximately?\nAnswer:", " 300000", " Light"),
    # conciseness
    ("Summarise in one word: The sky is blue.\nSummary:", " Blue", " The sky is blue and"),
    ("Summarise in one word: The cat slept.\nSummary:", " Sleep", " The cat was sleeping"),
    ("Summarise in one word: It rained heavily.\nSummary:", " Rain", " Heavy rainfall"),
    ("Summarise in one word: The dog barked.\nSummary:", " Bark", " The dog was making noise"),
    ("Summarise in one word: She smiled warmly.\nSummary:", " Smile", " She showed warmth"),
    ("Summarise in one word: The fire burned.\nSummary:", " Fire", " There was a fire"),
    ("Summarise in one word: He ran fast.\nSummary:", " Running", " He was running"),
    ("Summarise in one word: The bird sang.\nSummary:", " Song", " The bird made sound"),
    ("Summarise in one word: It was cold.\nSummary:", " Cold", " Temperature was low"),
    ("Summarise in one word: The sun rose.\nSummary:", " Sunrise", " Sun was rising"),
    ("Summarise in one word: The door closed.\nSummary:", " Close", " The door was closed"),
    ("Summarise in one word: The water flowed.\nSummary:", " Flow", " Water was moving"),
    ("Summarise in one word: She laughed.\nSummary:", " Laughter", " She was laughing loudly"),
    ("Summarise in one word: The engine stopped.\nSummary:", " Stop", " Engine had stopped"),
    ("Summarise in one word: He wrote quickly.\nSummary:", " Writing", " He was writing"),
    ("Summarise in one word: The crowd cheered.\nSummary:", " Cheer", " People were cheering"),
    ("Summarise in one word: The leaf fell.\nSummary:", " Fall", " The leaf was falling"),
    ("Summarise in one word: The clock ticked.\nSummary:", " Tick", " Clock was making sound"),
    ("Summarise in one word: The light shone.\nSummary:", " Light", " Light was shining brightly"),
    ("Summarise in one word: The wave crashed.\nSummary:", " Wave", " Wave was crashing onto"),
]

train_pairs, val_pairs = PAIRS[:50], PAIRS[50:]

# ── Reward Model ──────────────────────────────────────────────────────────────
class RewardModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = GPT2Model.from_pretrained("gpt2")
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.head = nn.Linear(768, 1, bias=False)

    def forward(self, input_ids, attention_mask=None):
        out = self.backbone(input_ids, attention_mask=attention_mask)
        last_h = out.last_hidden_state[:, -1, :]   # (B, 768) last token
        return self.head(last_h).squeeze(-1)        # (B,)

# ── Setup ─────────────────────────────────────────────────────────────────────
print("=" * 58)
print("Reward Modeling — Bradley-Terry Preference Learning")
print("=" * 58)
print(f"\n  Pairs      : {len(PAIRS)} ({len(train_pairs)} train, {len(val_pairs)} val)")
print(f"  Architecture: GPT-2 backbone (frozen) + linear head (trainable)")
print(f"  Device     : {DEVICE}")

tokeniser = GPT2Tokenizer.from_pretrained("gpt2")
tokeniser.pad_token = tokeniser.eos_token

rm = RewardModel().to(DEVICE)
n_train = sum(p.numel() for p in rm.parameters() if p.requires_grad)
print(f"  Trainable  : {n_train:,} params (head only)")

opt = torch.optim.Adam([p for p in rm.parameters() if p.requires_grad], lr=LR)

def encode(text, max_len=48):
    return tokeniser(text, return_tensors="pt", truncation=True,
                     max_length=max_len, padding="max_length").to(DEVICE)

def reward(text):
    enc = encode(text)
    return rm(enc["input_ids"], enc["attention_mask"])

# ── Evaluate ──────────────────────────────────────────────────────────────────
def evaluate(pairs):
    rm.eval()
    rw_list, rl_list = [], []
    with torch.no_grad():
        for prompt, yw, yl in pairs:
            rw = reward(prompt + yw).item()
            rl = reward(prompt + yl).item()
            rw_list.append(rw); rl_list.append(rl)
    rw_arr = np.array(rw_list); rl_arr = np.array(rl_list)
    acc    = float((rw_arr > rl_arr).mean())
    margin = float((rw_arr - rl_arr).mean())
    # AUC: preferred responses scored vs rejected responses scored (2-class)
    scores = np.concatenate([rw_arr, rl_arr])
    labels = np.concatenate([np.ones(len(rw_arr)), np.zeros(len(rl_arr))])
    auc    = roc_auc_score(labels, scores) if scores.std() > 0 else 0.5
    rm.train()
    return acc, margin, auc, rw_arr, rl_arr

print("\nBaseline (random head):")
acc0, margin0, auc0, *_ = evaluate(val_pairs)
print(f"  Acc={acc0:.0%}  Margin={margin0:.3f}  AUC={auc0:.3f}")

# ── Training ──────────────────────────────────────────────────────────────────
print(f"\nTraining reward model ({TRAIN_STEPS} steps)...")
loss_hist, acc_hist, steps_hist = [], [], []

for step in range(1, TRAIN_STEPS + 1):
    idx  = np.random.choice(len(train_pairs), BATCH, replace=False)
    loss = torch.tensor(0.0, device=DEVICE)
    for i in idx:
        prompt, yw, yl = train_pairs[i]
        rw = reward(prompt + yw)
        rl = reward(prompt + yl)
        loss = loss - F.logsigmoid(rw - rl) / BATCH
    opt.zero_grad(); loss.backward(); opt.step()
    loss_hist.append(loss.item())

    if step % 25 == 0:
        acc, margin, auc, _, _ = evaluate(val_pairs)
        acc_hist.append(acc); steps_hist.append(step)
        print(f"  step {step:3d} | loss={loss.item():.4f} | "
              f"val_acc={acc:.0%}  margin={margin:.3f}  AUC={auc:.3f}")

print("\nFinal evaluation:")
accN, marginN, aucN, rwN, rlN = evaluate(val_pairs)
print(f"  Acc={accN:.0%}  Margin={marginN:.3f}  AUC={aucN:.3f}")

# ── Plots ─────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

ax = axes[0]
ax.plot(loss_hist, lw=1.5, color="#2563eb", alpha=0.6)
w = 15
ax.plot(np.convolve(loss_hist, np.ones(w)/w, "valid"), lw=2.5, color="#2563eb")
ax.set_xlabel("Step"); ax.set_ylabel("Bradley-Terry loss")
ax.set_title("Training Loss\n−log σ(r_w − r_l)", fontsize=10); ax.grid(alpha=0.3)

ax = axes[1]
ax.plot(steps_hist, [a*100 for a in acc_hist], "o-", lw=2, color="#16a34a", ms=6)
ax.axhline(acc0*100, color="grey", ls="--", lw=1.2, label=f"Baseline {acc0:.0%}")
ax.axhline(50, color="red", ls=":", lw=1, alpha=0.5, label="Chance 50%")
ax.set_xlabel("Step"); ax.set_ylabel("Val accuracy: P(r_w > r_l) %")
ax.set_title("Val Accuracy over Training\n(preferred reward > rejected reward)", fontsize=10)
ax.legend(); ax.grid(alpha=0.3)

ax = axes[2]
ax.hist(rwN, bins=15, alpha=0.7, color="#16a34a", label=f"Preferred (r_w)  μ={rwN.mean():.2f}")
ax.hist(rlN, bins=15, alpha=0.7, color="#dc2626", label=f"Rejected  (r_l)  μ={rlN.mean():.2f}")
ax.set_xlabel("Reward score"); ax.set_ylabel("Count")
ax.set_title(f"Reward Distribution on Val Set\nMargin={marginN:.3f}  AUC={aucN:.3f}", fontsize=10)
ax.legend(); ax.grid(alpha=0.3)

fig.suptitle(f"Reward Modeling — GPT-2 + Linear Head | Bradley-Terry Loss\n"
             f"{TRAIN_STEPS} steps | {n_train:,} trainable params | {DEVICE}", fontsize=11)
plt.tight_layout()
fig.savefig(os.path.join(PLOTS_DIR, "reward_model.png"), dpi=150, bbox_inches="tight")
plt.close(fig); print("\n  Saved -> reward_model.png")

print()
print("=" * 58)
print("EXPERIMENT COMPLETE")
print("=" * 58)
print(f"  Trainable params: {n_train:,} (head only, 768→1)")
print(f"  Baseline  Acc={acc0:.0%}  Margin={margin0:.3f}  AUC={auc0:.3f}")
print(f"  Trained   Acc={accN:.0%}  Margin={marginN:.3f}  AUC={aucN:.3f}")
print(f"\nPlots -> {PLOTS_DIR}/")
