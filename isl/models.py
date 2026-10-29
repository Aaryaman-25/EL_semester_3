"""
Step 3: the models.

BiLSTMClassifier : the main model from your notes. An LSTM reads the clip frame by frame and remembers how
                   the landmarks change over time. "Bi" = it reads forwards AND backwards. The outputs of the
                   real (non-padded) frames are averaged, and a final layer picks the sign.

ForestClassifier : a simple baseline. It summarises each clip (mean, spread, min, max of every feature)
                   and uses a Random Forest. If both models show the same fluency gap, the gap is about the
                   DATA, not about one particular model. Reviewers like this.

Both have the same interface: fit(X, lengths, y) then predict_proba(X, lengths).
"""
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier

import config


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------- BiLSTM
class _Net(nn.Module):
    def __init__(self, n_features, n_classes, hidden=config.HIDDEN):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(n_features, hidden), nn.ReLU(), nn.Dropout(0.2))
        self.lstm = nn.LSTM(hidden, hidden, num_layers=2, batch_first=True,
                            bidirectional=True, dropout=0.2)
        self.out = nn.Sequential(nn.Dropout(0.3), nn.Linear(2 * hidden, n_classes))

    def forward(self, x, lengths):
        h = self.inp(x)
        packed = nn.utils.rnn.pack_padded_sequence(h, lengths.cpu(), batch_first=True,
                                                   enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=x.shape[1])
        mask = (torch.arange(x.shape[1])[None, :] < lengths[:, None]).float().unsqueeze(-1)
        pooled = (out * mask).sum(1) / mask.sum(1).clamp(min=1)    # average over real frames only
        return self.out(pooled)


def speed_perturb(x, length, rng, low=0.7, high=1.3):
    """Optional 'cheap fix' to test: randomly play a clip faster or slower during training."""
    if length < 4:
        return x, length
    factor = rng.uniform(low, high)
    new_len = int(np.clip(round(length * factor), 4, x.shape[0]))
    src = np.linspace(0, length - 1, new_len)
    lo = np.floor(src).astype(int)
    hi = np.minimum(lo + 1, length - 1)
    w = (src - lo)[:, None]
    out = np.zeros_like(x)
    out[:new_len] = x[lo] * (1 - w) + x[hi] * w
    return out, new_len


class BiLSTMClassifier:
    def __init__(self, n_classes, epochs=config.EPOCHS, lr=config.LEARNING_RATE,
                 batch_size=config.BATCH_SIZE, speed_aug=False, seed=0):
        self.n_classes, self.epochs, self.lr = n_classes, epochs, lr
        self.batch_size, self.speed_aug, self.seed = batch_size, speed_aug, seed
        self.net = None

    def _standardise(self, X, lengths, fit=False):
        if fit:
            valid = np.concatenate([X[i, :lengths[i]] for i in range(len(X))])
            self.mean = valid.mean(0)
            self.std = valid.std(0) + 1e-6
        Z = (X - self.mean) / self.std
        for i in range(len(Z)):
            Z[i, lengths[i]:] = 0           # keep padding at zero
        return Z.astype(np.float32)

    def fit(self, X, lengths, y):
        set_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        lengths = np.maximum(lengths, 1)
        Z = self._standardise(X, lengths, fit=True)
        self.net = _Net(X.shape[2], self.n_classes)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        loss_fn = nn.CrossEntropyLoss()
        n = len(Z)
        for _ in range(self.epochs):
            self.net.train()
            order = rng.permutation(n)
            for s in range(0, n, self.batch_size):
                idx = order[s:s + self.batch_size]
                xb, lb = Z[idx].copy(), lengths[idx].copy()
                if self.speed_aug:
                    for j in range(len(idx)):
                        xb[j], lb[j] = speed_perturb(xb[j], lb[j], rng)
                xb = xb + rng.normal(0, 0.05, xb.shape).astype(np.float32)   # small noise = robustness
                logits = self.net(torch.from_numpy(xb), torch.from_numpy(lb))
                loss = loss_fn(logits, torch.from_numpy(y[idx]).long())
                opt.zero_grad()
                loss.backward()
                opt.step()
        return self

    @torch.no_grad()
    def predict_proba(self, X, lengths):
        self.net.eval()
        lengths = np.maximum(lengths, 1)
        Z = self._standardise(X, lengths)
        logits = self.net(torch.from_numpy(Z), torch.from_numpy(lengths))
        return torch.softmax(logits, 1).numpy()

    def save(self, path, signs, feature_set):
        torch.save({"state": self.net.state_dict(), "mean": self.mean, "std": self.std,
                    "n_features": self.net.inp[0].in_features, "signs": signs,
                    "feature_set": feature_set}, path)

    @classmethod
    def load(cls, path):
        ck = torch.load(path, weights_only=False)
        m = cls(len(ck["signs"]))
        m.net = _Net(ck["n_features"], len(ck["signs"]))
        m.net.load_state_dict(ck["state"])
        m.mean, m.std = ck["mean"], ck["std"]
        return m, ck["signs"], ck["feature_set"]


# ---------------------------------------------------------------- Random Forest baseline
def summarise(X, lengths):
    rows = []
    for i in range(len(X)):
        v = X[i, :max(lengths[i], 1)]
        rows.append(np.concatenate([v.mean(0), v.std(0), v.min(0), v.max(0)]))
    return np.array(rows)


class ForestClassifier:
    def __init__(self, n_classes, seed=0, **_):
        self.n_classes = n_classes
        self.rf = RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1)

    def fit(self, X, lengths, y):
        self.rf.fit(summarise(X, lengths), y)
        return self

    def predict_proba(self, X, lengths):
        p = self.rf.predict_proba(summarise(X, lengths))
        full = np.zeros((len(X), self.n_classes))     # classes missing from training get probability 0
        full[:, self.rf.classes_] = p
        return full


MODELS = {"bilstm": BiLSTMClassifier, "forest": ForestClassifier}
