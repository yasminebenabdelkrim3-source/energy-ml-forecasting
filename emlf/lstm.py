"""Small LSTM regressor (PyTorch) on sequences of daily features, with early stopping."""
import copy

import numpy as np
import torch
from torch import nn


class _Net(nn.Module):
    def __init__(self, n_in, hidden=16, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(n_in, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(self.drop(out[:, -1])).squeeze(-1)


def make_sequences(X: np.ndarray, lookback: int) -> np.ndarray:
    """Row i of the output holds X[i - lookback + 1 .. i] (rows before lookback are padded with the first row)."""
    pad = np.repeat(X[:1], lookback - 1, axis=0)
    Xp = np.vstack([pad, X])
    idx = np.arange(len(X))[:, None] + np.arange(lookback)[None, :]
    return Xp[idx]


class LSTMRegressor:
    """The last `val_share` of the (time-ordered) training set is held out; training stops when the
    validation loss has not improved for `patience` epochs and the best weights are kept."""

    def __init__(self, lookback=22, hidden=16, max_epochs=40, patience=4, lr=1e-3, batch=128,
                 weight_decay=1e-4, val_share=0.15, seed=0):
        self.__dict__.update(lookback=lookback, hidden=hidden, max_epochs=max_epochs, patience=patience, lr=lr,
                             batch=batch, weight_decay=weight_decay, val_share=val_share, seed=seed)

    def fit(self, X, y):
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-8
        self.ymu, self.ysd = y.mean(), y.std() + 1e-8
        S = torch.tensor(make_sequences((X - self.mu) / self.sd, self.lookback), dtype=torch.float32)
        t = torch.tensor((y - self.ymu) / self.ysd, dtype=torch.float32)
        n_val = int(len(t) * self.val_share)
        S_tr, t_tr, S_va, t_va = S[:-n_val], t[:-n_val], S[-n_val:], t[-n_val:]
        self.net = _Net(X.shape[1], self.hidden)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        best, best_state, wait = np.inf, None, 0
        self.epochs_run = 0
        for _ in range(self.max_epochs):
            self.net.train()
            perm = rng.permutation(len(t_tr))
            for i in range(0, len(perm), self.batch):
                b = perm[i:i + self.batch]
                opt.zero_grad()
                loss = ((self.net(S_tr[b]) - t_tr[b]) ** 2).mean()
                loss.backward()
                opt.step()
            self.net.eval()
            with torch.no_grad():
                v = float(((self.net(S_va) - t_va) ** 2).mean())
            self.epochs_run += 1
            if v < best - 1e-4:
                best, best_state, wait = v, copy.deepcopy(self.net.state_dict()), 0
            else:
                wait += 1
                if wait >= self.patience:
                    break
        self.net.load_state_dict(best_state)
        return self

    def predict(self, X_hist, n_new):
        """Predict the last `n_new` rows of X_hist (earlier rows only provide the look-back)."""
        S = torch.tensor(make_sequences((X_hist - self.mu) / self.sd, self.lookback)[-n_new:], dtype=torch.float32)
        self.net.eval()
        with torch.no_grad():
            return self.net(S).numpy() * self.ysd + self.ymu
