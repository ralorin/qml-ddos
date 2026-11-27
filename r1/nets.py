# PyTorch side: the classical networks of 10_classical.py, the wrapper that turns a PennyLane
# circuit into a model, and the training loop that all of them share.

import numpy as np
import torch
from torch import nn
from sklearn.model_selection import train_test_split

torch.set_default_dtype(torch.float64)


class MLP(nn.Module):
    # 8 x 16 x 8 hidden units with ELU, like the ANN of the first version
    def __init__(self, d, n_out, hidden=(8, 16, 8)):
        super().__init__()
        layers, prev = [], d
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ELU()]
            prev = h
        layers.append(nn.Linear(prev, n_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class CNN1D(nn.Module):
    # the feature vector is read as a 1-channel sequence; two convolutions of 16 channels
    # (kernel 3, padding 1, so the length stays d) and a linear layer on top
    def __init__(self, d, n_out):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(1, 16, 3, padding=1), nn.ReLU(),
                                  nn.Conv1d(16, 16, 3, padding=1), nn.ReLU())
        self.out = nn.Linear(16 * d, n_out)

    def forward(self, x):
        return self.out(self.conv(x[:, None, :]).flatten(1))


class LSTMNet(nn.Module):
    # one feature per time step; the last hidden state (16 units) goes to the output layer
    def __init__(self, d, n_out):
        super().__init__()
        self.lstm = nn.LSTM(1, 16, batch_first=True)
        self.out = nn.Linear(16, n_out)

    def forward(self, x):
        h, _ = self.lstm(x[:, :, None])
        return self.out(h[:, -1])


class QNN(nn.Module):
    """Wraps a PennyLane circuit that returns probabilities. Binary: the output is
    P(readout = 1). Multi-class: probabilities of the first n_classes basis states,
    renormalised."""
    def __init__(self, circuit, n_theta, n_classes, seed):
        super().__init__()
        # initial angles uniform in [0, 2 pi), fixed by the seed
        g = torch.Generator().manual_seed(seed)
        self.theta = nn.Parameter(2 * np.pi * torch.rand(n_theta, generator=g))
        self.circuit = circuit
        self.n_classes = n_classes

    def forward(self, x):
        p = self.circuit(x, self.theta)
        if self.n_classes == 2:
            return p[..., 1]
        p = p[..., :self.n_classes]
        return p / p.sum(dim=-1, keepdim=True)


def _loss(out, y, n_classes, is_prob):
    # is_prob: the model already gives probabilities (QNN); otherwise logits (classical nets)
    if n_classes == 2:
        if is_prob:
            return nn.functional.binary_cross_entropy(out.clamp(1e-7, 1 - 1e-7), y.double())
        return nn.functional.binary_cross_entropy_with_logits(out[:, 0], y.double())
    if is_prob:
        return nn.functional.nll_loss(torch.log(out.clamp_min(1e-12)), y)
    return nn.functional.cross_entropy(out, y)


def fit(make_model, x, y, n_classes, lr, seed, is_prob=False, max_epochs=200, patience=10):
    """Adam, early stopping on 20 % of the training data (stratified). Returns the model with
    the weights of the best validation epoch, its validation loss and the validation loss of
    every epoch."""
    torch.manual_seed(seed)
    x_tr, x_val, y_tr, y_val = train_test_split(x, y, test_size=0.2, stratify=y, random_state=seed)
    x_tr, x_val = torch.tensor(x_tr), torch.tensor(x_val)
    y_tr, y_val = torch.tensor(y_tr), torch.tensor(y_val)

    model = make_model()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    batch = 20 if len(x_tr) < 1000 else 256   # small batches for the small samples
    best, best_state, wait, history = np.inf, None, 0, []
    g = torch.Generator().manual_seed(seed)   # order of the mini-batches

    for epoch in range(max_epochs):
        model.train()
        perm = torch.randperm(len(x_tr), generator=g)
        for i in range(0, len(x_tr), batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            loss = _loss(model(x_tr[idx]), y_tr[idx], n_classes, is_prob)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            val = _loss(model(x_val), y_val, n_classes, is_prob).item()
        history.append(val)
        # stop after `patience` epochs without improving the best validation loss
        if val < best - 1e-6:
            best, wait = val, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_state)
    return model, best, history


def predict(model, x, n_classes, is_prob=False, batch=4096):
    """Returns (predicted labels, scores). Binary scores are P(attack)."""
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            outs.append(model(torch.tensor(x[i:i + batch])))
    out = torch.cat(outs)
    if n_classes == 2:
        p = out if is_prob else torch.sigmoid(out[:, 0])
        p = p.numpy()
        return (p >= 0.5).astype(int), p
    p = out if is_prob else torch.softmax(out, dim=1)
    p = p.numpy()
    return p.argmax(axis=1), p
