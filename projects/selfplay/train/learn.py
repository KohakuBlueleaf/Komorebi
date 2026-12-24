"""The network in torch: its training on the self-play rows, and its answers in batches
on a GPU."""

import numpy as np
import torch
import torch.nn.functional as F

from projects.selfplay.net import model
from projects.selfplay.train import native


def symmetry_table():
    """[8, 64]: where symmetry k takes square s, as game/othello.hpp has it."""
    table = np.empty((8, 64), np.int64)
    for which in range(8):
        for s in range(64):
            board = np.array([1 << s, 0] if s < 32 else [0, 1 << (s - 32)], np.uint32)
            low, high = native.symmetry(board, which)
            table[which, s] = np.log2(low) if low else 32 + np.log2(high)
    return table


class Network(torch.nn.Module):
    def __init__(self, hidden):
        super().__init__()
        widths = [model.INPUTS, *hidden, model.OUTPUTS]
        self.layers = torch.nn.ModuleList(map(torch.nn.Linear, widths, widths[1:]))
        torch.nn.init.zeros_(self.layers[-1].weight)
        torch.nn.init.zeros_(self.layers[-1].bias)

    def forward(self, x):
        for layer in self.layers[:-1]:
            x = F.relu(layer(x))
        y = self.layers[-1](x)
        return y[:, model.VALUE], y[:, : model.VALUE]

    def arrays(self):
        """The layers as net/model.py takes them."""
        return [
            (at.weight.detach().T.cpu().numpy().copy(), at.bias.detach().cpu().numpy())
            for at in self.layers
        ]


def load(path, device):
    """A saved network on a device."""
    layers = model.load(path)
    network = Network([len(b) for _, b in layers[:-1]]).to(device)
    with torch.no_grad():
        for at, (w, b) in zip(network.layers, layers):
            at.weight.copy_(torch.from_numpy(w.T))
            at.bias.copy_(torch.from_numpy(b))
    return network


def planes(words):
    """Boards (n, halves, int32 on a device) as zeros and ones, 32 a half."""
    shifts = torch.arange(32, device=words.device)
    return (words[:, :, None] >> shifts & 1).flatten(1).float()


def evaluator(network):
    """The network as the games take it: positions -> values before tanh, logits (both
    bfloat16 bits)."""
    device = next(network.parameters()).device

    @torch.inference_mode()
    def evaluate(positions):
        words = torch.from_numpy(positions.view(np.int32)).to(device)
        value, logits = network(planes(words))
        both = torch.cat([value[:, None], logits], 1)
        rows = both.to(torch.bfloat16).view(torch.int16).cpu().numpy().view(np.uint16)
        return rows[:, 0], rows[:, 1:]

    return evaluate


class Learner:
    """Adam on the policy's cross entropy with the visits, over the legal moves
    alone, and the value's squared error with the result; a random symmetry a row."""

    def __init__(self, hidden, device, rate=1e-3):
        self.device = device
        self.network = Network(hidden).to(device)
        self.adam = torch.optim.AdamW(
            self.network.parameters(), lr=rate, weight_decay=1e-4
        )
        table = torch.from_numpy(symmetry_table()).to(device)
        self.source = table.argsort(1)  # which square symmetry k brings to square s
        self.rows = []  # one entry a generation, the newest last

    def add(self, positions, visits, result, window):
        """Keeps the rows of the last `window` generations on the GPU."""
        boards = np.concatenate([positions, native.legal_moves(positions)], 1)
        new = (boards.view(np.int32), visits.astype(np.int16), result)
        self.rows.append([torch.from_numpy(a).to(self.device) for a in new])
        self.rows = self.rows[-window:]

    def train(self, steps, batch=4096):
        """Returns the mean policy and value losses."""
        boards, visits, result = map(torch.cat, zip(*self.rows))
        sums = torch.zeros(2, device=self.device)
        for _ in range(steps):
            at = torch.randint(len(result), (batch,), device=self.device)
            source = self.source[torch.randint(8, (batch,), device=self.device)]
            x = planes(boards[at]).view(-1, 3, 64)
            x = x.gather(2, source[:, None].expand(-1, 3, -1))
            target = visits[at].float().gather(1, source)
            target /= target.sum(1, keepdim=True)
            value, logits = self.network(x[:, :2].flatten(1))
            logits = logits.masked_fill(x[:, 2] == 0, -1e9)
            policy = -(target * logits.log_softmax(1)).sum(1).mean()
            error = F.mse_loss(torch.tanh(value), result[at].float())
            self.adam.zero_grad(set_to_none=True)
            (policy + error).backward()
            self.adam.step()
            sums += torch.stack([policy, error]).detach()
        return (sums / steps).tolist()
