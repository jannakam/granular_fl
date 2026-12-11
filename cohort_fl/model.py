"""
The local model: a 1-D convolutional network for 12-lead ECGs (PyTorch).

Every institution trains this same architecture on its own records; FedAvg
averages the institutions' weights into the global model.

Input   (batch, 12, 1000)  12 leads x 10 s at 100 Hz, millivolts, baseline removed
Output  (batch,)           one logit; sigmoid(logit) = probability of MI

Architecture (~310k parameters)
    stem    Conv1d(12->32, kernel 15, stride 2) + GroupNorm + ReLU     -> 32 x 500
    block 1 residual, 32 -> 32,  stride 2                               -> 32 x 250
    block 2 residual, 32 -> 64,  stride 2                               -> 64 x 125
    block 3 residual, 64 -> 64,  stride 2                               -> 64 x 63
    block 4 residual, 64 -> 128, stride 2                               -> 128 x 32
    head    global average pool -> dropout 0.2 -> Linear(128 -> 1)

Why GroupNorm instead of BatchNorm: BatchNorm keeps running statistics of
each institution's data, which differ under demographic skew and are a known
problem when averaging models in federated learning (Hsieh et al., ICML 2020);
GroupNorm has no such statistics. It also makes every record's loss depend on
that record alone, which the per-record contribution measurements in Step 4
rely on.
"""
import torch
from torch import nn


class ResBlock1d(nn.Module):
    def __init__(self, c_in, c_out, stride=2, kernel=7, groups=8):
        super().__init__()
        pad = kernel // 2
        self.conv1 = nn.Conv1d(c_in, c_out, kernel, stride=stride, padding=pad, bias=False)
        self.norm1 = nn.GroupNorm(groups, c_out)
        self.conv2 = nn.Conv1d(c_out, c_out, kernel, padding=pad, bias=False)
        self.norm2 = nn.GroupNorm(groups, c_out)
        self.act = nn.ReLU()
        if c_in == c_out and stride == 1:
            self.skip = nn.Identity()
        else:
            self.skip = nn.Sequential(nn.Conv1d(c_in, c_out, 1, stride=stride, bias=False),
                                      nn.GroupNorm(groups, c_out))

    def forward(self, x):
        h = self.act(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return self.act(h + self.skip(x))


class ECGNet(nn.Module):
    def __init__(self, n_leads=12, widths=(32, 32, 64, 64, 128), dropout=0.2):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(n_leads, widths[0], 15, stride=2, padding=7, bias=False),
            nn.GroupNorm(8, widths[0]), nn.ReLU())
        self.blocks = nn.Sequential(*[ResBlock1d(a, b, stride=2) for a, b in zip(widths[:-1], widths[1:])])
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(widths[-1], 1)

    def forward(self, x):
        h = self.pool(self.blocks(self.stem(x))).squeeze(-1)
        return self.head(self.drop(h)).squeeze(-1)


if __name__ == "__main__":
    m = ECGNet()
    print(m)
    print(f"{sum(p.numel() for p in m.parameters()):,} parameters")
    print("output shape for a batch of 4:", tuple(m(torch.randn(4, 12, 1000)).shape))
