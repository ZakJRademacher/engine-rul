"""Two sequence models that read a window of sensor readings.

Both take a batch shaped (batch, window, features) and return one number per
window: the predicted cycles left.

- CNN: 1D convolutions slide along time and learn local shapes (a dip, a
  steepening slope) shared across the whole window, then a small dense head
  maps them to a number.
- LSTM: reads the window one cycle at a time, carrying a memory forward, and
  predicts from its state after the last cycle.
"""

import torch
from torch import nn


class CNN(nn.Module):
    def __init__(self, n_features: int, window: int, channels: int = 32, hidden: int = 64,
                 dropout: float = 0.2):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_features, channels, kernel_size=5, padding=2), nn.ReLU(),
            nn.Conv1d(channels, channels, kernel_size=5, padding=2), nn.ReLU(),
            nn.Conv1d(channels, channels, kernel_size=3, padding=1), nn.ReLU(),
        )
        # Flatten keeps WHERE in the window each pattern happened, which
        # matters here: wear near the end of the window is the newest news.
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(channels * window, hidden), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Conv1d wants (batch, channels, time); our windows are (batch, time, features).
        return self.head(self.conv(x.transpose(1, 2))).squeeze(-1)


class LSTM(nn.Module):
    def __init__(self, n_features: int, window: int, hidden: int = 64, layers: int = 2,
                 dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=layers, batch_first=True,
                            dropout=dropout)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)   # state after the last cycle


def window_summary(x: torch.Tensor) -> torch.Tensor:
    """(batch, window, features) -> (batch, 3 * features): last values, means, slopes.

    The same three numbers per sensor the tree baseline uses, computed inside
    the network so the exported model still takes only the raw window.
    """
    t = torch.arange(x.shape[1], dtype=x.dtype, device=x.device)
    t = t - t.mean()
    centred = x - x.mean(dim=1, keepdim=True)
    slope = torch.einsum("t,btf->bf", t, centred) / (t @ t)
    return torch.cat([x[:, -1, :], x.mean(dim=1), slope], dim=1)


class HybridCNN(nn.Module):
    """A CNN branch on the raw window plus the hand-made summary features.

    If the CNN alone can't rediscover "slope over 30 cycles" from the data,
    this hands it over directly, and the conv branch only has to add what
    the summaries miss.
    """

    def __init__(self, n_features: int, window: int, channels: int = 32, hidden: int = 64,
                 dropout: float = 0.2):
        super().__init__()
        self.conv = CNN(n_features, window, channels, hidden, dropout).conv
        self.conv_out = nn.Sequential(nn.Flatten(), nn.Linear(channels * window, hidden),
                                      nn.ReLU())
        self.summary_out = nn.Sequential(nn.Linear(3 * n_features, hidden), nn.ReLU())
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, hidden), nn.ReLU(),
                                  nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        learned = self.conv_out(self.conv(x.transpose(1, 2)))
        summary = self.summary_out(window_summary(x))
        return self.head(torch.cat([learned, summary], dim=1)).squeeze(-1)


MODELS = {"cnn": CNN, "lstm": LSTM, "hybrid": HybridCNN}


def build_model(name: str, n_features: int, window: int) -> nn.Module:
    return MODELS[name](n_features=n_features, window=window)
