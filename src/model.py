"""Neural network (MLP) that classifies a repository."""
from torch import nn


class RepoClassifier(nn.Module):
    def __init__(self, n_inputs, hidden1=64, hidden2=32, dropout=0.3):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(n_inputs, hidden1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden2, 2),   # 2 scores: not beginner / beginner-friendly
        )

    def forward(self, x):
        return self.layers(x)        # raw scores, CrossEntropyLoss applies softmax