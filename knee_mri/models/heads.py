import torch.nn as nn


class GroupHead(nn.Module):
    """Linear -> GELU -> Linear over a group's shared study embedding, one
    logit per label in the group. Kept deliberately small (hidden_dim -> half
    -> n_labels) -- the shared trunk is doing the representational work, the
    head just needs to split it back out per label.
    """

    def __init__(self, hidden_dim, n_labels):
        super().__init__()
        mid = max(hidden_dim // 2, n_labels)
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, mid),
            nn.GELU(),
            nn.Linear(mid, n_labels),
        )

    def forward(self, x):
        return self.net(x)
