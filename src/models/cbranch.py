import torch
import torch.nn as nn

class CBranch(nn.Module):
    def __init__(self, config):
        super(CBranch, self).__init__()
        self.config = config
        self.modality = config.model.modality

        input_dim = config.model.input_dim
        hidden_dim = config.model.hidden_dim

        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, 1)

        self.dropout = nn.Dropout(p =config.model.dropout)
        self.layer_norm = nn.LayerNorm(input_dim)

    def forward(self, x):
        if self.config.model.layer_norm == True:
            x = self.layer_norm(x)
        else:
            x = self.relu(self.fc1(x))

        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = torch.sigmoid(self.fc2(x))
        return x


class EnhancedCBranch(nn.Module):
    def __init__(self, config):
        super(EnhancedCBranch, self).__init__()
        self.config = config
        input_dim = config.model.input_dim
        hidden_dim = config.model.hidden_dim

        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.fc3 = nn.Linear(hidden_dim // 2, 1)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=config.model.dropout)
        self.layer_norm = nn.LayerNorm(input_dim)

    def forward(self, x):
        if self.config.model.layer_norm ==True :
            x = self.layer_norm(x)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        x = torch.sigmoid(self.fc3(x))
        return x
