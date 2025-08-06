import torch
import torch.nn as nn 

class StatisticalActivation(nn.Module):
    def forward(self, x):
        mean = x.mean(dim=0, keepdim=True)
        std = x.std(dim=0, keepdim=True) + 1e-6
        normalized = (x - mean) / std
        return torch.tanh(normalized)
    
class VarianceAdaptiveLayer(nn.Module):
    def __init__ (self, input_dim, output_dim):
        super().__init__()
        self.W = nn.Parameter(torch.randn(input_dim, output_dim))
        self.alpha = nn.Parameter(torch.tensor(0.1))

    def forward(self, x):
        base = torch.matmul(x, self.W)
        variance = x.var(dim=0, keepdim=True)
        noise = torch.randn_like(base)
        adjusted = base + self.alpha * variance * noise
        return torch.relu(adjusted)
    
class StatisticalModel(nn.Module):
    def __init__ (self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.var_layer = VarianceAdaptiveLayer(input_dim, hidden_dim)
        self.stat_activation = StatisticalActivation()
        self.fc_out = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = self.var_layer(x)
        x = self.stat_activation(x)
        return self.fc_out(x)
    
model = StatisticalModel(input_dim=16, hidden_dim=16, output_dim=4)
sample_input = torch.randn(5, 16)
output = model(sample_input)
print(output)