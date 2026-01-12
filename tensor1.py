import torch
from torch import nn

x=torch.tensor([
    [0.0,],
    [45.0],
    [32.0],
    [40.0]
], dtype=torch.float32)

model=nn.Linear(1,1)

model.bias=nn.Parameter(torch.tensor(32.0))
model.weight=nn.Parameter(torch.tensor([[1.8]]))

y_pred=model(x)

print(model.bias)
print(model.weight)
print (y_pred)

