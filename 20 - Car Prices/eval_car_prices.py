import torch
#import pandas as pd
from torch import nn


x_mean = torch.load("./model/X_mean.pt", weights_only=True)
x_std = torch.load("./model/X_std.pt", weights_only=True)
y_mean = torch.load("./model/y_mean.pt", weights_only=True)
y_std = torch.load("./model/y_std.pt", weights_only=True)

model = nn.Linear(3,1)
model.load_state_dict(torch.load("./model/model.pt", weights_only=True))

model.eval()

x = torch.tensor([
    [5.0, 10000.0, 1.0],
    [6, 50000, 1.0],
    [10,120000, 1.0]
], dtype=torch.float32)

with torch.no_grad():
    prediction = model((x - x_mean)/x_std)
    print(prediction * y_std + y_mean)
    #print(prediction)