import torch
from torch import nn

X=torch.tensor([
    [10],[37.78]
], dtype=torch.float32)

Y=torch.tensor([
    [50],[100]
], dtype=torch.float32)

#X1=torch.tensor([[10]], dtype=torch.float32)
#Y1=torch.tensor([[50]], dtype=torch.float32)

#X2=torch.tensor([[37.78]], dtype=torch.float32)
#Y2=torch.tensor([[100]], dtype=torch.float32)


model=nn.Linear(1,1)
loss_func=torch.nn.MSELoss()
optimizer=torch.optim.SGD(model.parameters(), lr=0.0001)

for i in model.parameters():
    print (i)


#training pass
for i in range(1, 200000):

    optimizer.zero_grad()
    output=model(X)
    loss=loss_func(output, Y)
    loss.backward()
    optimizer.step()

    if i % 10000 == 0:
        for i in model.parameters():
            print (i)

print(f"loss:", (loss))

print("--------")

measurement=torch.tensor([
    [40]
], dtype=torch.float32)

model.eval()
with torch.no_grad():
    prediction=model(measurement)
    print(prediction)