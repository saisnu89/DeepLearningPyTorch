import sys
import torch
import pandas as pd
from torch import nn
import os

if not os.path.isdir("./model"):
    os.mkdir("./model")

df = pd.read_csv("./data/used_cars.csv")
age = df["model_year"].max() - df["model_year"]

milage=df["milage"]
milage= milage.str.replace(",","")
milage= milage.str.replace(" mi.","")
milage= milage.astype(int)

accident_free = df["accident"] == "None reported"
accident_free=accident_free.astype(int)

price = df["price"]
price = price.str.replace("$", "")
price = price.str.replace(",", "")
price = price.astype(int)

x = torch.column_stack([
    torch.tensor(age, dtype=torch.float32),
    torch.tensor(milage, dtype=torch.float32),
    torch.tensor(accident_free, dtype=torch.float32)
])

y = torch.tensor(price, dtype=torch.float32).reshape(-1, 1)

# normalize the data. make 0 the mean. All values of y will be between -1 and 1.

x_mean = x.mean(axis=0)
x_std = x.std(axis=0)
x = (x - x_mean) / x_std
torch.save(x_mean, "./model/x_mean.pt")
torch.save(x_std, "./model/x_std.pt")

y_mean = y.mean()
y_std = y.std()
y = (y - y_mean)/y_std
torch.save(y_mean, "./model/y_mean.pt")
torch.save(y_std, "./model/y_std.pt")
#print(y)
#sys.exit()

#print(age)
#print(milage)



model = nn.Linear(3,1)
loss_fn = torch.nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr = 0.01)

for i in range(1, 1000):

    optimizer.zero_grad()
    output=model(x)
    loss=loss_fn(output, y)
    loss.backward()
    optimizer.step()
    print(f"loss:", (loss))

torch.save(model.state_dict(), "./model/model.pt")




