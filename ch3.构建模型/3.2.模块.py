import torch
from torch import nn
x=torch.rand(1,16,16)
conv=nn.Conv2d(1,4,3,1,1)
y=conv(x)
print(x.shape,y.shape)

pool=nn.MaxPool2d(2)
z=pool(y)
print(y.shape,z.shape)

relu=nn.ReLU(True)
u=relu(z)
print(z.shape,u.shape)

linear=nn.Linear(4*8*8,10)
u=u.view(1,-1)
v=linear(u)
print(u.shape,v.shape)
