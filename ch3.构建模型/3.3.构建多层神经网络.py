from torch import nn
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1=nn.Linear(28*28,1024)
        self.relu=nn.ReLU(True)
        self.fc2=nn.Linear(1024,10)
    def forward(self,x):
        x=x.view(x.shape[0],-1)
        x=self.fc1(x)
        x=self.relu(x)
        x=self.fc2(x)
        return x
import torch
mlp=MLP()
img=torch.rand(5,28,28)
out=mlp(img)
print(img.shape,out.shape)

