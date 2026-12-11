from torch import nn
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv=nn.Conv2d(1,16,3,padding=1)
        self.relu1=nn.ReLU(True)
        self.pool=nn.MaxPool2d(2)
        self.fc1=nn.Linear(16*14*14,1024)
        self.relu2=nn.ReLU(True)
        self.fc2=nn.Linear(1024,10)
    def forward(self,x):
        x=self.conv(x)
        x=self.relu1(x)
        x=self.pool(x)
        x=x.view(x.shape[0],-1)
        x=self.fc1(x)
        x=self.relu2(x)
        x=self.fc2(x)
        return x
import torch
cnn=CNN()
img=torch.rand(5,1,28,28)
out=cnn(img)
print(img.shape,out.shape)