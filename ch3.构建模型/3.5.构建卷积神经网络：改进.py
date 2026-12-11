from torch import nn
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features=nn.Sequential(
            nn.Conv2d(1,16,3,padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(2)
        )
        self.classifier=nn.Sequential(
            nn.Linear(16*14*14,1024),
            nn.ReLU(True),
            nn.Linear(1024, 10)
        )
    def forward(self,x):
        x=self.features(x)
        x=x.view(x.shape[0],-1)
        x=self.classifier(x)
        return x
import torch
cnn=CNN()
img=torch.rand(5,1,28,28)
out=cnn(img)
print(img.shape,out.shape)