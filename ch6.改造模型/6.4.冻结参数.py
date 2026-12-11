from torch import nn
from torchvision import models

class VGG16_New(nn.Module):
    def __init__(self):
        super().__init__()
        vgg16=models.vgg16(weights=models.VGG16_Weights.DEFAULT)
        self.features=vgg16.features
        for param in self.features.parameters():
            param.requires_grad=False
        self.features[0]=nn.Conv2d(1,64,3,padding=1)
        self.classifier=nn.Linear(512,10)
        self.pad=nn.ReflectionPad2d(2)
    def forward(self,x):
        x=self.pad(x)
        x=self.features(x)
        x=x.view(x.shape[0],-1)
        x=self.classifier(x)
        return x
import torch
vgg16_new=VGG16_New()
img=torch.rand(5,1,28,28)
out=vgg16_new(img)
print(img.shape,out.shape)