from torchvision import models
vgg16=models.vgg16(weights=models.VGG16_Weights.DEFAULT)
from torch import nn
vgg16.features[0]=nn.Conv2d(1,64,3,padding=1)
vgg16.avgpool=nn.Sequential()
vgg16.classifier=nn.Linear(512,10)

import torch
img=torch.rand(5,1,32,32)
out=vgg16(img)
print(img.shape,out.shape)
