from torchvision.datasets import MNIST
from torchvision import transforms
transform=transforms.Compose([
    transforms.RandomRotation(degrees=10),
    transforms.RandomResizedCrop(size=(28,28),scale=(0.8,1.2)),
    transforms.ToTensor()
])
train_set=MNIST(root="data",train=True,download=True,transform=transform)
test_set=MNIST(root="data",train=False,download=True)
from torch.utils.data import random_split
train_set,val_set=random_split(dataset=train_set,lengths=(55000,5000))

from torch.utils.data import DataLoader
batch_size=64
train_loader=DataLoader(dataset=train_set,batch_size=batch_size,shuffle=True)
val_loader=DataLoader(dataset=val_set,batch_size=batch_size,shuffle=False)
test_loader=DataLoader(dataset=test_set,batch_size=batch_size,shuffle=False)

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

def train_step(train_loader,model,loss_func,optimizer,scheduler):
    model.train()
    for batch, (images,labels) in enumerate(train_loader):
        optimizer.zero_grad()
        pred=model(images)
        loss=loss_func(pred,labels)
        loss.backward()
        optimizer.step()
        if batch % 100 == 0:
            loss = loss.item()
            current = (batch + 1) * len(images)
            total = len(train_set)
            print(f"train loss:{loss:>7f} [{current:>5d}/{total:>5d}]")
    scheduler.step()
def val_step(val_loader,model):
    model.eval()
    total_correct=0
    with torch.no_grad():
        for batch, (images,labels) in enumerate(val_loader):
            pred=model(images)
            correct=(pred.argmax(1)==labels)
            correct=correct.type(torch.float)
            correct=correct.sum()
            correct=correct.item()
            total_correct+=correct
    accuracy=total_correct/len(val_set)*100
    print(f"test accuracy:{accuracy:>0.2f}%")

import torch
model=MLP()
model.train()
loss_func=nn.CrossEntropyLoss()
optimizer=torch.optim.Adam(model.parameters(),lr=1e-3)
scheduler=torch.optim.lr_scheduler.ExponentialLR(optimizer,gamma=0.9)

max_epoch=20
for epoch in range(max_epoch):
    print(f"epoch:{epoch+1:>2d}")
    train_step(train_loader,model,loss_func,optimizer,scheduler)
    val_step(val_loader,model)
