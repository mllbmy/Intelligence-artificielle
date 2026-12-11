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
print(len(train_set),len(val_set),len(test_set))
print(train_set[0])
print(train_set[100])
from torch.utils.data import DataLoader
batch_size=64
train_loader=DataLoader(dataset=train_set,batch_size=batch_size,shuffle=True)
val_loader=DataLoader(dataset=val_set,batch_size=batch_size,shuffle=False)
test_loader=DataLoader(dataset=test_set,batch_size=batch_size,shuffle=False)

for batch,(images,labels) in enumerate(train_loader):
    print(batch,images.shape,labels.shape)


