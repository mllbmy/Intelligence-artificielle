from torchvision.datasets import MNIST
train_set=MNIST(root="data",train=True,download=True)
test_set=MNIST(root="data",train=False,download=True)
from torch.utils.data import random_split
train_set,val_set=random_split(dataset=train_set,lengths=(55000,5000))
print(len(train_set),len(val_set),len(test_set))
print(train_set[0])
print(train_set[100])