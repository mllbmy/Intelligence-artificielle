from torchvision.datasets import MNIST
train_set=MNIST(root="data",train=True,download=True)
test_set=MNIST(root="data",train=False,download=True)