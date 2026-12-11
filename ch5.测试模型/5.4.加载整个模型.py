import torch
mlp=torch.jit.load("model_whole.pth")

img=torch.rand(5,28,28)
out=mlp(img)
print(img.shape,out.shape)