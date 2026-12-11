import torch
from mlp import MLP
mlp=MLP()
state_dict=torch.load("model_weight.pth")
mlp.load_state_dict(state_dict)

img=torch.rand(5,28,28)
out=mlp(img)
print(img.shape,out.shape)
