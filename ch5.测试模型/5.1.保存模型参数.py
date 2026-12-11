import torch
from mlp import MLP
mlp=MLP()
state_dict=mlp.state_dict()
torch.save(state_dict,"model_weight.pth")
