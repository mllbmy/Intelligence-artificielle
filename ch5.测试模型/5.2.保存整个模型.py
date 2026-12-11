import torch
from mlp import MLP
mlp=MLP()
scripted_module=torch.jit.script(mlp)
torch.jit.save(scripted_module,"model_whole.pth")