import torch
from mlp import MLP
model=MLP()
optimizer=torch.optim.Adam(model.parameters(),lr=1e-3)
checkpoint=torch.load(f"model_ckpt_10.pth")
model.load_state_dict(checkpoint["net"])
optimizer.load_state_dict(checkpoint["optimizer"])
start_epoch=checkpoint["epoch"]
max_epoch=20
for epoch in range(start_epoch,max_epoch):
    train_step(...)
    val_step(...)
    save_ckpt(...)