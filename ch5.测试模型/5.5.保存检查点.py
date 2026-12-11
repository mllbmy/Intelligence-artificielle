import torch
from mlp import MLP
model=MLP()
optimizer=torch.optim.Adam(model.parameters(),lr=1e-3)
max_epoch=20
for epoch in range(max_epoch):
    train_step(...)
    val_step(...)
    checkpoint={
        "net":model.state_dict(),
        "optimizer":optimizer.state_dict(),
        "epoch":epoch
    }
    torch.save(checkpoint,f"model_ckpt_{epoch}.pth")
