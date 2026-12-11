model=VGG16_New()
params=[
    {"params":list(model.parameters())[:2],"lr":1e-1},
    {"params":list(model.parameters())[2:-2],"lr":1e-4},
    {"params":list(model.parameters())[-2:],"lr":0}
]
optimizer=torch.optim.Adam(params)