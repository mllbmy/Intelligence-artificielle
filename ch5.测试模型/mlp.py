from torch import nn
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc=nn.Linear(784,10)
    def forward(self,x):
        x=x.view(x.shape[0],-1)
        x=self.fc(x)
        return x