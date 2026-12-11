import torch
x=[1,2]
x=torch.tensor(x)
print(x)

y=torch.rand(2,2)
print(y)

print(x.dtype,x.shape,x.requires_grad)
print(y.dtype,y.shape,y.requires_grad)

z=torch.tensor([1,2],dtype=torch.float32,requires_grad=True)
print(z.dtype,z.shape,z.requires_grad)

x1=torch.tensor([10])
x2=x1.item()
print(x1,type(x1))
print(x2,type(x2))


y1=torch.rand(2,2)
y2=y1.numpy()
print(y1,type(y1))
print(y2,type(y2))

z1=torch.rand(4,4)
z2=z1.view(2,8)
print(z1.shape,z2.shape)


