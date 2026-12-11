import torch
import torchvision
import matplotlib.pyplot as plt

model=torch.hub.load("facebookresearch/pytorch_GAN_zoo:hub","DCGAN",pretrained=True)

num_images=64
noise, _=model.buildNoiseData(num_images)
with torch.no_grad():
    generated_images=model.test(noise)

imgs=torchvision.utils.make_grid(generated_images)
imgs=imgs.permute(1,2,0).numpy()
plt.imshow(imgs)
plt.show()

