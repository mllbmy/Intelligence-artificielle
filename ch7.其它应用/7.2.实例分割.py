import torch
import torchvision
from PIL import Image
import numpy as np

model=torchvision.models.detection.maskrcnn_resnet50_fpn(pretrained=True)
model.eval()

image=Image.open("test.jpg")
transform=torchvision.transforms.Compose([
    torchvision.transforms.ToTensor()
])
image_tensor=transform(image)
image_tensor=image_tensor.unsqueeze(0)


with torch.no_grad():
    output=model(image_tensor)
masks=output[0]["masks"]
boxes=output[0]["boxes"]
labels=output[0]["labels"]

image_np=image_tensor.squeeze(0).permute(1,2,0).numpy()
colors=np.random.randint(0,255,(100,3))
for i in range(masks.shape[0]):
    mask=masks[i,0].numpy()
    mask=(mask>0.5).astype(int)
    image_np[mask==1]=colors[i]
result_image=Image.fromarray(image_np.astype("uint8"))
result_image.show()


