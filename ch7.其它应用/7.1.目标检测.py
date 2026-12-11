import torch
import torchvision
from PIL import Image,ImageFont,ImageDraw
import numpy as np

model=torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=True)
model.eval()

image=Image.open("test.jpg")
transform=torchvision.transforms.Compose([
    torchvision.transforms.ToTensor()
])
image_tensor=transform(image)
image_tensor=image_tensor.unsqueeze(0)

with torch.no_grad():
    output=model(image_tensor)
boxes=output[0]["boxes"]
labels=output[0]["labels"]

draw=ImageDraw.Draw(image)
font=ImageFont.truetype(
    font="simhei.ttf",
    size=np.floor(3e-2*1000+0.5).astype("int32")
)

for i in range(boxes.shape[0]):
    box=boxes[i].tolist()
    label=labels[i].item()
    draw.rectangle(box,outline="red",width=5)
    draw.text((box[0],box[1]),str(label),fill="red",font=font)
image.show()



