from torchvision import models
vgg16=models.vgg16(weights=models.VGG16_Weights.DEFAULT)
print(vgg16)
