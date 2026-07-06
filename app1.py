import requests
from PIL import Image
import matplotlib.pyplot as plt
from transformers import BlipProcessor, BlipForConditionalGeneration

# Load processor and model
model_name = "Salesforce/blip-image-captioning-base"

processor = BlipProcessor.from_pretrained(model_name)
model = BlipForConditionalGeneration.from_pretrained(model_name)

# Load image
img_url = "https://images.unsplash.com/photo-1478098711619-5ab0b478d6e6"
image = Image.open(requests.get(img_url, stream=True).raw).convert("RGB")

# Display image
plt.imshow(image)
plt.axis("off")
plt.show()

# Process image
inputs = processor(images=image, return_tensors="pt")

# Generate caption
output = model.generate(**inputs)

# Decode caption
caption = processor.decode(output[0], skip_special_tokens=True)

print("Caption:", caption)
