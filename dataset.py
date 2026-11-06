import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as transforms

class Edges2ShoesDataset(Dataset):
    def __init__(self, root_dir):
        self.root_dir = root_dir
        self.files = [f for f in os.listdir(root_dir) if f.endswith('.jpg')]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img_path = os.path.join(self.root_dir, self.files[idx])
        image = Image.open(img_path).convert("RGB")
        w, h = image.size
        sketch = image.crop((0, 0, w // 2, h))
        photo = image.crop((w // 2, 0, w, h))
        transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        sketch = transform(sketch)
        photo = transform(photo)
        sketch_gray = 0.2989 * sketch[0:1] + 0.5870 * sketch[1:2] + 0.1140 * sketch[2:3]
        return sketch_gray, photo
