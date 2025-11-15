import torch
from torch import nn
from PIL import Image
from torchvision import transforms
import matplotlib.pyplot as plt
from typing import List, Tuple
from timeit import default_timer as timer
from tqdm import tqdm
from pathlib import Path
import torchvision

device = 'mps' if torch.backends.mps.is_available() else 'cpu'

def plot_and_pred_image(model: nn.Module, classes: List[str], image_path: str, image_size: Tuple[int,int] = (224,224), transform = None, device: torch.device = device):
    image = Image.open(image_path)

    if transform is not None:
        image_transform = transform
    else:
        image_transform = transforms.Compose([
            transforms.Resize(size=(image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])
    
    model.to(device)

    model.eval()
    with torch.inference_mode():
        transformed_image = image_transform(image).unsqueeze(dim=0)

        pred = model(transformed_image.to(device))

    pred_probs = torch.softmax(pred, dim=1)

    pred_label = torch.argmax(pred_probs, dim=1)

    plt.figure()
    plt.imshow(image)
    plt.title(f"pred:{classes[pred_label]}")
    plt.axis(False)

def pred_and_store(path_list: List[Path], model: nn.Module, transform: torchvision.transforms, classes: List[str], device: str = device):
    pred_list = []

    for path in tqdm(path_list):
        pred_dict = {}

        pred_dict["image_path"] = path
        class_name = path.parent.stem
        pred_dict["class_name"] = class_name

        start_timer = timer()

        img = Image.open(path)

        img_transformed = transform(img).unsqueeze(0).to(device)

        model.to(device)
        model.eval()

        with torch.inference_mode():
            logits = model(img_transformed)
            probs = logits.softmax(dim=1)
            pred = probs.argmax(dim=1)
            pred_class = classes[pred]

            pred_dict["pred_prob"] = probs
            pred_dict["pred_class"] = pred_class

            end_timer = timer()

            pred_dict["time"] = round(end_timer - start_timer, 4)

        pred_dict["correct"] = pred_class == class_name

        pred_list.append(pred_dict)

    return pred_list