import os
import torch
from typing import Callable, Optional
from torch.utils.data.dataset import Dataset
import numpy as np
from PIL import Image


class ChiliData(Dataset):
    def __init__(self,
                 root: str,
                 split: str = "train",
                 transform: Optional[Callable] = None,
                 target_transform: Optional[Callable] = None):
        self.root = root
        self.split = split
        self.transform = transform
        self.target_transform = target_transform
        self.imagesList = []
        self.annotationsList = []

        if (split != "train") and (split != "val") and (split != "test") and (split != "single"):
            print("Error: split must be 'train', 'val', single, or 'test'")
            exit(0)

        self.imagesPath = root + "Images/Images/" + split + "/"
        self.annotationsPath = root + "Images/Annotations/" + split + "/"

        imagesList = []
        annotationsList = []

        for imagePath in os.listdir(self.imagesPath):
            imagesList.append(imagePath)

        for annotationPath in os.listdir(self.annotationsPath):
            annotationsList.append(annotationPath)

        self.imagesList = imagesList
        self.annotationsList = annotationsList

    def __getitem__(self, index):
        image = Image.open(self.imagesPath + self.imagesList[index]).convert('RGB')
        target = Image.open(self.annotationsPath + self.annotationsList[index])

        #Remapping labels
        # The left column is like so for each chili video
        # 1, 2 3, 5 for vid 1; 1, 2, 3, 4 for vid 2; 0, 3, 2, 1 for vid 3;
        label_mapping = {
            1: 0,
            2: 1,
            3: 2,
            5: 3

        }

        target = np.array(target)

        remappedTarget = target.copy()

        for key, value in label_mapping.items():
            remappedTarget[target == key] = value

        remappedTarget = Image.fromarray(remappedTarget)

        if self.transform is not None:
            image = self.transform(image)

        if self.target_transform is not None:
            remappedTarget = self.target_transform(remappedTarget)

        remappedTarget = torch.from_numpy(np.array(remappedTarget)).long()

        return (image, remappedTarget)

    def __len__(self):
        return len(self.imagesList)