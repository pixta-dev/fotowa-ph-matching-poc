import open_clip
from open_clip import create_model_from_pretrained
import torch
import numpy as np


class CLIP:
    def __init__(self, device="cuda:1", model_name="hf-hub:apple/DFN5B-CLIP-ViT-H-14"):
        self.device = device
        self.model, self.preprocess = create_model_from_pretrained(model_name)
        self.model.to(self.device)
        self.tokenizer = open_clip.get_tokenizer(model_name)

    def encode_text(self, text):
        text = self.tokenizer([text]).to(device=self.device)
        with torch.no_grad():
            text_feature = self.model.encode_text(text).detach().cpu().numpy()[0]
        return text_feature.astype(np.float32)

    def encode_image(self, image):
        image = self.preprocess(image).unsqueeze(0).to(device=self.device)
        with torch.no_grad():
            image_feature = self.model.encode_image(image).detach().cpu().numpy()[0]
        return image_feature.astype(np.float32)

