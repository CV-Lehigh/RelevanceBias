import os
import pickle
from PIL import Image
import onnxruntime
import torch
from torchvision import transforms

import open_clip
from transformers import AutoImageProcessor, AutoModel


class EmbeddingModel:
    def __init__(self, device: str = None):
        self.dino_device = device or ("cuda:1" if torch.cuda.is_available() else "cpu")
        self.clip_device = device or ("cuda:2" if torch.cuda.is_available() else "cpu")
        self.resnet_device = device or ("cuda:3" if torch.cuda.is_available() else "cpu")

        # DINO
        self.dino_processor = AutoImageProcessor.from_pretrained('facebook/dinov2-base')
        self.dino_model = AutoModel.from_pretrained('facebook/dinov2-base').to(self.dino_device).eval()

        # CLIP
        self.clip_model, _, self.clip_preprocess = open_clip.create_model_and_transforms(
            'ViT-B-32', pretrained='laion2b_s34b_b79k'
        )
        self.clip_model.to(self.clip_device).eval()

        # ResNet ONNX
        self.resnet_session = onnxruntime.InferenceSession("/data/qit220/resnet50_embeddings.onnx")
        self.resnet_input_name = self.resnet_session.get_inputs()[0].name

    def dino_embed(self, image):
        inputs = self.dino_processor(images = image, return_tensors="pt").to(self.dino_device)
        with torch.no_grad():
            outputs = self.dino_model(**inputs)
        img_emb = outputs.last_hidden_state.mean(dim=1)
        
        return img_emb.cpu().numpy()
    
    def clip_embed(self, image):
        inputs = self.clip_preprocess(image).unsqueeze(0).to(self.clip_device)
        with torch.no_grad():
            img_emb = self.clip_model.encode_image(inputs.to(self.clip_device))
            img_emb /= img_emb.norm(dim=-1, keepdim=True)

        return img_emb.cpu().numpy()

    def resnet_embed(self, image):
        preprocess = transforms.Compose(
            [
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        inputs = preprocess(image).unsqueeze(0).numpy()
        outputs = self.resnet_session.run(None, {self.resnet_input_name: inputs})

        img_emb = outputs[0]
        return img_emb

def get_list(image_dir):
    image_files = []
    if any(os.path.isdir(os.path.join(image_dir, f)) for f in os.listdir(image_dir)):
        for subfolder1 in sorted(os.listdir(image_dir)):
            path1 = os.path.join(image_dir, subfolder1)
            if os.path.isdir(path1):
                for subfolder2 in sorted(os.listdir(path1)):
                    path2 = os.path.join(path1, subfolder2)
                    if os.path.isdir(path2):
                        for subfolder3 in sorted(os.listdir(path2)):
                            path3 = os.path.join(path2, subfolder3)
                            if os.path.isdir(path3):
                                image_files.extend([
                                    os.path.join(subfolder1, subfolder2, subfolder3, f)
                                    for f in sorted(os.listdir(path3))
                                    if f.lower().endswith(('.jpg', '.png'))
                                ])
                            else:
                                if subfolder3.lower().endswith(('.jpg', '.png')):
                                    image_files.append(os.path.join(subfolder1, subfolder2, subfolder3))
                    else:
                        if subfolder2.lower().endswith(('.jpg', '.png')):
                            image_files.append(os.path.join(subfolder1, subfolder2))
            else:
                if subfolder1.lower().endswith(('.jpg', '.png')):
                    image_files.append(subfolder1)
    else:
        image_files = [
            f for f in sorted(os.listdir(image_dir))
            if f.lower().endswith(('.jpg', '.png'))
        ]
    return image_files

def process_images(image_dir, save_path="embeddings.pkl"):
    model = EmbeddingModel()
    embeddings = {}
    from tqdm import tqdm
    image_files = get_list(image_dir)
    for image_file in tqdm(image_files):
        path = os.path.join(image_dir, image_file)
        with Image.open(path) as image:
            image = image.convert("RGB")

        emb_dict = {
            "dino": model.dino_embed(image),
            "clip": model.clip_embed(image),
            "resnet": model.resnet_embed(image),
        }
        embeddings[image_file] = emb_dict

    with open(save_path, "wb") as f:
        pickle.dump(embeddings, f)

    print(f"✅ Saved embeddings to {save_path}")


if __name__ == "__main__":
    image_dir = "/data/qit220/Dataset/relevancebias"
    process_images(image_dir, save_path="/data/qit220/Dataset/relevancebias/all_embeddings.pkl")