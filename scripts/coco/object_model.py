from torch import nn

from scripts.coco.model import CocoCaptionVLM


class CocoObjectClassifier(nn.Module):
    def __init__(self, num_classes=80, width=128):
        super().__init__()
        captioner = CocoCaptionVLM(width=width)
        self.patch_embed = captioner.patch_embed
        self.image_positions = captioner.image_positions
        self.image_encoder = captioner.image_encoder
        self.classifier = nn.Linear(width, num_classes)

    encode_image = CocoCaptionVLM.encode_image

    def forward(self, images):
        image_tokens = self.encode_image(images)
        return self.classifier(image_tokens.mean(dim=1))