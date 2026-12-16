import json
from pathlib import Path
import torch
from PIL import Image
from torchvision.transforms import ColorJitter
from torchvision import tv_tensors
from torchvision.transforms import v2
from torchvision.transforms.v2 import functional as F

class RGBTPairs(torch.utils.data.Dataset):

    def __init__(self, annotation, classes, training=False, fast_v2=False):
        self.annotation = str(annotation)
        self.document = json.loads(Path(annotation).read_text())
        self.images = self.document['images']
        category_ids = {item['name']: item['id'] for item in self.document['categories']}
        self.category_ids = [category_ids[name] for name in classes]
        self.labels = {cid: index for index, cid in enumerate(self.category_ids)}
        self.annotations = {item['id']: [] for item in self.images}
        for item in self.document['annotations']:
            if item['category_id'] in self.labels and (not any((item.get(flag) for flag in ('ignore', 'iscrowd', 'uncertain')))):
                self.annotations[item['image_id']].append(item)
        self.training = training
        self.color = ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3)
        if fast_v2:
            self.zoom_out = v2.RandomZoomOut(fill=0, side_range=(1.0, 1.5), p=0.3)
            self.crop_prob = 0.5
        else:
            self.zoom_out = v2.RandomZoomOut(fill=0)
            self.crop_prob = 0.8
        self.crop = v2.RandomIoUCrop()

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        info = self.images[index]
        with Image.open(info['rgb_filename']) as source:
            rgb = source.convert('RGB')
        with Image.open(info['ir_filename']) as source:
            thermal = source.convert('RGB').resize(rgb.size, Image.Resampling.BILINEAR)
        w, h = rgb.size
        ann = self.annotations[info['id']]
        xywh = torch.tensor([row['bbox'] for row in ann], dtype=torch.float32).reshape(-1, 4)
        boxes = torch.cat((xywh[:, :2], xywh[:, :2] + xywh[:, 2:]), dim=1)
        boxes[:, 0::2].clamp_(0, w)
        boxes[:, 1::2].clamp_(0, h)
        keep = (boxes[:, 2:] - boxes[:, :2] >= 1).all(dim=1)
        boxes = boxes[keep]
        labels = torch.tensor([self.labels[row['category_id']] for row in ann], dtype=torch.long)[keep]
        if self.training and torch.rand(()) < 0.5:
            rgb = self.color(rgb)
        image = tv_tensors.Image(torch.cat([F.pil_to_tensor(rgb), F.pil_to_tensor(thermal)]))
        if self.training:
            target = dict(boxes=tv_tensors.BoundingBoxes(boxes, format='XYXY', canvas_size=(h, w)), labels=labels)
            image, target = self.zoom_out(image, target)
            if len(labels) and torch.rand(()) < self.crop_prob:
                image, target = self.crop(image, target)
            if torch.rand(()) < 0.5:
                image, target = v2.RandomHorizontalFlip(p=1.0)(image, target)
            boxes = target['boxes'].as_subclass(torch.Tensor)
            labels = target['labels']
        transformed_h, transformed_w = image.shape[-2:]
        image = F.resize(image, [640, 640], antialias=True).as_subclass(torch.Tensor).float() / 255
        keep = ((boxes[:, 2:] - boxes[:, :2]) * boxes.new_tensor([640 / transformed_w, 640 / transformed_h]) >= 1).all(dim=1)
        boxes, labels = (boxes[keep], labels[keep])
        xy = (boxes[:, :2] + boxes[:, 2:]) / 2
        wh = boxes[:, 2:] - boxes[:, :2]
        normalized = torch.cat((xy, wh), dim=1) / boxes.new_tensor([transformed_w, transformed_h, transformed_w, transformed_h])
        return (image, dict(boxes=normalized, labels=labels, image_id=torch.tensor(info['id']), orig_size=torch.tensor([w, h])))

def collate(samples):
    images, targets = zip(*samples)
    return (torch.stack(images), list(targets))
