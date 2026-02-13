import os
import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.amp.grad_scaler import GradScaler
from torch.amp.autocast_mode import autocast
from tqdm import tqdm

import albumentations as A
from albumentations.pytorch import ToTensorV2
from torchmetrics.classification import BinaryJaccardIndex
from timm.utils.model_ema import ModelEmaV2
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

# Assuming your model is in src/models.py
from src.models import Unet_MobileNetV4 

# Constants
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_SIZE = 256
BATCH_SIZE = 32 # Adjusted for typical GPU memory
NUM_EPOCHS_FREEZED = 5
NUM_EPOCHS_TOTAL = 70
LR_HEAD = 1e-3
LR_FINETUNE = 1e-5
EMA_DECAY = 0.99
DATA_ROOT = 'processed_dataset' # Matches the output of the script above

def get_transforms(split="train"):
    if split == "train":
        return A.Compose([
            A.Resize(IMG_SIZE, IMG_SIZE),
            A.HorizontalFlip(p=0.5),
            A.Affine(scale=(0.8, 1.2), rotate=(-15, 15), translate_percent=(-0.1, 0.1), p=0.7),
            A.OneOf([
                A.GridDistortion(num_steps=5, distort_limit=0.3, p=1.0),
                A.ElasticTransform(alpha=1, sigma=50, p=1.0),
            ], p=0.3),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2()
        ])
    else:
        return A.Compose([
            A.Resize(IMG_SIZE, IMG_SIZE),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2()
        ])

class TextSegmentationDataset(Dataset):
    def __init__(self, root_dir, split='train', transform=None):
        self.img_dir = os.path.join(root_dir, split, 'images')
        self.mask_dir = os.path.join(root_dir, split, 'masks')
        # Filter to ensure we only list images
        self.image_names = sorted([f for f in os.listdir(self.img_dir) if f.endswith('.jpg')])
        self.transform = transform

    def __len__(self):
        return len(self.image_names)

    def __getitem__(self, idx):
        img_name = self.image_names[idx]
        img_path = os.path.join(self.img_dir, img_name)
        
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # The preprocessing script saves masks with same name as image but .png ext
        mask_path = os.path.join(self.mask_dir, os.path.splitext(img_name)[0] + ".png")
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        
        # IMPORTANT: Handle 0/1 mask values
        mask = mask.astype(np.float32)
        if mask.max() > 1: # If mask is 0-255, normalize to 0-1
            mask = mask / 255.0
        # If mask is already 0-1, we leave it as is.

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']

        if not isinstance(mask, torch.Tensor):
            mask = torch.from_numpy(mask).float()
        
        mask = mask.unsqueeze(0) # Add channel dimension [1, H, W]
        return image, mask, img_name

# --- Loss Classes (Keep as you provided) ---
class SoftDiceBCELoss(nn.Module):
    def __init__(self, dice_weight=1.0, bce_weight=1.0):
        super().__init__()
        self.dice_weight, self.bce_weight = dice_weight, bce_weight
        self.bce = nn.BCEWithLogitsLoss()

    def soft_dice_loss(self, logits, targets):
        smooth = 1e-6
        probs = torch.sigmoid(logits)
        probs, targets = probs.view(-1), targets.view(-1)
        intersection = torch.sum(probs * targets)
        cardinality = torch.sum(probs + targets)
        return 1 - (2. * intersection + smooth) / (cardinality + smooth)

    def forward(self, logits, targets):
        return (self.bce_weight * self.bce(logits, targets)) + (self.dice_weight * self.soft_dice_loss(logits, targets))

class CombinedDSLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.loss_fn = SoftDiceBCELoss()

    def forward(self, outputs, targets):
        if isinstance(outputs, (list, tuple)):
            main_out, *ds_outputs = outputs
            l_main = self.loss_fn(main_out, targets)
            l_ds = sum(self.loss_fn(out, targets) for out in ds_outputs) / len(ds_outputs)
            return l_main + 0.4 * l_ds
        return self.loss_fn(outputs, targets)

def train_model():
    train_ds = TextSegmentationDataset(DATA_ROOT, 'train', transform=get_transforms("train"))
    val_ds = TextSegmentationDataset(DATA_ROOT, 'test', transform=get_transforms("val"))

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

    model = Unet_MobileNetV4(num_classes=1).to(DEVICE)
    model.freeze_backbone()
    ema = ModelEmaV2(model, decay=EMA_DECAY)

    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=LR_HEAD, weight_decay=0.05)
    iters_per_epoch = len(train_loader)
    scheduler = CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS_FREEZED * iters_per_epoch)

    criterion = CombinedDSLoss()
    scaler = GradScaler("cuda")
    metric_ema = BinaryJaccardIndex().to(DEVICE)
    best_miou_ema = 0.0

    for epoch in range(NUM_EPOCHS_TOTAL):
        if epoch == NUM_EPOCHS_FREEZED:
            print(f"\n🔥 Phase 2: Unfreezing Backbone...")
            model.unfreeze_backbone()
            optimizer = torch.optim.AdamW(model.parameters(), lr=LR_FINETUNE, weight_decay=0.05)
            warmup_iters = iters_per_epoch * 2
            total_iters_p2 = (NUM_EPOCHS_TOTAL - NUM_EPOCHS_FREEZED) * iters_per_epoch
            warmup_sched = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_iters)
            cosine_sched = CosineAnnealingLR(optimizer, T_max=total_iters_p2 - warmup_iters)
            scheduler = SequentialLR(optimizer, [warmup_sched, cosine_sched], milestones=[warmup_iters])

        model.train()
        epoch_loss = 0
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS_TOTAL}")

        for imgs, masks, _ in loop:
            imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
            optimizer.zero_grad()
            with autocast(device_type="cuda"):
                outputs = model(imgs)
                loss = criterion(outputs, masks)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            
            ema.update(model)
            scheduler.step()
            epoch_loss += loss.item()
            loop.set_postfix(loss=f"{loss.item():.4f}")

        # Validation
        metric_ema.reset()
        ema.module.eval()
        with torch.no_grad():
            for imgs, masks, _ in val_loader:
                imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
                with autocast(device_type="cuda"):
                    out_ema = ema.module(imgs)
                    if isinstance(out_ema, (list, tuple)): out_ema = out_ema[0]
                    preds_ema = (out_ema > 0).float()
                    metric_ema.update(preds_ema, (masks > 0.5).long())

        miou_ema = metric_ema.compute().item()
        print(f"📊 Epoch {epoch+1} | Loss: {epoch_loss/len(train_loader):.4f} | EMA mIoU: {miou_ema:.4f}")

        if miou_ema > best_miou_ema:
            best_miou_ema = miou_ema
            torch.save({'model_state_dict': model.state_dict(), 'ema_state_dict': ema.module.state_dict()}, 
                       "best_text_model.pth")
            print(f"💾 Saved Best Model (mIoU: {miou_ema:.4f})")

if __name__ == "__main__":
    train_model()