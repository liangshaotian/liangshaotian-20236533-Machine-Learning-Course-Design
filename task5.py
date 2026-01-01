import os
import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
import segmentation_models_pytorch as smp
from tqdm import tqdm
import warnings

warnings.filterwarnings('ignore')


# ==================== 配置参数 ====================
class Config:
    # 路径配置
    TRAIN_IMG_DIR = './train/image/'
    TRAIN_MASK_DIR = './train/label/'
    TEST_IMG_DIR = './test/image/'
    OUTPUT_DIR = './predictions/'

    # 训练配置
    IMG_SIZE = 512
    BATCH_SIZE = 2
    EPOCHS = 150
    LEARNING_RATE = 1e-4
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    NUM_WORKERS = 0

    # 模型配置
    ENCODER = 'efficientnet-b4'
    ENCODER_WEIGHTS = 'imagenet'

    # 数据增强配置
    AUG_PROB = 0.8


config = Config()
os.makedirs(config.OUTPUT_DIR, exist_ok=True)


# ==================== 数据增强策略 - 完全不变 ====================
def get_training_augmentation():
    """强力数据增强以应对小数据集"""
    return A.Compose([
        # 几何变换
        A.RandomRotate90(p=0.5),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.ShiftScaleRotate(
            shift_limit=0.1,
            scale_limit=0.2,
            rotate_limit=45,
            p=0.7
        ),
        A.ElasticTransform(
            alpha=120,
            sigma=120 * 0.05,
            alpha_affine=120 * 0.03,
            p=0.3
        ),
        A.GridDistortion(p=0.3),
        A.OpticalDistortion(distort_limit=0.3, shift_limit=0.3, p=0.3),

        # 颜色增强
        A.OneOf([
            A.CLAHE(clip_limit=4.0, p=1.0),
            A.Equalize(p=1.0),
        ], p=0.5),

        A.RandomBrightnessContrast(
            brightness_limit=0.3,
            contrast_limit=0.3,
            p=0.7
        ),
        A.HueSaturationValue(
            hue_shift_limit=20,
            sat_shift_limit=30,
            val_shift_limit=20,
            p=0.5
        ),
        A.RGBShift(r_shift_limit=25, g_shift_limit=25, b_shift_limit=25, p=0.5),

        # 噪声和模糊
        A.OneOf([
            A.GaussNoise(var_limit=(10.0, 50.0), p=1.0),
            A.GaussianBlur(blur_limit=(3, 7), p=1.0),
            A.MedianBlur(blur_limit=5, p=1.0),
        ], p=0.3),

        # 归一化
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
        ToTensorV2(),
    ])


def get_validation_augmentation():
    """验证集增强（仅归一化）"""
    return A.Compose([
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
        ToTensorV2(),
    ])


def get_test_augmentation():
    """测试时增强（TTA）"""
    return A.Compose([
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
        ToTensorV2(),
    ])


# ==================== 数据集类 - 完全不变 ====================
class VesselDataset(Dataset):
    def __init__(self, image_paths, mask_paths=None, transform=None, is_test=False):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.transform = transform
        self.is_test = is_test

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        # 读取图像
        img_path = self.image_paths[idx]
        image = cv2.imread(img_path)
        if image is None:
            raise ValueError(f"无法读取图像: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # 调整大小
        image = cv2.resize(image, (config.IMG_SIZE, config.IMG_SIZE))

        if self.is_test:
            if self.transform:
                augmented = self.transform(image=image)
                image = augmented['image']
            return image, os.path.basename(img_path)

        # 读取mask
        mask_path = self.mask_paths[idx]
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(f"无法读取mask: {mask_path}")
        mask = cv2.resize(mask, (config.IMG_SIZE, config.IMG_SIZE))
        mask = (mask > 127).astype(np.float32)  # 二值化

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']

        # 修复：检查mask是否已经是Tensor
        if not isinstance(mask, torch.Tensor):
            mask = torch.from_numpy(mask).unsqueeze(0)
        else:
            # 如果已经是Tensor，确保维度正确
            if mask.dim() == 2:
                mask = mask.unsqueeze(0)

        return image, mask


# ==================== 损失函数 - 保持Focal Loss ====================
class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        pred = torch.sigmoid(pred)
        pred = pred.view(-1)
        target = target.view(-1)

        intersection = (pred * target).sum()
        dice = (2. * intersection + self.smooth) / (pred.sum() + target.sum() + self.smooth)

        return 1 - dice


class FocalLoss(nn.Module):
    """Focal Loss - 让模型更关注难分类的像素（血管）"""

    def __init__(self, alpha=0.25, gamma=2.0):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, pred, target):
        bce_loss = nn.functional.binary_cross_entropy_with_logits(pred, target, reduction='none')
        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss
        return focal_loss.mean()


class CombinedLoss(nn.Module):
    def __init__(self):
        super(CombinedLoss, self).__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()
        self.focal = FocalLoss()

    def forward(self, pred, target):
        return 0.5 * self.bce(pred, target) + \
               1.0 * self.dice(pred, target) + \
               1.0 * self.focal(pred, target)


# ==================== 训练函数 - 完全不变 ====================
def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0

    pbar = tqdm(loader, desc='Training')
    for images, masks in pbar:
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, masks)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        pbar.set_postfix({'loss': loss.item()})

    return total_loss / len(loader)


def validate_epoch(model, loader, criterion, device):
    model.eval()
    total_loss = 0

    with torch.no_grad():
        for images, masks in tqdm(loader, desc='Validation'):
            images = images.to(device)
            masks = masks.to(device)

            outputs = model(images)
            loss = criterion(outputs, masks)

            total_loss += loss.item()

    return total_loss / len(loader)


# ==================== 获取配对的图像和mask - 完全不变 ====================
def get_paired_data(img_dir, mask_dir):
    """获取配对的图像和mask文件"""
    img_files = sorted([f for f in os.listdir(img_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])

    paired_images = []
    paired_masks = []

    print(f"\n检查图像目录: {img_dir}")
    print(f"检查mask目录: {mask_dir}")

    for img_file in img_files:
        img_path = os.path.join(img_dir, img_file)
        base_name = os.path.splitext(img_file)[0]

        possible_mask_names = [
            f"{base_name}.png",
            f"{base_name}.jpg",
            f"{base_name}.jpeg",
            f"{base_name}_mask.png",
            f"{base_name}_label.png",
            f"{base_name}_gt.png",
        ]

        mask_path = None
        for mask_name in possible_mask_names:
            temp_path = os.path.join(mask_dir, mask_name)
            if os.path.exists(temp_path):
                mask_path = temp_path
                break

        if mask_path is None:
            print(f"⚠ 警告: 找不到图像 {img_file} 对应的mask")
            continue

        paired_images.append(img_path)
        paired_masks.append(mask_path)

    return paired_images, paired_masks


# ==================== 主训练流程 - 完全不变 ====================
def train_model():
    train_images, train_masks = get_paired_data(config.TRAIN_IMG_DIR, config.TRAIN_MASK_DIR)

    print(f"\n✓ 找到 {len(train_images)} 对配对的训练图像和mask")

    if len(train_images) == 0:
        raise ValueError("❌ 没有找到任何配对的训练数据！")

    print("\n前5对数据:")
    for i in range(min(5, len(train_images))):
        print(f"  {i + 1}. 图像: {os.path.basename(train_images[i])} -> Mask: {os.path.basename(train_masks[i])}")

    n_splits = min(5, len(train_images))
    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    models = []

    for fold, (train_idx, val_idx) in enumerate(kfold.split(train_images)):
        print(f"\n{'=' * 50}")
        print(f"Fold {fold + 1}/{n_splits}")
        print(f"{'=' * 50}")

        train_imgs = [train_images[i] for i in train_idx]
        train_msks = [train_masks[i] for i in train_idx]
        val_imgs = [train_images[i] for i in val_idx]
        val_msks = [train_masks[i] for i in val_idx]

        print(f"训练集: {len(train_imgs)} 张, 验证集: {len(val_imgs)} 张")

        train_dataset = VesselDataset(
            train_imgs, train_msks,
            transform=get_training_augmentation()
        )
        val_dataset = VesselDataset(
            val_imgs, val_msks,
            transform=get_validation_augmentation()
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=config.BATCH_SIZE,
            shuffle=True,
            num_workers=config.NUM_WORKERS,
            pin_memory=True if config.DEVICE.type == 'cuda' else False
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=config.BATCH_SIZE,
            shuffle=False,
            num_workers=config.NUM_WORKERS,
            pin_memory=True if config.DEVICE.type == 'cuda' else False
        )

        print("正在加载预训练模型...")
        model = smp.UnetPlusPlus(
            encoder_name=config.ENCODER,
            encoder_weights=config.ENCODER_WEIGHTS,
            in_channels=3,
            classes=1,
            activation=None,
        )
        model = model.to(config.DEVICE)
        print("✓ 模型加载完成")

        optimizer = optim.AdamW(model.parameters(), lr=config.LEARNING_RATE)
        scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=10, T_mult=2
        )
        criterion = CombinedLoss()

        best_val_loss = float('inf')
        patience = 20
        patience_counter = 0

        for epoch in range(config.EPOCHS):
            print(f"\nEpoch {epoch + 1}/{config.EPOCHS}")

            train_loss = train_epoch(model, train_loader, optimizer, criterion, config.DEVICE)
            val_loss = validate_epoch(model, val_loader, criterion, config.DEVICE)
            scheduler.step()

            print(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(), f'best_model_fold{fold}.pth')
                patience_counter = 0
                print(f"✓ 保存最佳模型 (Val Loss: {val_loss:.4f})")
            else:
                patience_counter += 1

            if patience_counter >= patience:
                print(f"早停于 epoch {epoch + 1}")
                break

        model.load_state_dict(torch.load(f'best_model_fold{fold}.pth'))
        models.append(model)

    return models


# ==================== 测试时增强(TTA) - 保持6种变换 ====================
def predict_with_tta(model, image, device):
    """使用测试时增强进行预测"""
    model.eval()
    predictions = []

    with torch.no_grad():
        # 原始图像
        pred = torch.sigmoid(model(image.to(device)))
        predictions.append(pred.cpu().numpy())

        # 水平翻转
        image_flip = torch.flip(image, [3])
        pred = torch.sigmoid(model(image_flip.to(device)))
        pred = torch.flip(pred, [3])
        predictions.append(pred.cpu().numpy())

        # 垂直翻转
        image_flip = torch.flip(image, [2])
        pred = torch.sigmoid(model(image_flip.to(device)))
        pred = torch.flip(pred, [2])
        predictions.append(pred.cpu().numpy())

        # 旋转90度
        image_rot = torch.rot90(image, 1, [2, 3])
        pred = torch.sigmoid(model(image_rot.to(device)))
        pred = torch.rot90(pred, -1, [2, 3])
        predictions.append(pred.cpu().numpy())

        # 旋转180度
        image_rot = torch.rot90(image, 2, [2, 3])
        pred = torch.sigmoid(model(image_rot.to(device)))
        pred = torch.rot90(pred, -2, [2, 3])
        predictions.append(pred.cpu().numpy())

        # 旋转270度
        image_rot = torch.rot90(image, 3, [2, 3])
        pred = torch.sigmoid(model(image_rot.to(device)))
        pred = torch.rot90(pred, -3, [2, 3])
        predictions.append(pred.cpu().numpy())

    return np.mean(predictions, axis=0)


# ==================== 预测函数 - 【只改阈值：0.46→0.45】 ====================
def predict_test(models):
    """使用模型集成进行预测"""
    test_images = sorted([os.path.join(config.TEST_IMG_DIR, f)
                          for f in os.listdir(config.TEST_IMG_DIR)
                          if f.lower().endswith(('.jpg', '.jpeg', '.png'))])

    print(f"\n找到 {len(test_images)} 张测试图像")

    if len(test_images) == 0:
        raise ValueError("❌ 没有找到任何测试图像！")

    test_dataset = VesselDataset(
        test_images,
        transform=get_test_augmentation(),
        is_test=True
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=config.NUM_WORKERS
    )

    all_predictions = {}

    for model_idx, model in enumerate(models):
        print(f"\n使用模型 {model_idx + 1}/{len(models)} 进行预测...")
        model.eval()

        for images, filenames in tqdm(test_loader):
            filename = filenames[0]

            # 使用TTA进行预测
            pred = predict_with_tta(model, images, config.DEVICE)
            pred = pred[0, 0]  # [H, W]

            if filename not in all_predictions:
                all_predictions[filename] = []
            all_predictions[filename].append(pred)

    # 集成所有模型的预测
    print("\n集成预测结果...")
    final_predictions = {}
    for filename, preds in all_predictions.items():
        # 平均所有模型的预测
        avg_pred = np.mean(preds, axis=0)

        # 【改动】阈值从0.46降低到0.45
        threshold = 0.45

        binary_pred = (avg_pred > threshold).astype(np.uint8) * 255
        final_predictions[filename] = binary_pred

    return final_predictions


# ==================== RLE编码 - 完全不变 ====================
def rle_encode(mask):
    """将mask编码为RLE格式"""
    mask = (mask > 127).astype(np.uint8)
    pixels = mask.flatten()
    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return ' '.join(str(x) for x in runs)


def save_predictions_to_csv(predictions, output_file='submission.csv'):
    """保存预测结果为CSV"""
    results = []

    for filename, mask in sorted(predictions.items()):
        rle = rle_encode(mask)
        img_id = os.path.splitext(filename)[0]
        results.append({
            'Id': img_id,
            'Predicted': rle
        })

    df = pd.DataFrame(results)
    df.to_csv(output_file, index=False)
    print(f"\n✓ 预测结果已保存到 {output_file}")
    print(f"  共 {len(df)} 条记录")


# ==================== 主函数 ====================
if __name__ == '__main__':
    print("=" * 60)
    print("眼底图像血管分割 - 阈值优化版 (threshold=0.45)")
    print("=" * 60)
    print(f"设备: {config.DEVICE}")
    print(f"图像大小: {config.IMG_SIZE}x{config.IMG_SIZE}")
    print(f"批次大小: {config.BATCH_SIZE}")
    print(f"训练轮数: {config.EPOCHS}")
    print(f"二值化阈值: 0.45 (从0.46降低)")

    # 训练模型
    print("\n" + "=" * 60)
    print("开始训练...")
    print("=" * 60)
    models = train_model()

    # 预测测试集
    print("\n" + "=" * 60)
    print("开始预测测试集...")
    print("=" * 60)
    predictions = predict_test(models)

    # 保存结果
    save_predictions_to_csv(predictions)

    print("\n" + "=" * 60)
    print("✓ 全部完成！")
    print("=" * 60)