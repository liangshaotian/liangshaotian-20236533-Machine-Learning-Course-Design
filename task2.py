import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
import pandas as pd
import numpy as np
from PIL import Image
import cv2
from tqdm import tqdm
import warnings
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
import random

warnings.filterwarnings('ignore')


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


set_seed(42)

# ==================== 配置 ====================
TRAIN_DIR = r"C:\Users\lenovo\Desktop\机器学习课程设计\任务二\dataset-for-task2\dataset-for-task2\train"
TEST_DIR = r"C:\Users\lenovo\Desktop\机器学习课程设计\任务二\dataset-for-task2\dataset-for-task2\test"
OUTPUT_CSV = "submission-for-task2.csv"

CATEGORIES = ['Black-grass', 'Common wheat', 'Loose Silky-bent', 'Scentless Mayweed', 'Sugar beet']
CATEGORY_TO_IDX = {cat: idx for idx, cat in enumerate(CATEGORIES)}
IDX_TO_CATEGORY = {idx: cat for idx, cat in enumerate(CATEGORIES)}

BATCH_SIZE = 32
NUM_EPOCHS = 40
LEARNING_RATE = 5e-4
IMG_SIZE = 384
NUM_WORKERS = 0
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

USE_MODELS = ['efficientnet_b4', 'resnet101']
NUM_FOLDS = 3


# ==================== 背景去除函数 ====================
def remove_background(image):
    """
    去除图像背景，保留植物主体
    """
    # 转为numpy数组
    img_array = np.array(image)

    # 转HSV色彩空间（更适合植物分割）
    hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV)

    # 定义绿色范围（植物通常是绿色）
    # 扩大范围以包含各种植物颜色
    lower_green1 = np.array([25, 20, 20])
    upper_green1 = np.array([90, 255, 255])

    lower_green2 = np.array([35, 30, 30])
    upper_green2 = np.array([85, 255, 255])

    # 创建掩码
    mask1 = cv2.inRange(hsv, lower_green1, upper_green1)
    mask2 = cv2.inRange(hsv, lower_green2, upper_green2)
    mask = cv2.bitwise_or(mask1, mask2)

    # 形态学操作去噪
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

    # 如果掩码太小，说明分割失败，返回原图
    if np.sum(mask > 0) < 100:
        return image

    # 找到植物的边界框
    coords = cv2.findNonZero(mask)
    if coords is None:
        return image

    x, y, w, h = cv2.boundingRect(coords)

    # 添加一些边距
    margin = 20
    x = max(0, x - margin)
    y = max(0, y - margin)
    w = min(img_array.shape[1] - x, w + 2 * margin)
    h = min(img_array.shape[0] - y, h + 2 * margin)

    # 裁剪到植物区域
    cropped = img_array[y:y + h, x:x + w]

    # 应用掩码（将背景变黑）
    mask_cropped = mask[y:y + h, x:x + w]
    mask_3channel = cv2.merge([mask_cropped, mask_cropped, mask_cropped])
    result = cv2.bitwise_and(cropped, mask_3channel)

    # 转回PIL
    return Image.fromarray(result)


def remove_background_v2(image):
    """
    备选方案：使用GrabCut算法
    """
    img_array = np.array(image)

    # 创建mask
    mask = np.zeros(img_array.shape[:2], np.uint8)

    # 定义前景和背景模型
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    # 定义一个矩形（假设植物在中间）
    height, width = img_array.shape[:2]
    rect = (int(width * 0.1), int(height * 0.1), int(width * 0.8), int(height * 0.8))

    try:
        # 应用GrabCut
        cv2.grabCut(img_array, mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)

        # 创建二值掩码
        mask2 = np.where((mask == 2) | (mask == 0), 0, 1).astype('uint8')

        # 应用掩码
        result = img_array * mask2[:, :, np.newaxis]

        # 如果分割太少，返回原图
        if np.sum(mask2) < 100:
            return image

        # 裁剪到内容区域
        coords = cv2.findNonZero(mask2)
        if coords is not None:
            x, y, w, h = cv2.boundingRect(coords)
            margin = 10
            x = max(0, x - margin)
            y = max(0, y - margin)
            w = min(width - x, w + 2 * margin)
            h = min(height - y, h + 2 * margin)
            result = result[y:y + h, x:x + w]

        return Image.fromarray(result)
    except:
        return image


# ==================== 数据集（带背景去除）====================
class PlantDataset(Dataset):
    def __init__(self, image_paths, labels=None, transform=None, remove_bg=True):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        self.remove_bg = remove_bg

        # 验证图片
        self.valid_indices = []
        for idx, img_path in enumerate(image_paths):
            try:
                with Image.open(img_path) as img:
                    img.verify()
                self.valid_indices.append(idx)
            except:
                pass

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, idx):
        real_idx = self.valid_indices[idx]
        img_path = self.image_paths[real_idx]

        try:
            image = Image.open(img_path).convert('RGB')

            # 去除背景
            if self.remove_bg:
                image = remove_background(image)
                # 如果结果太小，尝试备选方案
                if min(image.size) < 50:
                    image = Image.open(img_path).convert('RGB')
                    image = remove_background_v2(image)
        except:
            image = Image.new('RGB', (IMG_SIZE, IMG_SIZE))

        if self.transform:
            image = self.transform(image)

        if self.labels is not None:
            return image, torch.tensor(self.labels[real_idx], dtype=torch.long)
        return image


# ==================== 数据增强 ====================
def get_train_transform():
    return transforms.Compose([
        transforms.Resize((IMG_SIZE + 64, IMG_SIZE + 64)),
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.75, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(180),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
        transforms.RandomAffine(degrees=45, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.ToTensor(),
        transforms.RandomErasing(p=0.2),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])


def get_val_transform():
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])


# ==================== 数据加载 ====================
def load_train_data():
    print(f"\n{'=' * 60}\n加载训练数据\n{'=' * 60}")
    image_paths, labels = [], []

    for category in CATEGORIES:
        category_path = os.path.join(TRAIN_DIR, category)
        if not os.path.exists(category_path):
            continue

        images = [f for f in os.listdir(category_path) if f.lower().endswith('.png')]
        print(f"{category}: {len(images)} 张")

        for img_name in images:
            image_paths.append(os.path.join(category_path, img_name))
            labels.append(CATEGORY_TO_IDX[category])

    print(f"\n总计: {len(image_paths)} 张")
    return np.array(image_paths), np.array(labels, dtype=np.int64)


def load_test_data():
    print(f"\n{'=' * 60}\n加载测试数据\n{'=' * 60}")
    test_images = sorted([f for f in os.listdir(TEST_DIR) if f.lower().endswith('.png')])
    image_paths = [os.path.join(TEST_DIR, img) for img in test_images]
    print(f"总计: {len(image_paths)} 张")
    return image_paths, test_images


# ==================== 模型定义 ====================
class PlantClassifier(nn.Module):
    def __init__(self, model_name, num_classes=5):
        super().__init__()

        if model_name == 'efficientnet_b4':
            base = models.efficientnet_b4(weights=models.EfficientNet_B4_Weights.IMAGENET1K_V1)
            in_features = base.classifier[1].in_features
            self.backbone = nn.Sequential(*list(base.children())[:-1])

        elif model_name == 'resnet101':
            base = models.resnet101(weights=models.ResNet101_Weights.IMAGENET1K_V1)
            in_features = base.fc.in_features
            self.backbone = nn.Sequential(*list(base.children())[:-1])

        # 注意力
        self.attention = nn.Sequential(
            nn.Linear(in_features, in_features // 4),
            nn.ReLU(),
            nn.Linear(in_features // 4, in_features),
            nn.Sigmoid()
        )

        # 分类器
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        features = self.backbone(x).flatten(1)
        features = features * self.attention(features)
        return self.classifier(features)


# ==================== 损失函数 ====================
class FocalLoss(nn.Module):
    def __init__(self, alpha=1, gamma=2):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        ce_loss = nn.CrossEntropyLoss(reduction='none')(inputs, targets)
        pt = torch.exp(-ce_loss)
        return (self.alpha * (1 - pt) ** self.gamma * ce_loss).mean()


# ==================== Mixup ====================
def mixup_data(x, y, alpha=0.2):
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)
    mixed_x = lam * x + (1 - lam) * x[index]
    return mixed_x, y, y[index], lam


# ==================== 训练函数 ====================
def train_one_epoch(model, dataloader, criterion, optimizer, device, scaler):
    model.train()
    running_loss = 0.0
    correct = total = 0

    pbar = tqdm(dataloader, desc='Training')
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()

        if np.random.rand() < 0.3:
            mixed_images, y_a, y_b, lam = mixup_data(images, labels)
            with torch.cuda.amp.autocast():
                outputs = model(mixed_images)
                loss = lam * criterion(outputs, y_a) + (1 - lam) * criterion(outputs, y_b)
        else:
            with torch.cuda.amp.autocast():
                outputs = model(images)
                loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()
        correct += outputs.argmax(1).eq(labels).sum().item()
        total += labels.size(0)

        pbar.set_postfix({'loss': f'{running_loss / (pbar.n + 1):.4f}', 'acc': f'{100. * correct / total:.2f}%'})

    return running_loss / len(dataloader), correct / total


def validate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc='Validation'):
            images, labels = images.to(device), labels.to(device)

            with torch.cuda.amp.autocast():
                outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item()
            all_preds.extend(outputs.argmax(1).cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    pred_categories = [IDX_TO_CATEGORY[p] for p in all_preds]
    true_categories = [IDX_TO_CATEGORY[l] for l in all_labels]

    f1 = f1_score(true_categories, pred_categories, average='macro')
    acc = np.mean(np.array(all_preds) == np.array(all_labels))

    return running_loss / len(dataloader), acc, f1


# ==================== 训练模型 ====================
def train_model(model_name, train_paths, train_labels, val_paths, val_labels):
    print(f"\n{'=' * 60}\n{model_name}\n{'=' * 60}")

    train_dataset = PlantDataset(train_paths, train_labels, get_train_transform(), remove_bg=True)
    val_dataset = PlantDataset(val_paths, val_labels, get_val_transform(), remove_bg=True)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=NUM_WORKERS, pin_memory=True)

    model = PlantClassifier(model_name, len(CATEGORIES)).to(DEVICE)
    criterion = FocalLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS, eta_min=1e-6)
    scaler = torch.cuda.amp.GradScaler()

    best_f1 = 0.0
    best_state = None
    patience = 0

    for epoch in range(NUM_EPOCHS):
        print(f"\nEpoch {epoch + 1}/{NUM_EPOCHS} | LR: {optimizer.param_groups[0]['lr']:.6f}")

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE, scaler)
        val_loss, val_acc, val_f1 = validate(model, val_loader, criterion, DEVICE)

        print(f"Train: Loss={train_loss:.4f} Acc={train_acc:.4f}")
        print(f"Val:   Loss={val_loss:.4f} Acc={val_acc:.4f} F1={val_f1:.4f}")

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = model.state_dict().copy()
            patience = 0
            print(f"✓ Best F1: {best_f1:.4f}")
        else:
            patience += 1

        if patience >= 8:
            print("早停")
            break

        scheduler.step()

    if best_state:
        model.load_state_dict(best_state)

    return model, best_f1


# ==================== 集成训练 ====================
def train_ensemble():
    print(f"\n{'=' * 60}\n集成训练（背景去除版）\n{'=' * 60}")

    train_paths, train_labels = load_train_data()
    skf = StratifiedKFold(n_splits=NUM_FOLDS, shuffle=True, random_state=42)

    all_models, all_weights = [], []

    for model_name in USE_MODELS:
        fold_models, fold_scores = [], []

        for fold, (train_idx, val_idx) in enumerate(skf.split(train_paths, train_labels), 1):
            print(f"\n{model_name} - Fold {fold}/{NUM_FOLDS}")

            model, val_f1 = train_model(
                model_name,
                train_paths[train_idx], train_labels[train_idx],
                train_paths[val_idx], train_labels[val_idx]
            )

            fold_models.append(model)
            fold_scores.append(val_f1)

        avg_score = np.mean(fold_scores)
        print(f"\n{model_name} 平均F1: {avg_score:.4f}")

        all_models.extend(fold_models)
        all_weights.extend(fold_scores)

    all_weights = np.array(all_weights) ** 3
    all_weights = all_weights / all_weights.sum()

    return all_models, all_weights


# ==================== TTA预测 ====================
def predict_with_tta(models, weights, test_paths):
    print(f"\n{'=' * 60}\nTTA预测（背景去除）\n{'=' * 60}")

    for model in models:
        model.eval()

    tta_transforms = [
        get_val_transform(),
        transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomHorizontalFlip(p=1.0),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomVerticalFlip(p=1.0),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomRotation((90, 90)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    ]

    all_predictions = []

    with torch.no_grad():
        for img_path in tqdm(test_paths, desc="预测"):
            try:
                image = Image.open(img_path).convert('RGB')
                # 去除背景
                image = remove_background(image)
                if min(image.size) < 50:
                    image = Image.open(img_path).convert('RGB')
                    image = remove_background_v2(image)
            except:
                image = Image.new('RGB', (IMG_SIZE, IMG_SIZE))

            votes = np.zeros(len(CATEGORIES))

            for transform in tta_transforms:
                img_tensor = transform(image).unsqueeze(0).to(DEVICE)

                for model, weight in zip(models, weights):
                    with torch.cuda.amp.autocast():
                        output = model(img_tensor)
                    probs = torch.softmax(output, dim=1).cpu().numpy()[0]
                    votes += probs * weight

            all_predictions.append(IDX_TO_CATEGORY[int(np.argmax(votes))])

    return all_predictions


# ==================== 主函数 ====================
def main():
    print("=" * 60 + "\n植物分类 - 背景去除版\n" + "=" * 60)

    import time
    start_time = time.time()

    models, weights = train_ensemble()

    print("\n保存模型...")
    torch.save({
        'models': [m.state_dict() for m in models],
        'weights': weights
    }, 'models_bg_removed.pth')

    test_paths, test_names = load_test_data()
    predictions = predict_with_tta(models, weights, test_paths)

    results = pd.DataFrame({'ID': test_names, 'Category': predictions})
    results = results.sort_values('ID')
    results.to_csv(OUTPUT_CSV, index=False)

    elapsed = time.time() - start_time
    print(f"\n{'=' * 60}\n完成\n{'=' * 60}")
    print(f"总用时: {elapsed / 3600:.2f} 小时")
    print(f"文件: {OUTPUT_CSV}")
    print("\n分布:")
    print(results['Category'].value_counts())


if __name__ == "__main__":
    main()