import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.utils.data import random_split
from torch.cuda.amp import autocast, GradScaler
from PIL import Image, ImageEnhance, ImageFilter
from pathlib import Path
import matplotlib.pyplot as plt
import os
from torchvision import models
from torchvision.models import ResNet34_Weights
from tqdm import tqdm
import warnings
import random

warnings.filterwarnings('ignore')


# ==================== 配置类 ====================
class CFG:
    seed = 42
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 模型配置
    model_name = 'resnet34'
    num_classes = 6
    dropout_rate = 0.5

    # 训练配置
    batch_size = 128
    epochs = 50
    learning_rate = 0.001
    weight_decay = 0.0001
    val_split = 0.2

    # 学习率调度
    use_cosine_annealing = True
    T_0 = 10
    T_mult = 2
    eta_min = 1e-6

    # Label Smoothing
    label_smoothing = 0.12

    # Mixup
    use_mixup = True
    mixup_alpha = 0.4

    # CutMix (新增)
    use_cutmix = True
    cutmix_alpha = 1.0
    cutmix_prob = 0.5

    # TTA
    use_tta = True
    tta_times = 8

    # 早停
    patience = 15


# 设置随机种子
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


set_seed(CFG.seed)


# ==================== 增强版数据增强 ====================
class EnhancedAugment:
    """增强版数据增强 - 多种变换组合"""

    def __init__(self, p=0.7):
        self.p = p

    def __call__(self, img):
        if random.random() < self.p:
            # 1. 几何变换
            if random.random() < 0.5:
                angle = random.uniform(-20, 20)
                img = img.rotate(angle, fillcolor=128, resample=Image.BILINEAR)

            # 2. 颜色增强（组合使用）
            if random.random() < 0.7:
                enhancer = ImageEnhance.Contrast(img)
                img = enhancer.enhance(random.uniform(0.6, 1.4))

            if random.random() < 0.7:
                enhancer = ImageEnhance.Brightness(img)
                img = enhancer.enhance(random.uniform(0.6, 1.4))

            if random.random() < 0.5:
                enhancer = ImageEnhance.Sharpness(img)
                img = enhancer.enhance(random.uniform(0.4, 1.6))

            # 3. 添加高斯模糊
            if random.random() < 0.3:
                img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.1, 0.8)))

            # 4. 随机擦除
            if random.random() < 0.3:
                img_array = np.array(img)
                h, w = img_array.shape[:2]
                mask_h = random.randint(5, 12)
                mask_w = random.randint(5, 12)
                top = random.randint(0, max(0, h - mask_h))
                left = random.randint(0, max(0, w - mask_w))
                img_array[top:top + mask_h, left:left + mask_w] = 128
                img = Image.fromarray(img_array)

        return img


# ==================== 数据集类 ====================
class FERDataset(Dataset):
    def __init__(self, image_dir, mode='train', use_augment=False):
        self.image_dir = Path(image_dir)
        self.mode = mode
        self.use_augment = use_augment
        self.samples = []
        self.class_to_idx = {
            "Angry": 0, "Fear": 1, "Happy": 2,
            "Sad": 3, "Surprise": 4, "Neutral": 5
        }
        self.augment = EnhancedAugment(p=0.7) if use_augment else None
        self._load_data()

    def _load_data(self):
        if self.mode == "train":
            for emotion_name, label in self.class_to_idx.items():
                emotion_dir = self.image_dir / emotion_name
                if emotion_dir.exists():
                    for img_file in emotion_dir.glob("*"):
                        if img_file.suffix.lower() in ['.jpg', '.jpeg', '.png']:
                            self.samples.append((str(img_file), label))
        else:
            for img_file in self.image_dir.glob("*"):
                if img_file.suffix.lower() in ['.jpg', '.jpeg', '.png']:
                    self.samples.append((str(img_file), -1))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert('RGB')

        # 数据增强（训练时）
        if self.use_augment and self.augment:
            image = self.augment(image)

        # 调整大小并转为灰度
        image = image.resize((48, 48)).convert('L')

        # 随机水平翻转（训练时）
        if self.use_augment and random.random() < 0.5:
            image = image.transpose(Image.FLIP_LEFT_RIGHT)

        # 转换为numpy数组
        image_np = np.array(image, dtype=np.float32)

        # 归一化到[-1, 1]
        image_np = (image_np - 128) / 128

        # 添加通道维度 (1, 48, 48)
        image_tensor = torch.from_numpy(image_np).unsqueeze(0)

        if self.mode == 'test':
            return image_tensor, img_path
        else:
            return image_tensor, label


# ==================== 改进的模型 ====================
class ImprovedCNN(nn.Module):
    """使用ResNet34的改进版本"""

    def __init__(
            self,
            in_channels: int = 1,
            out_channels: int = 6,
            dropout_rate: float = 0.5,
            pretrained: bool = True
    ):
        super().__init__()

        # 使用ResNet34
        if pretrained:
            weights = ResNet34_Weights.IMAGENET1K_V1
        else:
            weights = None

        self.backbone = models.resnet34(weights=weights)

        # 修改第一层接受1通道输入
        original_conv1 = self.backbone.conv1
        self.backbone.conv1 = nn.Conv2d(
            in_channels,
            original_conv1.out_channels,
            kernel_size=original_conv1.kernel_size,
            stride=original_conv1.stride,
            padding=original_conv1.padding,
            bias=original_conv1.bias
        )

        # 初始化权重
        if pretrained:
            with torch.no_grad():
                self.backbone.conv1.weight = nn.Parameter(
                    original_conv1.weight.mean(dim=1, keepdim=True)
                )

        # 获取特征维度
        num_features = self.backbone.fc.in_features

        # 更深的分类头
        self.backbone.fc = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(num_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate * 0.8),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate * 0.6),
            nn.Linear(256, out_channels)
        )

    def forward(self, x):
        return self.backbone(x)


# ==================== Focal Loss (新增) ====================
class FocalLoss(nn.Module):
    """Focal Loss - 处理类别不平衡 + Label Smoothing"""

    def __init__(self, alpha=1, gamma=2, smoothing=0.1):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.smoothing = smoothing

    def forward(self, inputs, targets):
        # Focal Loss部分
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss

        # 结合Label Smoothing
        if self.smoothing > 0:
            n_class = inputs.size(1)
            one_hot = torch.zeros_like(inputs).scatter(1, targets.view(-1, 1), 1)
            one_hot = one_hot * (1 - self.smoothing) + (1 - one_hot) * self.smoothing / (n_class - 1)
            log_prb = F.log_softmax(inputs, dim=1)
            smooth_loss = -(one_hot * log_prb).sum(dim=1)

            # 组合两种损失
            focal_loss = 0.7 * focal_loss + 0.3 * smooth_loss

        return focal_loss.mean()


# ==================== Mixup ====================
def mixup_data(x, y, alpha=0.4):
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1

    batch_size = x.size()[0]
    index = torch.randperm(batch_size).to(x.device)

    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


# ==================== CutMix (新增) ====================
def cutmix_data(x, y, alpha=1.0):
    """CutMix数据增强 - 剪切并混合"""
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1

    batch_size = x.size()[0]
    index = torch.randperm(batch_size).to(x.device)

    # 生成随机box
    _, _, H, W = x.shape
    cut_rat = np.sqrt(1. - lam)
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)

    # 随机中心点
    cx = np.random.randint(W)
    cy = np.random.randint(H)

    # 计算box边界
    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)

    # 应用CutMix
    x[:, :, bby1:bby2, bbx1:bbx2] = x[index, :, bby1:bby2, bbx1:bbx2]

    # 调整lambda（根据实际剪切区域）
    lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (W * H))

    y_a, y_b = y, y[index]
    return x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    """混合损失函数"""
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


# ==================== 训练函数 ====================
def train_model(model, train_loader, val_loader, optimizer, criterion, scheduler,
                epochs, device):
    print(f"\n{'=' * 70}")
    print(f"开始训练，共{epochs}个epoch...")
    print(f"{'=' * 70}\n")

    scaler = GradScaler()
    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []

    best_val_acc = 0.0
    patience_counter = 0

    for epoch in range(epochs):
        print(f"\n{'─' * 70}")
        print(f"Epoch {epoch + 1}/{epochs}")
        print(f"{'─' * 70}")
        print(f"Learning Rate: {optimizer.param_groups[0]['lr']:.8f}")

        # 训练阶段
        model.train()
        total_loss = 0
        correct = 0
        total = 0

        train_pbar = tqdm(train_loader, desc='Training', ncols=100)
        for images, labels in train_pbar:
            images, labels = images.to(device), labels.to(device)

            # 随机选择CutMix或Mixup
            use_cutmix = CFG.use_cutmix and random.random() < CFG.cutmix_prob
            use_mixup = CFG.use_mixup and not use_cutmix and random.random() < 0.5

            optimizer.zero_grad()

            if use_cutmix:
                # 使用CutMix
                images, labels_a, labels_b, lam = cutmix_data(images, labels, CFG.cutmix_alpha)

                with autocast():
                    outputs = model(images)
                    loss = mixup_criterion(criterion, outputs, labels_a, labels_b, lam)

            elif use_mixup:
                # 使用Mixup
                images, labels_a, labels_b, lam = mixup_data(images, labels, CFG.mixup_alpha)

                with autocast():
                    outputs = model(images)
                    loss = mixup_criterion(criterion, outputs, labels_a, labels_b, lam)
            else:
                # 普通训练
                with autocast():
                    outputs = model(images)
                    loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)

            # 只在非混合时计算准确率
            if not (use_cutmix or use_mixup):
                correct += predicted.eq(labels).sum().item()

            train_pbar.set_postfix({
                'loss': f'{total_loss / (train_pbar.n + 1):.4f}',
                'acc': f'{100. * correct / total:.2f}%' if correct > 0 else 'N/A'
            })

        train_loss = total_loss / len(train_loader)
        train_acc = 100. * correct / total if correct > 0 else 0
        train_losses.append(train_loss)
        train_accs.append(train_acc)

        # 验证阶段
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        val_losses.append(val_loss)
        val_accs.append(val_acc)

        # 更新学习率
        scheduler.step()

        print(f"\n📊 Results:")
        print(f"   Train → Loss: {train_loss:.4f}, Acc: {train_acc:.2f}%")
        print(f"   Val   → Loss: {val_loss:.4f}, Acc: {val_acc:.2f}%")

        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            model_path = f"fer_ultimate_best_acc{val_acc:.2f}.pth"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'val_loss': val_loss,
            }, model_path)
            print(f"✅ 保存最佳模型！验证准确率: {best_val_acc:.2f}%")
        else:
            patience_counter += 1
            print(f"⏳ 未改进 ({patience_counter}/{CFG.patience})")

        # 早停
        if patience_counter >= CFG.patience:
            print(f"\n⚠️ 早停于 epoch {epoch + 1}")
            break

    # 绘制训练历史
    plot_training_history(train_losses, val_losses, train_accs, val_accs)

    return model_path, model, best_val_acc


# ==================== 验证函数 ====================
def validate(model, val_loader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        val_pbar = tqdm(val_loader, desc='Validation', ncols=100, leave=False)
        for images, labels in val_pbar:
            images, labels = images.to(device), labels.to(device)

            with autocast():
                outputs = model(images)
                loss = criterion(outputs, labels)

            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    val_loss = total_loss / len(val_loader)
    val_acc = 100. * correct / total

    return val_loss, val_acc


# ==================== 增强版TTA预测函数 ====================
def predict_with_enhanced_tta(model, test_loader, device, output_csv='submission.csv'):
    print(f"\n{'=' * 70}")
    print("🔮 开始预测测试集（使用增强版TTA，8种变换）...")
    print(f"{'=' * 70}\n")

    model.eval()
    all_predictions = []
    paths = []

    with torch.no_grad():
        test_pbar = tqdm(test_loader, desc='Predicting', ncols=100)
        for images, path in test_pbar:
            images = images.to(device)

            if CFG.use_tta:
                outputs_list = []

                # 1. 原图
                outputs_list.append(model(images))

                # 2. 水平翻转
                outputs_list.append(model(torch.flip(images, [3])))

                # 3-4. 多尺度（轻微缩放）
                for scale in [0.95, 1.05]:
                    scaled = F.interpolate(images, scale_factor=scale, mode='bilinear', align_corners=False)

                    if scale > 1.0:
                        # 中心裁剪
                        h, w = images.shape[2:]
                        sh, sw = scaled.shape[2:]
                        top = (sh - h) // 2
                        left = (sw - w) // 2
                        scaled = scaled[:, :, top:top + h, left:left + w]
                    else:
                        # 填充
                        h, w = images.shape[2:]
                        sh, sw = scaled.shape[2:]
                        pad_h = (h - sh) // 2
                        pad_w = (w - sw) // 2
                        scaled = F.pad(scaled, (pad_w, pad_w, pad_h, pad_h))

                    outputs_list.append(model(scaled))

                # 5-8. 添加轻微噪声
                for noise_level in [0.01, 0.02, 0.03]:
                    noisy = images + torch.randn_like(images) * noise_level
                    noisy = torch.clamp(noisy, -1, 1)
                    outputs_list.append(model(noisy))

                # 加权平均（原图和翻转权重更高）
                weights = [1.5, 1.5] + [1.0] * (len(outputs_list) - 2)
                weights = torch.tensor(weights).to(device)
                outputs = torch.stack(outputs_list)
                outputs = (outputs * weights.view(-1, 1, 1)).sum(dim=0) / weights.sum()
            else:
                outputs = model(images)

            all_predictions.append(outputs.cpu().numpy())

            if isinstance(path, (list, tuple)):
                paths.extend(path)
            else:
                paths.append(path)

    # 合并预测
    all_predictions = np.vstack(all_predictions)
    final_labels = np.argmax(all_predictions, axis=1)

    # 保存结果
    file_names = [Path(p).name for p in paths]
    results_df = pd.DataFrame({
        'ID': file_names,
        'Emotion': final_labels
    })

    results_df.to_csv(output_csv, index=False)

    print(f"\n✅ 预测结果已保存到: {output_csv}")
    print(f"\n前10个预测结果:")
    print(results_df.head(10).to_string(index=False))

    # 统计预测分布
    print(f"\n{'=' * 70}")
    print("📊 预测分布:")
    print(f"{'=' * 70}")

    emotion_map = {0: "Angry", 1: "Fear", 2: "Happy", 3: "Sad", 4: "Surprise", 5: "Neutral"}
    for label_id in sorted(emotion_map.keys()):
        count = (results_df['Emotion'] == label_id).sum()
        pct = 100 * count / len(results_df)
        max_count = results_df['Emotion'].value_counts().max()
        bar_length = int(30 * count / max_count) if max_count > 0 else 0
        bar = '█' * bar_length
        print(f"  {emotion_map[label_id]:8s}: {count:5d} ({pct:5.2f}%) {bar}")
    print(f"{'=' * 70}\n")


# ==================== 绘制训练历史 ====================
def plot_training_history(train_losses, val_losses, train_accs, val_accs):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    epochs = range(1, len(train_losses) + 1)

    # Loss曲线
    ax1.plot(epochs, train_losses, 'b-', marker='o', label='Train Loss', linewidth=2, markersize=3)
    ax1.plot(epochs, val_losses, 'r-', marker='s', label='Val Loss', linewidth=2, markersize=3)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Loss Curve', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)

    # Accuracy曲线
    ax2.plot(epochs, train_accs, 'b-', marker='o', label='Train Accuracy', linewidth=2, markersize=3)
    ax2.plot(epochs, val_accs, 'r-', marker='s', label='Val Accuracy', linewidth=2, markersize=3)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy (%)', fontsize=12)
    ax2.set_title('Accuracy Curve', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('training_history_ultimate.jpg', dpi=150, bbox_inches='tight')
    print(f"\n✅ 训练曲线已保存为 training_history_ultimate.jpg")
    plt.show()


# ==================== 主函数 ====================
def main():
    device = CFG.device
    print(f"\n{'=' * 70}")
    print("🚀 终极版 - ResNet34 + Enhanced Aug + CutMix + Focal Loss + 8×TTA")
    print(f"{'=' * 70}")
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1024 ** 3:.1f} GB")
    print(f"{'=' * 70}\n")

    # 数据路径
    current_dir = os.path.dirname(os.path.abspath(__file__))
    possible_paths = [
        os.path.join(current_dir, 'fer_data'),
        current_dir,
        r'C:\Users\lenovo\Desktop\机器学习课程设计\任务三\fer_data',
    ]

    ROOT_DIR = None
    for path in possible_paths:
        if os.path.exists(os.path.join(path, 'train')):
            ROOT_DIR = path
            break

    if ROOT_DIR is None:
        print("❌ 错误: 找不到数据目录！")
        return

    print(f"✅ 找到数据路径: {ROOT_DIR}\n")

    train_path = os.path.join(ROOT_DIR, "train")
    test_path = os.path.join(ROOT_DIR, "test")

    # 加载数据集
    print("📂 加载数据集...")
    train_dataset = FERDataset(train_path, "train", use_augment=True)
    test_dataset = FERDataset(test_path, "test", use_augment=False)

    print(f"   训练集大小: {len(train_dataset)}")
    print(f"   测试集大小: {len(test_dataset)}")

    # 划分训练集和验证集
    train_size = int(len(train_dataset) * (1 - CFG.val_split))
    val_size = len(train_dataset) - train_size

    train_subset, val_subset = random_split(
        train_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(CFG.seed)
    )

    # DataLoader
    train_loader = DataLoader(
        train_subset,
        batch_size=CFG.batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        drop_last=True
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=CFG.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=CFG.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )

    print(f"\n📦 数据集划分:")
    print(f"   训练集: {len(train_subset)} 样本")
    print(f"   验证集: {len(val_subset)} 样本")
    print(f"   测试集: {len(test_dataset)} 样本")

    # 创建模型
    print(f"\n🔥 初始化模型...")
    model = ImprovedCNN(
        pretrained=True,
        dropout_rate=CFG.dropout_rate
    ).to(device)
    print("   模型初始化完成")

    # 损失函数和优化器 (使用Focal Loss)
    criterion = FocalLoss(alpha=1, gamma=2, smoothing=CFG.label_smoothing)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=CFG.learning_rate,
        weight_decay=CFG.weight_decay
    )

    # 学习率调度器
    if CFG.use_cosine_annealing:
        scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer,
            T_0=CFG.T_0,
            T_mult=CFG.T_mult,
            eta_min=CFG.eta_min
        )
    else:
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

    # 训练模型
    model_path, model, best_acc = train_model(
        model,
        train_loader,
        val_loader,
        optimizer,
        criterion,
        scheduler,
        epochs=CFG.epochs,
        device=device
    )

    # 加载最佳模型
    print(f"\n📥 加载最佳模型...")
    checkpoint = torch.load(model_path, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"   最佳模型epoch: {checkpoint['epoch'] + 1}")
    print(f"   验证准确率: {checkpoint['val_acc']:.2f}%")
    print(f"   验证损失: {checkpoint['val_loss']:.4f}")

    # 测试模型（使用增强版TTA）
    predict_with_enhanced_tta(model, test_loader, device, output_csv='submission.csv')

    print(f"\n{'='*70}")
    print("🎉 全部完成！")
    print(f"   最佳验证准确率: {best_acc:.2f}%")
    print(f"   策略组合:")
    print(f"      ✓ Enhanced Aug (旋转+颜色+模糊+擦除)")
    print(f"      ✓ CutMix + Mixup (双重混合)")
    print(f"      ✓ Focal Loss (类别不平衡处理)")
    print(f"      ✓ 8× TTA (加权平均)")
    print(f"{'='*70}\n")


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️ 训练被用户中断")
    except Exception as e:
        print(f"\n❌ 发生错误: {e}")
        import traceback
        traceback.print_exc()