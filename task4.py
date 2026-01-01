import os
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import matplotlib.pyplot as plt
from matplotlib import rcParams
import warnings

warnings.filterwarnings('ignore')

# 设置matplotlib支持中文（可选）
rcParams['font.family'] = 'Arial'
rcParams['font.size'] = 10

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


# ==================== 可视化类 ====================

class TrainingVisualizer:
    """训练过程可视化"""

    def __init__(self):
        self.train_losses = []
        self.val_losses = []
        self.learning_rates = []
        self.epochs = []
        self.best_epoch = None
        self.best_val_loss = float('inf')

    def update(self, epoch, train_loss, val_loss, lr, is_best=False):
        """更新训练记录"""
        self.epochs.append(epoch)
        self.train_losses.append(train_loss)
        self.val_losses.append(val_loss)
        self.learning_rates.append(lr)

        if is_best:
            self.best_epoch = epoch
            self.best_val_loss = val_loss

    def plot(self, save_path='training_visualization.png'):
        """绘制训练曲线"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Training Process Visualization', fontsize=16, fontweight='bold')

        # 1. 训练/验证损失曲线
        ax1 = axes[0, 0]
        ax1.plot(self.epochs, self.train_losses, label='Training Loss',
                 color='#2E86AB', linewidth=2, marker='o', markersize=3)
        ax1.plot(self.epochs, self.val_losses, label='Validation Loss',
                 color='#A23B72', linewidth=2, marker='s', markersize=3)

        if self.best_epoch is not None:
            ax1.axvline(x=self.best_epoch, color='green', linestyle='--',
                        linewidth=1.5, alpha=0.7, label=f'Best Epoch ({self.best_epoch})')
            ax1.scatter(self.best_epoch, self.best_val_loss,
                        color='red', s=100, zorder=5, marker='*',
                        edgecolors='black', linewidths=1.5)

        ax1.set_xlabel('Epoch', fontweight='bold')
        ax1.set_ylabel('Loss (MSE)', fontweight='bold')
        ax1.set_title('(A) Training and Validation Loss', fontweight='bold', loc='left')
        ax1.legend(loc='upper right')
        ax1.grid(True, alpha=0.3, linestyle='--')

        # 2. 过拟合程度（Loss Gap）
        ax2 = axes[0, 1]
        loss_gap = np.array(self.val_losses) - np.array(self.train_losses)
        ax2.plot(self.epochs, loss_gap, color='#F18F01', linewidth=2, marker='D', markersize=3)
        ax2.axhline(y=0, color='gray', linestyle=':', linewidth=1)
        ax2.fill_between(self.epochs, 0, loss_gap, alpha=0.3, color='#F18F01')

        ax2.set_xlabel('Epoch', fontweight='bold')
        ax2.set_ylabel('Loss Gap (Val - Train)', fontweight='bold')
        ax2.set_title('(B) Overfitting Indicator', fontweight='bold', loc='left')
        ax2.grid(True, alpha=0.3, linestyle='--')

        # 添加说明文本
        avg_gap = np.mean(loss_gap[-10:]) if len(loss_gap) >= 10 else np.mean(loss_gap)
        ax2.text(0.05, 0.95, f'Avg Gap (last 10): {avg_gap:.6f}',
                 transform=ax2.transAxes, fontsize=9, verticalalignment='top',
                 bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.5))

        # 3. 学习率调度
        ax3 = axes[1, 0]
        ax3.plot(self.epochs, self.learning_rates, color='#06A77D',
                 linewidth=2, marker='v', markersize=4)
        ax3.set_xlabel('Epoch', fontweight='bold')
        ax3.set_ylabel('Learning Rate', fontweight='bold')
        ax3.set_title('(C) Learning Rate Schedule', fontweight='bold', loc='left')
        ax3.set_yscale('log')
        ax3.grid(True, alpha=0.3, linestyle='--')

        # 标注学习率变化点
        lr_array = np.array(self.learning_rates)
        lr_changes = np.where(np.diff(lr_array) != 0)[0]
        for change_idx in lr_changes:
            ax3.axvline(x=self.epochs[change_idx + 1], color='red',
                        linestyle='--', linewidth=1, alpha=0.5)

        # 4. 验证损失改进趋势
        ax4 = axes[1, 1]

        # 计算滑动平均
        window_size = min(5, len(self.val_losses))
        if len(self.val_losses) >= window_size:
            val_ma = np.convolve(self.val_losses, np.ones(window_size) / window_size, mode='valid')
            ma_epochs = self.epochs[window_size - 1:]
            ax4.plot(ma_epochs, val_ma, label=f'{window_size}-Epoch Moving Average',
                     color='#C73E1D', linewidth=2.5)

        ax4.plot(self.epochs, self.val_losses, label='Validation Loss',
                 color='#A23B72', linewidth=1, alpha=0.5, linestyle=':')

        if self.best_epoch is not None:
            ax4.axhline(y=self.best_val_loss, color='green', linestyle='--',
                        linewidth=1.5, alpha=0.7, label=f'Best Val Loss: {self.best_val_loss:.6f}')

        ax4.set_xlabel('Epoch', fontweight='bold')
        ax4.set_ylabel('Validation Loss', fontweight='bold')
        ax4.set_title('(D) Validation Loss Smoothing', fontweight='bold', loc='left')
        ax4.legend(loc='upper right')
        ax4.grid(True, alpha=0.3, linestyle='--')

        # 添加训练总结
        summary_text = f"""Training Summary:
Best Epoch: {self.best_epoch}
Best Val Loss: {self.best_val_loss:.6f}
Final Train Loss: {self.train_losses[-1]:.6f}
Final Val Loss: {self.val_losses[-1]:.6f}
Total Epochs: {len(self.epochs)}"""

        fig.text(0.02, 0.02, summary_text, fontsize=10, verticalalignment='bottom',
                 bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8),
                 family='monospace')

        plt.tight_layout(rect=[0, 0.05, 1, 0.96])

        # 保存图片
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\n✓ Training visualization saved: {save_path}")

        # 显示图片
        plt.show()

        return fig


# ==================== 1. 生成高斯热图 ====================

def generate_gaussian_heatmap(center_x, center_y, img_size, sigma=10):
    """生成高斯热图作为训练目标"""
    h, w = img_size
    x = np.arange(0, w, 1, float)
    y = np.arange(0, h, 1, float)[:, np.newaxis]

    # 高斯分布
    heatmap = np.exp(-((x - center_x) ** 2 + (y - center_y) ** 2) / (2 * sigma ** 2))

    return heatmap


# ==================== 2. 数据集（热图版本）====================

class FoveaHeatmapDataset(Dataset):
    def __init__(self, image_dir, labels_df=None, transform=None, is_test=False,
                 img_size=(512, 512), heatmap_size=(128, 128)):
        self.image_dir = image_dir
        self.labels_df = labels_df
        self.transform = transform
        self.is_test = is_test
        self.img_size = img_size
        self.heatmap_size = heatmap_size

        if is_test:
            self.image_ids = list(range(81, 101))
        else:
            self.image_ids = labels_df['data'].values

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        img_id = int(self.image_ids[idx])
        img_path = os.path.join(self.image_dir, f'{img_id:04d}.jpg')

        # 读取图片
        image = Image.open(img_path).convert('RGB')
        orig_width, orig_height = image.size

        # Resize到固定大小
        image = image.resize(self.img_size, Image.BILINEAR)

        if self.transform:
            image = self.transform(image)

        if self.is_test:
            return image, img_id, (orig_width, orig_height)
        else:
            # 获取标签
            label_row = self.labels_df[self.labels_df['data'] == img_id]
            fovea_x = float(label_row['Fovea_X'].values[0])
            fovea_y = float(label_row['Fovea_Y'].values[0])

            # 归一化到热图尺寸
            fovea_x_norm = fovea_x / orig_width * self.heatmap_size[0]
            fovea_y_norm = fovea_y / orig_height * self.heatmap_size[1]

            # 生成热图
            heatmap = generate_gaussian_heatmap(
                fovea_x_norm, fovea_y_norm, self.heatmap_size, sigma=3
            )
            heatmap = torch.from_numpy(heatmap).float().unsqueeze(0)

            return image, heatmap


# ==================== 3. 简化的U-Net模型（输出128x128）====================

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class UNetFoveaDetector(nn.Module):
    """U-Net用于生成中心凹位置的热图（输出128x128）"""

    def __init__(self, in_channels=3, out_channels=1):
        super().__init__()

        # Encoder (512 -> 256 -> 128 -> 64 -> 32)
        self.enc1 = DoubleConv(in_channels, 64)
        self.pool1 = nn.MaxPool2d(2)

        self.enc2 = DoubleConv(64, 128)
        self.pool2 = nn.MaxPool2d(2)

        self.enc3 = DoubleConv(128, 256)
        self.pool3 = nn.MaxPool2d(2)

        self.enc4 = DoubleConv(256, 512)
        self.pool4 = nn.MaxPool2d(2)

        # Bottleneck (32x32)
        self.bottleneck = DoubleConv(512, 1024)

        # Decoder (32 -> 64 -> 128)
        self.up4 = nn.ConvTranspose2d(1024, 512, 2, stride=2)
        self.dec4 = DoubleConv(1024, 512)

        self.up3 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec3 = DoubleConv(512, 256)

        # Output layer
        self.out_conv = nn.Conv2d(256, out_channels, 1)

    def forward(self, x):
        # Encoder
        enc1 = self.enc1(x)
        enc2 = self.enc2(self.pool1(enc1))
        enc3 = self.enc3(self.pool2(enc2))
        enc4 = self.enc4(self.pool3(enc3))

        # Bottleneck
        bottleneck = self.bottleneck(self.pool4(enc4))

        # Decoder
        dec4 = self.up4(bottleneck)
        dec4 = torch.cat([dec4, enc4], dim=1)
        dec4 = self.dec4(dec4)

        dec3 = self.up3(dec4)
        dec3 = torch.cat([dec3, enc3], dim=1)
        dec3 = self.dec3(dec3)

        # Output (128x128)
        out = self.out_conv(dec3)

        return out


# ==================== 4. 训练函数（增强版）====================

def train_model(model, train_loader, val_loader, num_epochs=150):
    """训练模型（带可视化）"""

    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10
    )

    # ⭐ 创建可视化器
    visualizer = TrainingVisualizer()

    best_val_loss = float('inf')
    patience_counter = 0
    patience = 25

    print(f"\n{'=' * 70}")
    print(f"{'Epoch':<8} {'Train Loss':<15} {'Val Loss':<15} {'LR':<12} {'Status':<15}")
    print(f"{'=' * 70}")

    for epoch in range(num_epochs):
        # 训练
        model.train()
        train_loss = 0.0

        for images, heatmaps in train_loader:
            images = images.to(device)
            heatmaps = heatmaps.to(device)

            optimizer.zero_grad()
            outputs = model(images)

            assert outputs.shape == heatmaps.shape, \
                f"Shape mismatch: output {outputs.shape} vs heatmap {heatmaps.shape}"

            loss = criterion(outputs, heatmaps)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            train_loss += loss.item() * images.size(0)

        train_loss /= len(train_loader.dataset)

        # 验证
        model.eval()
        val_loss = 0.0

        with torch.no_grad():
            for images, heatmaps in val_loader:
                images = images.to(device)
                heatmaps = heatmaps.to(device)
                outputs = model(images)
                loss = criterion(outputs, heatmaps)
                val_loss += loss.item() * images.size(0)

        val_loss /= len(val_loader.dataset)

        # 更新学习率
        old_lr = optimizer.param_groups[0]['lr']
        scheduler.step(val_loss)
        new_lr = optimizer.param_groups[0]['lr']

        if old_lr != new_lr:
            print(f"\n*** Learning rate reduced: {old_lr:.6f} -> {new_lr:.6f} ***\n")

        current_lr = optimizer.param_groups[0]['lr']

        # 判断是否为最佳模型
        is_best = False
        status = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), 'best_unet_fovea.pth')
            status = "✓ SAVED"
            is_best = True
        else:
            patience_counter += 1
            status = f"({patience_counter}/{patience})"

        # ⭐ 更新可视化数据
        visualizer.update(epoch + 1, train_loss, val_loss, current_lr, is_best)

        print(f"{epoch + 1:<8} {train_loss:<15.6f} {val_loss:<15.6f} {current_lr:<12.7f} {status:<15}")

        if patience_counter >= patience:
            print(f"\n{'=' * 70}")
            print(f"Early stopping at epoch {epoch + 1}")
            print(f"{'=' * 70}")
            break

    print(f"\n{'=' * 70}")
    print(f"Best Validation Loss: {best_val_loss:.6f}")
    print(f"{'=' * 70}\n")

    # ⭐ 训练结束后自动弹出可视化
    print("\n[Generating training visualization...]")
    visualizer.plot(save_path='training_visualization.png')

    return best_val_loss


# ==================== 5. 预测函数 ====================

def predict_from_heatmap(heatmap):
    """从热图中提取坐标（取最大值位置）"""
    heatmap = heatmap.cpu().numpy()
    max_idx = np.argmax(heatmap)
    h, w = heatmap.shape
    y = max_idx // w
    x = max_idx % w
    return x, y


# ==================== 6. 主函数 ====================

def main():
    print("=" * 70)
    print(" " * 15 + "U-Net Heatmap Regression for Fovea Detection")
    print("=" * 70 + "\n")

    base_path = r'C:\Users\lenovo\Desktop\机器学习课程设计\任务四\detection'

    print("[1/5] Loading data...")
    train_labels = pd.read_csv(os.path.join(base_path, 'fovea_localization_train_GT.csv'))
    train_img_dir = os.path.join(base_path, 'train')
    test_img_dir = os.path.join(base_path, 'test')

    print(f"   Total training samples: {len(train_labels)}\n")

    print("[2/5] Preparing datasets...")

    # 数据增强
    train_transform = transforms.Compose([
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    train_df, val_df = train_test_split(train_labels, test_size=0.2, random_state=42)

    train_dataset = FoveaHeatmapDataset(
        train_img_dir, train_df, transform=train_transform,
        img_size=(512, 512), heatmap_size=(128, 128)
    )
    val_dataset = FoveaHeatmapDataset(
        train_img_dir, val_df, transform=test_transform,
        img_size=(512, 512), heatmap_size=(128, 128)
    )

    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, num_workers=0)

    print(f"   Training: {len(train_dataset)} | Validation: {len(val_dataset)}\n")

    print("[3/5] Building U-Net model...")
    model = UNetFoveaDetector(in_channels=3, out_channels=1).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   Total parameters: {total_params:,}")
    print(f"   Trainable parameters: {trainable_params:,}")
    print(f"   Output size: 128x128 heatmap\n")

    print("[4/5] Training...")
    train_model(model, train_loader, val_loader, num_epochs=150)

    print("[5/5] Predicting test set...")
    model.load_state_dict(torch.load('best_unet_fovea.pth'))
    model.eval()

    test_dataset = FoveaHeatmapDataset(
        test_img_dir, transform=test_transform, is_test=True,
        img_size=(512, 512), heatmap_size=(128, 128)
    )
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=0)

    predictions = []

    print(f"\n{'Image ID':<12} {'Predicted X':<15} {'Predicted Y':<15}")
    print("-" * 42)

    with torch.no_grad():
        for images, img_ids, orig_sizes in test_loader:
            images = images.to(device)
            outputs = model(images)

            heatmap = outputs[0, 0]
            x_pred, y_pred = predict_from_heatmap(heatmap)

            # 反归一化到原图尺寸
            orig_w, orig_h = orig_sizes
            orig_w = orig_w.item()
            orig_h = orig_h.item()

            pred_x = x_pred / 128 * orig_w
            pred_y = y_pred / 128 * orig_h

            # 边界检查
            pred_x = max(0, min(pred_x, orig_w))
            pred_y = max(0, min(pred_y, orig_h))

            img_id = img_ids.item()
            predictions.append([f'{img_id}_Fovea_X', pred_x])
            predictions.append([f'{img_id}_Fovea_Y', pred_y])

            print(f"{img_id:<12} {pred_x:<15.2f} {pred_y:<15.2f}")

    submission_df = pd.DataFrame(predictions, columns=['ImageID', 'value'])
    submission_path = os.path.join(base_path, 'submission_unet_heatmap.csv')
    submission_df.to_csv(submission_path, index=False)

    print("\n" + "=" * 70)
    print(f"✓ Submission saved: {submission_path}")
    print(f"✓ Model saved: best_unet_fovea.pth")
    print(f"✓ Visualization saved: training_visualization.png")
    print("=" * 70 + "\n")
    print("🎉 Done! Training visualization will pop up now!")


if __name__ == '__main__':
    main()