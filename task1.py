import os
import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import f1_score
import joblib
from tqdm import tqdm
from PIL import Image
import warnings
import gc

warnings.filterwarnings('ignore')

# ==================== 配置 ====================
TRAIN_DIR = r"C:\Users\lenovo\Desktop\机器学习课程设计\任务一\dataset-for-task1\dataset-for-task1\train"
TEST_DIR = r"C:\Users\lenovo\Desktop\机器学习课程设计\任务一\dataset-for-task1\dataset-for-task1\test"
OUTPUT_CSV = "submission-for-task1.csv"

CATEGORIES = ['Black-grass', 'Common wheat', 'Loose Silky-bent', 'Scentless Mayweed', 'Sugar beet']

USE_GPU = True
GPU_ID = 0
USE_ADVANCED_AUGMENTATION = True  # 激进数据增强
USE_PSEUDO_LABELING = True  # 伪标签
PSEUDO_CONFIDENCE = 0.92  # 伪标签置信度阈值
USE_TTA = True  # 测试时增强


# ==================== 图像读取 ====================
def read_image_safe(img_path):
    """安全读取图片"""
    try:
        pil_img = Image.open(img_path).convert('RGB')
        img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        return img
    except:
        try:
            img = np.fromfile(img_path, dtype=np.uint8)
            img = cv2.imdecode(img, cv2.IMREAD_COLOR)
            return img
        except:
            return None


# ==================== 增强的特征提取器 ====================
class EnhancedFeatureExtractor:
    """增强的特征提取器"""

    def __init__(self, img_size=(128, 128)):
        self.img_size = img_size
        self.expected_feature_dim = None

    def extract_color_features(self, img):
        """增强的颜色特征"""
        features = []

        # 1. RGB直方图
        for i in range(3):
            hist = cv2.calcHist([img], [i], None, [64], [0, 256])
            features.extend(hist.flatten())

        # 2. HSV直方图
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        hist_h = cv2.calcHist([hsv], [0], None, [60], [0, 180])
        hist_s = cv2.calcHist([hsv], [1], None, [64], [0, 256])
        hist_v = cv2.calcHist([hsv], [2], None, [64], [0, 256])
        features.extend(hist_h.flatten())
        features.extend(hist_s.flatten())
        features.extend(hist_v.flatten())

        # 3. LAB直方图
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        for i in range(3):
            hist = cv2.calcHist([lab], [i], None, [48], [0, 256])
            features.extend(hist.flatten())

        # 4. YCrCb直方图
        ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        for i in range(3):
            hist = cv2.calcHist([ycrcb], [i], None, [32], [0, 256])
            features.extend(hist.flatten())

        # 5. 颜色统计特征
        for color_space in [img, hsv, lab, ycrcb]:
            for channel in cv2.split(color_space):
                features.extend([
                    np.mean(channel),
                    np.std(channel),
                    np.median(channel),
                    np.percentile(channel, 10),
                    np.percentile(channel, 25),
                    np.percentile(channel, 75),
                    np.percentile(channel, 90),
                    np.max(channel) - np.min(channel)
                ])

        # 6. 颜色比率特征
        b, g, r = cv2.split(img)
        features.extend([
            np.mean(r) / (np.mean(g) + 1),
            np.mean(g) / (np.mean(b) + 1),
            np.mean(r) / (np.mean(b) + 1),
            np.std(r) / (np.std(g) + 1),
            np.std(g) / (np.std(b) + 1)
        ])

        return np.array(features, dtype=np.float32)

    def extract_texture_features(self, img):
        """增强的纹理特征"""
        features = []
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # 1. 多尺度HOG
        for size in [(64, 64), (128, 128)]:
            try:
                hog = cv2.HOGDescriptor(
                    _winSize=size, _blockSize=(16, 16),
                    _blockStride=(8, 8), _cellSize=(8, 8), _nbins=9
                )
                h = hog.compute(cv2.resize(gray, size))
                features.extend(h.flatten()[::12])
            except:
                features.extend([0] * 30)

        # 2. 多半径LBP
        for radius in [1, 2, 3]:
            lbp = self.compute_lbp(gray, radius)
            hist, _ = np.histogram(lbp.ravel(), bins=32, range=(0, 256))
            features.extend(hist)

        # 3. Gabor滤波器
        for theta in np.linspace(0, np.pi, 8, endpoint=False):
            for frequency in [0.05, 0.1, 0.2]:
                kernel = cv2.getGaborKernel((21, 21), 4.0, theta, 10.0 / frequency, 0.5, 0)
                filtered = cv2.filter2D(gray, cv2.CV_32F, kernel)
                features.extend([
                    np.mean(filtered),
                    np.std(filtered),
                    np.mean(np.abs(filtered))
                ])

        # 4. GLCM特征
        glcm_features = self.compute_glcm_multi_direction(gray)
        features.extend(glcm_features)

        # 5. 灰度统计
        features.extend([
            np.mean(gray), np.std(gray), np.median(gray),
            np.var(gray), np.percentile(gray, 25), np.percentile(gray, 75),
            np.min(gray), np.max(gray), np.ptp(gray)
        ])

        # 6. 多尺度梯度
        for ksize in [3, 5, 7]:
            sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=ksize)
            sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=ksize)
            gradient = np.sqrt(sobelx ** 2 + sobely ** 2)
            features.extend([
                np.mean(gradient), np.std(gradient),
                np.max(gradient), np.median(gradient)
            ])

        # 7. 拉普拉斯
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        features.extend([np.mean(np.abs(laplacian)), np.std(laplacian), np.var(laplacian)])

        # 8. 熵
        hist, _ = np.histogram(gray.ravel(), bins=256, range=(0, 256))
        hist = hist / (hist.sum() + 1e-6)
        entropy = -np.sum(hist * np.log2(hist + 1e-6))
        features.append(entropy)

        return np.array(features, dtype=np.float32)

    def compute_lbp(self, gray, radius=1):
        """LBP特征"""
        rows, cols = gray.shape
        lbp = np.zeros((rows - 2 * radius, cols - 2 * radius), dtype=np.uint8)

        for i in range(radius, rows - radius):
            for j in range(radius, cols - radius):
                center = gray[i, j]
                code = 0
                code |= (gray[i - radius, j - radius] >= center) << 7
                code |= (gray[i - radius, j] >= center) << 6
                code |= (gray[i - radius, j + radius] >= center) << 5
                code |= (gray[i, j + radius] >= center) << 4
                code |= (gray[i + radius, j + radius] >= center) << 3
                code |= (gray[i + radius, j] >= center) << 2
                code |= (gray[i + radius, j - radius] >= center) << 1
                code |= (gray[i, j - radius] >= center) << 0
                lbp[i - radius, j - radius] = code

        return lbp

    def compute_glcm_multi_direction(self, gray):
        """多方向GLCM特征"""
        features = []
        gray_scaled = (gray // 32).astype(np.uint8)

        for dx, dy in [(1, 0), (1, 1), (0, 1), (-1, 1)]:
            glcm = np.zeros((8, 8), dtype=np.float32)

            for i in range(1, gray_scaled.shape[0] - 1):
                for j in range(1, gray_scaled.shape[1] - 1):
                    ni, nj = i + dy, j + dx
                    if 0 <= ni < gray_scaled.shape[0] and 0 <= nj < gray_scaled.shape[1]:
                        glcm[gray_scaled[i, j], gray_scaled[ni, nj]] += 1

            glcm = glcm / (glcm.sum() + 1e-6)

            contrast = 0
            homogeneity = 0
            energy = 0
            correlation = 0

            for i in range(8):
                for j in range(8):
                    contrast += (i - j) ** 2 * glcm[i, j]
                    homogeneity += glcm[i, j] / (1 + abs(i - j))
                    energy += glcm[i, j] ** 2
                    correlation += i * j * glcm[i, j]

            features.extend([contrast, homogeneity, energy, correlation])

        return features

    def extract_shape_features(self, img):
        """增强的形状特征"""
        features = []
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # 1. 多阈值边缘检测
        for low, high in [(30, 100), (50, 150), (70, 200)]:
            edges = cv2.Canny(gray, low, high)
            features.append(np.sum(edges > 0) / edges.size)

        # 2. 自适应阈值
        thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY, 11, 2)

        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        NUM_CONTOURS = 3
        FEATURES_PER_CONTOUR = 17

        contour_features = []

        if len(contours) > 0:
            contours_sorted = sorted(contours, key=cv2.contourArea, reverse=True)[:NUM_CONTOURS]

            for idx in range(NUM_CONTOURS):
                if idx < len(contours_sorted):
                    contour = contours_sorted[idx]
                    area = cv2.contourArea(contour)
                    perimeter = cv2.arcLength(contour, True)

                    if area > 10 and perimeter > 0:
                        current_features = []

                        current_features.append(area / (gray.shape[0] * gray.shape[1]))
                        current_features.append(perimeter / (2 * (gray.shape[0] + gray.shape[1])))

                        circularity = 4 * np.pi * area / (perimeter ** 2)
                        current_features.append(circularity)

                        hull = cv2.convexHull(contour)
                        hull_area = cv2.contourArea(hull)
                        if hull_area > 0:
                            solidity = area / hull_area
                            convexity = cv2.arcLength(hull, True) / perimeter
                            current_features.extend([solidity, convexity])
                        else:
                            current_features.extend([0, 0])

                        x, y, w, h = cv2.boundingRect(contour)
                        aspect_ratio = w / h if h > 0 else 0
                        extent = area / (w * h) if (w * h) > 0 else 0
                        current_features.extend([aspect_ratio, extent])

                        (cx, cy), radius = cv2.minEnclosingCircle(contour)
                        circle_area = np.pi * radius * radius
                        circle_ratio = area / circle_area if circle_area > 0 else 0
                        current_features.append(circle_ratio)

                        moments = cv2.moments(contour)
                        if moments['m00'] != 0:
                            hu = cv2.HuMoments(moments)
                            current_features.extend(np.log(np.abs(hu.flatten()) + 1e-10))
                        else:
                            current_features.extend([0] * 7)

                        if len(current_features) < FEATURES_PER_CONTOUR:
                            current_features.extend([0] * (FEATURES_PER_CONTOUR - len(current_features)))
                        elif len(current_features) > FEATURES_PER_CONTOUR:
                            current_features = current_features[:FEATURES_PER_CONTOUR]

                        contour_features.extend(current_features)
                    else:
                        contour_features.extend([0] * FEATURES_PER_CONTOUR)
                else:
                    contour_features.extend([0] * FEATURES_PER_CONTOUR)
        else:
            contour_features.extend([0] * (NUM_CONTOURS * FEATURES_PER_CONTOUR))

        features.extend(contour_features)

        return np.array(features, dtype=np.float32)

    def extract_all_features(self, img):
        """提取所有特征"""
        img_resized = cv2.resize(img, self.img_size)
        color = self.extract_color_features(img_resized)
        texture = self.extract_texture_features(img_resized)
        shape = self.extract_shape_features(img_resized)

        all_features = np.concatenate([color, texture, shape])

        if self.expected_feature_dim is None:
            self.expected_feature_dim = len(all_features)

        if len(all_features) != self.expected_feature_dim:
            if len(all_features) < self.expected_feature_dim:
                all_features = np.pad(all_features, (0, self.expected_feature_dim - len(all_features)))
            else:
                all_features = all_features[:self.expected_feature_dim]

        return all_features


# ==================== 激进数据增强 ====================
def apply_advanced_augmentation(img):
    """应用激进数据增强"""
    augmented = []

    # 1. 原图
    augmented.append(img)

    # 2. 翻转
    augmented.append(cv2.flip(img, 1))  # 水平
    augmented.append(cv2.flip(img, 0))  # 垂直

    # 3. 旋转
    augmented.append(cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE))
    augmented.append(cv2.rotate(img, cv2.ROTATE_180))
    augmented.append(cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE))

    # 4. 亮度调整
    bright = cv2.convertScaleAbs(img, alpha=1.15, beta=8)
    dark = cv2.convertScaleAbs(img, alpha=0.85, beta=-8)
    augmented.append(bright)
    augmented.append(dark)

    return augmented


# ==================== 数据加载 ====================
def load_data_single_thread(data_dir, is_train=True, use_augmentation=False):
    """单线程加载数据"""
    print(f"\n{'=' * 60}")
    print(f"加载{'训练' if is_train else '测试'}数据")
    if use_augmentation and is_train:
        print("数据增强: 激进模式 (8种变换)")
    print(f"{'=' * 60}")

    extractor = EnhancedFeatureExtractor()
    X, y = [], []

    if is_train:
        for category in CATEGORIES:
            category_path = os.path.join(data_dir, category)
            if not os.path.exists(category_path):
                continue

            images = [f for f in os.listdir(category_path) if f.lower().endswith('.png')]
            print(f"\n处理类别: {category} ({len(images)} 张)")

            for img_name in tqdm(images, desc=category):
                img_path = os.path.join(category_path, img_name)
                img = read_image_safe(img_path)

                if img is None:
                    continue

                try:
                    if use_augmentation:
                        augmented_images = apply_advanced_augmentation(img)
                        for aug_img in augmented_images:
                            features = extractor.extract_all_features(aug_img)
                            X.append(features)
                            y.append(category)
                    else:
                        features = extractor.extract_all_features(img)
                        X.append(features)
                        y.append(category)

                except Exception as e:
                    continue

                if len(X) % 200 == 0:
                    gc.collect()
    else:
        images = [f for f in os.listdir(data_dir) if f.lower().endswith('.png')]
        img_names = []

        print(f"总计: {len(images)} 张图片")

        for img_name in tqdm(images, desc="提取特征"):
            img_path = os.path.join(data_dir, img_name)
            img = read_image_safe(img_path)

            if img is None:
                continue

            try:
                features = extractor.extract_all_features(img)
                X.append(features)
                img_names.append(img_name)
            except Exception as e:
                continue

        y = img_names

    X = np.array(X, dtype=np.float32)
    y = np.array(y)

    print(f"\n成功: {len(X)} 个样本")
    print(f"特征形状: {X.shape}")

    return X, y


# ==================== 模型训练 ====================
def train_advanced_ensemble(X, y):
    """训练高级集成模型"""
    print(f"\n{'=' * 60}")
    print("训练高级集成模型")
    print(f"{'=' * 60}")
    print(f"特征维度: {X.shape[1]}")
    print(f"样本数量: {X.shape[0]}")

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    print("\n类别分布:")
    unique, counts = np.unique(y, return_counts=True)
    for cat, count in zip(unique, counts):
        print(f"  {cat}: {count}")

    print("\n特征标准化...")
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X)

    device = f'cuda:{GPU_ID}' if USE_GPU else 'cpu'
    tree_method = 'hist'

    models = [
        # Random Forest - 4个变体
        ('RandomForest_1', RandomForestClassifier(
            n_estimators=400, max_depth=45, min_samples_split=2,
            min_samples_leaf=1, max_features='sqrt', random_state=42,
            n_jobs=-1, class_weight='balanced'
        ), False),

        ('RandomForest_2', RandomForestClassifier(
            n_estimators=400, max_depth=40, min_samples_split=3,
            min_samples_leaf=1, max_features='log2', random_state=43,
            n_jobs=-1, class_weight='balanced'
        ), False),

        ('RandomForest_3', RandomForestClassifier(
            n_estimators=450, max_depth=42, min_samples_split=2,
            min_samples_leaf=1, max_features='sqrt', random_state=44,
            n_jobs=-1, class_weight='balanced'
        ), False),

        # Extra Trees - 4个变体
        ('ExtraTrees_1', ExtraTreesClassifier(
            n_estimators=400, max_depth=45, min_samples_split=2,
            min_samples_leaf=1, max_features='sqrt', random_state=42,
            n_jobs=-1, class_weight='balanced'
        ), False),

        ('ExtraTrees_2', ExtraTreesClassifier(
            n_estimators=400, max_depth=40, min_samples_split=3,
            min_samples_leaf=1, max_features='log2', random_state=43,
            n_jobs=-1, class_weight='balanced'
        ), False),

        ('ExtraTrees_3', ExtraTreesClassifier(
            n_estimators=450, max_depth=42, min_samples_split=2,
            min_samples_leaf=1, max_features='sqrt', random_state=44,
            n_jobs=-1, class_weight='balanced'
        ), False),

        # XGBoost - 5个变体
        ('XGBoost_1', XGBClassifier(
            n_estimators=600, max_depth=10, learning_rate=0.03,
            subsample=0.85, colsample_bytree=0.85,
            reg_alpha=0.01, reg_lambda=0.1,
            tree_method=tree_method, device=device,
            random_state=42, eval_metric='mlogloss'
        ), True),

        ('XGBoost_2', XGBClassifier(
            n_estimators=600, max_depth=12, learning_rate=0.02,
            subsample=0.9, colsample_bytree=0.9,
            reg_alpha=0.05, reg_lambda=0.5,
            tree_method=tree_method, device=device,
            random_state=43, eval_metric='mlogloss'
        ), True),

        ('XGBoost_3', XGBClassifier(
            n_estimators=500, max_depth=8, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            reg_alpha=0.1, reg_lambda=1.0,
            tree_method=tree_method, device=device,
            random_state=44, eval_metric='mlogloss'
        ), True),

        ('XGBoost_4', XGBClassifier(
            n_estimators=700, max_depth=11, learning_rate=0.025,
            subsample=0.88, colsample_bytree=0.88,
            reg_alpha=0.03, reg_lambda=0.3,
            tree_method=tree_method, device=device,
            random_state=45, eval_metric='mlogloss'
        ), True),

        ('XGBoost_5', XGBClassifier(
            n_estimators=550, max_depth=9, learning_rate=0.04,
            subsample=0.82, colsample_bytree=0.82,
            reg_alpha=0.15, reg_lambda=1.5,
            tree_method=tree_method, device=device,
            random_state=46, eval_metric='mlogloss'
        ), True),
    ]

    # 尝试添加LightGBM
    try:
        from lightgbm import LGBMClassifier

        models.extend([
            ('LightGBM_1', LGBMClassifier(
                n_estimators=600, max_depth=10, learning_rate=0.03,
                subsample=0.85, colsample_bytree=0.85,
                reg_alpha=0.01, reg_lambda=0.1,
                device_type='gpu' if USE_GPU else 'cpu',
                random_state=42, verbose=-1
            ), True),

            ('LightGBM_2', LGBMClassifier(
                n_estimators=600, max_depth=12, learning_rate=0.02,
                subsample=0.9, colsample_bytree=0.9,
                reg_alpha=0.05, reg_lambda=0.5,
                device_type='gpu' if USE_GPU else 'cpu',
                random_state=43, verbose=-1
            ), True),

            ('LightGBM_3', LGBMClassifier(
                n_estimators=700, max_depth=11, learning_rate=0.025,
                subsample=0.88, colsample_bytree=0.88,
                reg_alpha=0.03, reg_lambda=0.3,
                device_type='gpu' if USE_GPU else 'cpu',
                random_state=44, verbose=-1
            ), True),
        ])

        print("\n✓ LightGBM已添加 (3个变体)")
    except ImportError:
        print("\n⚠ LightGBM未安装，跳过")

    if USE_GPU:
        print(f"\n使用GPU {GPU_ID} 加速训练")

    print(f"\n总模型数: {len(models)}")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    trained_models = []
    weights = []

    for name, model, needs_encoding in models:
        print(f"\n{'=' * 60}")
        print(f"训练模型: {name}")
        print(f"{'=' * 60}")

        cv_scores = []
        y_train_data = y_encoded if needs_encoding else y

        for fold, (train_idx, val_idx) in enumerate(skf.split(X_scaled, y), 1):
            X_train, X_val = X_scaled[train_idx], X_scaled[val_idx]
            y_train, y_val = y_train_data[train_idx], y[val_idx]

            model_clone = type(model)(**model.get_params())
            model_clone.fit(X_train, y_train)

            y_pred = model_clone.predict(X_val)
            if needs_encoding:
                y_pred = label_encoder.inverse_transform(y_pred)

            f1 = f1_score(y_val, y_pred, average='macro')
            cv_scores.append(f1)
            print(f"  Fold {fold}: Macro F1 = {f1:.4f}")

        avg_f1 = np.mean(cv_scores)
        std_f1 = np.std(cv_scores)
        print(f"\n{name}: 平均 F1 = {avg_f1:.4f} (+/- {std_f1:.4f})")
        print(f"  使用全部数据重新训练...")
        model.fit(X_scaled, y_train_data)

        trained_models.append((name, model, needs_encoding))
        weights.append(avg_f1)

    # 权重归一化
    weights = np.array(weights)
    weights = weights ** 2
    weights = weights / np.sum(weights)

    print(f"\n{'=' * 60}")
    print("集成模型权重")
    print(f"{'=' * 60}")
    for (name, _, _), w in zip(trained_models, weights):
        print(f"  {name:20s}: {w:.4f}")

    return trained_models, weights, scaler, label_encoder


# ==================== 伪标签生成 ====================
def generate_pseudo_labels(models, weights, scaler, label_encoder, X_test, img_names, confidence_threshold=0.92):
    """生成高置信度伪标签"""
    print(f"\n{'=' * 60}")
    print("生成伪标签")
    print(f"{'=' * 60}")

    X_scaled = scaler.transform(X_test)

    # 收集所有模型的预测概率
    all_probs = []
    for name, model, needs_encoding in models:
        if hasattr(model, 'predict_proba'):
            if needs_encoding:
                probs = model.predict_proba(X_scaled)
            else:
                # RandomForest/ExtraTrees也有predict_proba
                probs = model.predict_proba(X_scaled)
                # 需要转换类别顺序
                class_order = [label_encoder.transform([c])[0] for c in model.classes_]
                probs_reordered = np.zeros_like(probs)
                for i, cls_idx in enumerate(class_order):
                    probs_reordered[:, cls_idx] = probs[:, i]
                probs = probs_reordered

            all_probs.append(probs)

    # 加权平均概率
    weighted_probs = np.zeros_like(all_probs[0])
    for probs, weight in zip(all_probs, weights):
        weighted_probs += probs * weight

    # 获取最大概率和预测标签
    max_probs = np.max(weighted_probs, axis=1)
    pred_labels = np.argmax(weighted_probs, axis=1)

    # 筛选高置信度样本
    high_conf_mask = max_probs > confidence_threshold
    pseudo_X = X_test[high_conf_mask]
    pseudo_y = label_encoder.inverse_transform(pred_labels[high_conf_mask])
    pseudo_names = [img_names[i] for i in range(len(img_names)) if high_conf_mask[i]]

    print(f"高置信度样本: {len(pseudo_X)}/{len(X_test)} ({100 * len(pseudo_X) / len(X_test):.1f}%)")
    print(f"置信度阈值: {confidence_threshold}")

    if len(pseudo_X) > 0:
        print(f"\n伪标签分布:")
        unique, counts = np.unique(pseudo_y, return_counts=True)
        for cat, count in zip(unique, counts):
            print(f"  {cat}: {count}")

    return pseudo_X, pseudo_y, pseudo_names


# ==================== TTA预测 ====================
def predict_with_tta(models, weights, scaler, label_encoder, test_dir):
    """使用TTA的集成预测"""
    print(f"\n{'=' * 60}")
    print("集成预测 (TTA - 6种增强)")
    print(f"{'=' * 60}")

    extractor = EnhancedFeatureExtractor()
    images = sorted([f for f in os.listdir(test_dir) if f.lower().endswith('.png')])

    final_predictions = []

    for img_name in tqdm(images, desc="TTA预测"):
        img_path = os.path.join(test_dir, img_name)
        img = read_image_safe(img_path)

        if img is None:
            final_predictions.append(CATEGORIES[0])
            continue

        # TTA: 6种增强
        augmented_images = [
            img,  # 原图
            cv2.flip(img, 1),  # 水平翻转
            cv2.flip(img, 0),  # 垂直翻转
            cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE),  # 旋转90
            cv2.rotate(img, cv2.ROTATE_180),  # 旋转180
            cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE),  # 旋转270
        ]

        all_votes = {}

        for aug_img in augmented_images:
            try:
                features = extractor.extract_all_features(aug_img)
                features_scaled = scaler.transform([features])

                # 所有模型投票
                for (name, model, needs_encoding), weight in zip(models, weights):
                    pred = model.predict(features_scaled)[0]
                    if needs_encoding:
                        pred = label_encoder.inverse_transform([pred])[0]

                    all_votes[pred] = all_votes.get(pred, 0) + weight
            except:
                continue

        if all_votes:
            final_pred = max(all_votes, key=all_votes.get)
        else:
            final_pred = CATEGORIES[0]

        final_predictions.append(final_pred)

    return images, final_predictions


# ==================== 简单预测（不用TTA） ====================
def predict_simple(models, weights, scaler, label_encoder, test_data):
    """简单集成预测"""
    X_test, img_names = test_data

    print(f"\n{'=' * 60}")
    print(f"集成预测: {len(X_test)} 张图片")
    print(f"{'=' * 60}")

    X_scaled = scaler.transform(X_test)
    all_predictions = []

    for name, model, needs_encoding in models:
        print(f"  {name} 预测中...")
        pred = model.predict(X_scaled)
        if needs_encoding:
            pred = label_encoder.inverse_transform(pred)
        all_predictions.append(pred)

    print("\n  加权投票...")
    final_predictions = []

    for i in tqdm(range(len(X_scaled)), desc="投票"):
        votes = {}
        for pred, weight in zip(all_predictions, weights):
            category = pred[i]
            votes[category] = votes.get(category, 0) + weight
        final_predictions.append(max(votes, key=votes.get))

    return final_predictions


# ==================== 主函数（带伪标签） ====================
def main():
    print("=" * 60)
    print("植物分类任务 - 终极优化版")
    print("=" * 60)
    print(f"GPU模式: {'启用' if USE_GPU else '禁用'}")
    print(f"激进数据增强: {'启用' if USE_ADVANCED_AUGMENTATION else '禁用'}")
    print(f"伪标签: {'启用' if USE_PSEUDO_LABELING else '禁用'}")
    print(f"TTA: {'启用' if USE_TTA else '禁用'}")

    # ========== 第一轮：正常训练 ==========
    print(f"\n{'=' * 60}")
    print("第一轮训练")
    print(f"{'=' * 60}")

    X_train, y_train = load_data_single_thread(TRAIN_DIR, is_train=True,
                                               use_augmentation=USE_ADVANCED_AUGMENTATION)
    if len(X_train) == 0:
        print("\n错误: 未加载到训练数据!")
        return

    models, weights, scaler, label_encoder = train_advanced_ensemble(X_train, y_train)

    # 保存第一轮模型
    joblib.dump({
        'models': models, 'weights': weights,
        'scaler': scaler, 'label_encoder': label_encoder
    }, 'model_round1.pkl')
    print("\n第一轮模型已保存: model_round1.pkl")

    # ========== 伪标签 ==========
    if USE_PSEUDO_LABELING:
        X_test, img_names = load_data_single_thread(TEST_DIR, is_train=False)
        if len(X_test) == 0:
            print("\n错误: 未加载到测试数据!")
            return

        pseudo_X, pseudo_y, pseudo_names = generate_pseudo_labels(
            models, weights, scaler, label_encoder,
            X_test, img_names,
            confidence_threshold=PSEUDO_CONFIDENCE
        )

        # ========== 第二轮：加入伪标签重新训练 ==========
        if len(pseudo_X) > 0:
            print(f"\n{'=' * 60}")
            print("第二轮训练（加入伪标签）")
            print(f"{'=' * 60}")

            # 合并原始训练数据和伪标签
            X_combined = np.vstack([X_train, pseudo_X])
            y_combined = np.concatenate([y_train, pseudo_y])

            print(f"原始训练集: {len(X_train)}")
            print(f"伪标签数据: {len(pseudo_X)}")
            print(f"合并后总计: {len(X_combined)}")

            # 重新训练
            models, weights, scaler, label_encoder = train_advanced_ensemble(X_combined, y_combined)

            # 保存第二轮模型
            joblib.dump({
                'models': models, 'weights': weights,
                'scaler': scaler, 'label_encoder': label_encoder
            }, 'model_round2.pkl')
            print("\n第二轮模型已保存: model_round2.pkl")
        else:
            print("\n没有足够的高置信度样本，跳过第二轮训练")
    else:
        # 不使用伪标签，加载测试数据
        X_test, img_names = load_data_single_thread(TEST_DIR, is_train=False)
        if len(X_test) == 0:
            print("\n错误: 未加载到测试数据!")
            return

    # ========== 最终预测 ==========
    if USE_TTA:
        img_names, predictions = predict_with_tta(models, weights, scaler, label_encoder, TEST_DIR)
    else:
        predictions = predict_simple(models, weights, scaler, label_encoder, (X_test, img_names))

    # ========== 保存结果 ==========
    results = pd.DataFrame({'ID': img_names, 'Category': predictions})
    results = results.sort_values('ID')
    results.to_csv(OUTPUT_CSV, index=False)

    print(f"\n{'=' * 60}")
    print("结果统计")
    print(f"{'=' * 60}")
    print(f"文件: {OUTPUT_CSV} ({len(results)} 行)")
    print("\n预测分布:")
    print(results['Category'].value_counts())

    # 保存最终模型
    joblib.dump({
        'models': models, 'weights': weights,
        'scaler': scaler, 'label_encoder': label_encoder
    }, 'model_final.pkl')

    print(f"\n最终模型已保存: model_final.pkl")
    print("\n完成!")


# ==================== 程序入口 ====================
if __name__ == "__main__":
    main()