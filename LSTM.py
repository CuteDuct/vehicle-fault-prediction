import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from collections import Counter
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings('ignore')

# ========== 参数配置 ==========
WINDOW_DAYS = 90
SEQ_LEN = 5
TEST_SIZE = 0.2
RANDOM_STATE = 42
SMOTE_K_NEIGHBORS = 3
HIDDEN_SIZE = 128
NUM_LAYERS = 2
DROPOUT = 0.3
LEARNING_RATE = 0.001
BATCH_SIZE = 32
EPOCHS = 80
PRINT_INTERVAL = 20
CLASS_WEIGHTS = [1.0, 2.0]

# ========== 1. 加载数据 ==========
events = pd.read_csv('fault_events.csv')


# ========== 2. 构建滑动箱法的标签（对应论文III-A的Sliding-Box方法）==========
# 预测未来90天内是否会故障（二分类）
def mark_future_failures(group):
    group = group.sort_values('occurrence_date')
    dates = pd.to_datetime(group['occurrence_date'])
    future_failures = []
    for i, current_date in enumerate(dates):
        future_dates = dates[i + 1:]
        has_future_fault = False
        for future_date in future_dates:
            days_diff = (future_date - current_date).days
            if days_diff <= WINDOW_DAYS:
                has_future_fault = True
                break
        future_failures.append(1 if has_future_fault else 0)
    group['future_failure'] = future_failures
    return group


# 应用滑动箱法标记
events = events.groupby('vehicle_id', group_keys=False).apply(mark_future_failures)

# ========== 3. 特征选择（直接使用 events 表中的字段）==========
# 注意：vehicle_type 在 events 表中已经存在，不需要关联 fleet 表
feature_cols = [
    'mileage_at_fault',
    'engine_rpm',
    'temperature_celsius',
    'pressure_kpa',
    'rpm_variance',
    'vehicle_type',
    'fault_code',  # 故障码
    'seasonal_risk_score',  # 季节性风险评分
    'system_degradation_index'  # 系统退化指数 # 分类特征，后面会编码
]
target_col = 'future_failure'

# ========== 4. 数据清洗 ==========
# 选取需要的列，删除缺失值
events_clean = events[feature_cols + [target_col, 'vehicle_id', 'occurrence_date']].copy()
events_clean = events_clean.dropna()

# ========== 5. 处理分类特征：将 vehicle_type 转为数值编码 ==========
events_clean['vehicle_type_encoded'] = events_clean['vehicle_type'].astype('category').cat.codes

# 最终特征列表（用编码后的列代替原来的文本列）
feature_cols_final = [
    'mileage_at_fault',
    'engine_rpm',
    'temperature_celsius',
    'pressure_kpa',
    'rpm_variance',
    'vehicle_type_encoded'
]


# ========== 6. 按车辆分组，构建序列特征（时间窗口长度为10次故障记录）==========
def create_sequences(group):
    features = group[feature_cols_final].values
    targets = group[target_col].values
    seq_X, seq_y = [], []
    for i in range(SEQ_LEN, len(features)):
        seq_X.append(features[i - SEQ_LEN:i])
        seq_y.append(targets[i])
    return np.array(seq_X), np.array(seq_y)


all_X, all_y = [], []
for _, g in events_clean.groupby('vehicle_id'):
    if len(g) <= SEQ_LEN:
        continue
    X_seq, y_seq = create_sequences(g)
    all_X.append(X_seq)
    all_y.append(y_seq)

# 合并所有车辆的数据
X = np.vstack(all_X)
y = np.hstack(all_y)

print(f"总样本数: {len(X)}")
print(f"正样本（未来会故障）比例: {np.mean(y):.2%}")

# ========== 7. 划分训练集和测试集 ==========
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
)

# ========== 8. 数据归一化（MinMaxScaler）==========
scaler = MinMaxScaler()
X_train_reshaped = X_train.reshape(-1, X_train.shape[-1])
X_train_scaled = scaler.fit_transform(X_train_reshaped).reshape(X_train.shape)
X_test_reshaped = X_test.reshape(-1, X_test.shape[-1])
X_test_scaled = scaler.transform(X_test_reshaped).reshape(X_test.shape)

# ========== 9. SMOTE 过采样（处理类别不平衡）==========
X_train_flat = X_train_scaled.reshape(X_train_scaled.shape[0], -1)
smote = SMOTE(random_state=RANDOM_STATE, k_neighbors=SMOTE_K_NEIGHBORS)
X_train_balanced, y_train_balanced = smote.fit_resample(X_train_flat, y_train)
X_train_balanced = X_train_balanced.reshape(-1, SEQ_LEN, len(feature_cols_final))
print(f"SMOTE后训练集类别分布: {Counter(y_train_balanced)}")

# ========== 10. 转换为 PyTorch 张量 ==========
X_train_t = torch.tensor(X_train_balanced, dtype=torch.float32)
y_train_t = torch.tensor(y_train_balanced, dtype=torch.long)
X_test_t = torch.tensor(X_test_scaled, dtype=torch.float32)
y_test_t = torch.tensor(y_test, dtype=torch.long)


# ========== 11. 定义 LSTM 模型（二分类）==========
class LSTMClassifier(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.dropout = nn.Dropout(DROPOUT)
        self.fc = nn.Linear(hidden_size, 2)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.dropout(out)
        out = out[:, -1, :]
        return self.fc(out)


input_dim = len(feature_cols_final)
class_weights = torch.tensor(CLASS_WEIGHTS)
model = LSTMClassifier(input_dim, hidden_size=HIDDEN_SIZE, num_layers=NUM_LAYERS)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

# ========== 12. 训练模型 ==========
dataset = torch.utils.data.TensorDataset(X_train_t, y_train_t)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

print("开始训练...")
loss_history = []

for epoch in range(EPOCHS):
    total_loss = 0
    for batch_X, batch_y in loader:
        optimizer.zero_grad()
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    avg_loss = total_loss / len(loader)
    loss_history.append(avg_loss)

    if (epoch + 1) % PRINT_INTERVAL == 0:
        print(f"Epoch {epoch + 1}, Loss: {avg_loss:.4f}")

# ========== 13. 绘制Loss曲线 ==========
plt.figure(figsize=(10, 6))
plt.plot(range(1, EPOCHS + 1), loss_history)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training Loss Curve')
plt.grid(True)
plt.savefig('loss_curve_first.png')
plt.show()

# ========== 14. 模型评估 ==========
with torch.no_grad():
    outputs = model(X_test_t)
    _, predicted = torch.max(outputs, 1)
    accuracy = (predicted == y_test_t).float().mean().item()
    print(f"测试集准确率: {accuracy:.2%}")

    # 计算召回率（Recall）：论文中特别强调的指标
    tp = ((predicted == 1) & (y_test_t == 1)).sum().item()
    fn = ((predicted == 0) & (y_test_t == 1)).sum().item()
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    print(f"测试集召回率(Recall): {recall:.2%}")

print("训练完成！")