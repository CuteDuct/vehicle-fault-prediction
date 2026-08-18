import pandas as pd
import matplotlib.pyplot as plt
# 读取车辆主表
#fleet = pd.read_csv('vehicle_fleet.csv')

# 1. 查看数据有几行几列
#print("数据形状（行, 列）:", fleet.shape)

# 2. 查看有哪些列（字段）
#print("\n所有字段名:", fleet.columns.tolist())

# 3. 查看前几行数据，了解每条记录长什么样
#print("\n前5行数据预览:")
#print(fleet.head())

# 4. 查看每列的数据类型和非空值数量
#print("\n数据信息:")
#print(fleet.info())



# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# 读取数据
fleet = pd.read_csv('vehicle_fleet.csv')

# 创建画布
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 1. 车辆类型分布（柱状图）
vehicle_type_counts = fleet['vehicle_type'].value_counts()
axes[0, 0].bar(vehicle_type_counts.index, vehicle_type_counts.values, color='skyblue')
axes[0, 0].set_title('各车辆类型数量分布')
axes[0, 0].tick_params(axis='x', rotation=15)

# 2. 制造商分布（柱状图，取前10）
manufacturer_counts = fleet['manufacturer'].value_counts().head(10)
axes[0, 1].bar(manufacturer_counts.index, manufacturer_counts.values, color='lightcoral')
axes[0, 1].set_title('制造商数量分布（前10）')
axes[0, 1].tick_params(axis='x', rotation=30)

# 3. 购买年份分布（柱状图）
purchase_year_counts = fleet['purchase_year'].value_counts().sort_index()
axes[1, 0].bar(purchase_year_counts.index.astype(str), purchase_year_counts.values, color='lightgreen')
axes[1, 0].set_title('购买年份分布')
axes[1, 0].tick_params(axis='x', rotation=20)

# 4. 车辆状态分布（饼图）
status_counts = fleet['vehicle_status'].value_counts()
axes[1, 1].pie(status_counts.values, labels=status_counts.index, autopct='%1.1f%%', startangle=90)
axes[1, 1].set_title('车辆状态占比')

plt.tight_layout()
plt.show()

# 打印一些关键统计信息
print("="*50)
print("车辆概况统计")
print("="*50)
print(f"总车辆数: {len(fleet)}")
print(f"\n车辆类型分布:")
print(vehicle_type_counts)
print(f"\n车辆状态分布:")
print(status_counts)
print(f"\n购买年份范围: {fleet['purchase_year'].min()} - {fleet['purchase_year'].max()}")
print(f"平均当前里程: {fleet['current_mileage'].mean():.0f} km")