import pandas as pd
events = pd.read_csv('fault_events.csv')
print("故障事件表形状:", events.shape)
print("\n字段列表:", events.columns.tolist())
print("\n前5行数据:")
print(events.head())




# 计算各故障系统的记录数量
fault_system_counts = events['fault_system'].value_counts()
print("\n各故障系统记录数量:")
print(fault_system_counts)

# 找出最常见的故障码
fault_code_counts = events['fault_code'].value_counts().head(10)
print("\n最常见的故障码 (前10):")
print(fault_code_counts)

# 统计车辆类型的故障数
vehicle_type_fault_counts = events['vehicle_type'].value_counts()
print("\n车辆类型故障数:")
print(vehicle_type_fault_counts)

# 查看严重程度的分布
severity_counts = events['severity'].value_counts()
print("\n严重程度分布:")
print(severity_counts)