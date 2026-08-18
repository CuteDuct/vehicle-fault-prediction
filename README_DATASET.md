# CVFFAD v1.0 — 中文车辆故障关联规则挖掘数据集

**Chinese Vehicle Fleet Fault Association Dataset**

> 对应论文表1的四类数据资源，用于跨数据集关联规则挖掘研究。

---

## Quick Start (3 lines of Python)

```python
import pandas as pd
import json

events = pd.read_csv('fault_events.csv')
fleet = pd.read_csv('vehicle_fleet.csv')
ner = pd.read_csv('ner_annotations.csv')
kg = pd.read_csv('knowledge_graph_triples.csv')

print(f"Events: {len(events)} | Vehicles: {len(fleet)} | NER: {len(ner)} | KG: {len(kg)}")
```

---

## Data Files (4)

| File                          | Records | Size    | Description  |
| ----------------------------- | ------- | ------- | ------------ |
| `fault_events.csv`            | 29,431  | 8.5 MB  | 故障事件 (33 字段) |
| `vehicle_fleet.csv`           | 936     | 184 KB  | 车辆信息         |
| `ner_annotations.csv`         | 29,431  | 15.5 MB | NER 标注 (5 列) |
| `knowledge_graph_triples.csv` | 565     | 37 KB   | 知识图谱三元组      |

**Total: ~24.3 MB**

---

## NER Entity Types (6 classes)

| Type            | Chinese Name | Examples       |
| --------------- | ------------ | -------------- |
| `VEHICLE_PART`  | 部件           | 发动机, EGR阀, 刹车片 |
| `FAULT_SYMPTOM` | 现象/症状        | 报警灯亮, 抖动, 冒黑烟  |
| `FAULT_CAUSE`   | 原因           | 磨损, 堵塞, 断裂     |
| `REPAIR_ACTION` | 维修动作         | 更换, 清洗, 调整     |
| `SYSTEM`        | 关联系统         | 动力系统, 制动系统     |
| `TOOL`          | 工具           | OBD扫描仪, 万用表    |

---

## Field Reference

### ner_annotations.csv (5 columns)

| Column       | Type       | Description                               |
| ------------ | ---------- | ----------------------------------------- |
| `id`         | str        | Record identifier                         |
| `text`       | str        | Original fault description text (Chinese) |
| `entities`   | JSON array | NER entity list with type/start/end/text  |
| `fault_code` | str        | Associated fault code (F01–F50)           |
| `source`     | str        | `generated`                               |

### vehicle_fleet.csv (20 columns)

Key columns: `vehicle_id`, `model_category`, `fuel_type`, `owner_type`, `insurance_type`, `current_mileage`, etc.

---

## Citation

```bibtex
@dataset{cvffad2026,
  title        = {{CVFFAD}: {Chinese} Vehicle Fleet Fault Association Dataset},
  author       = {Vehicle Fault Mining Research Team},
  year         = {2026},
  version      = {1.0},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.XXXXXXX}
}
```

---

## License

**CC BY-NC-SA 4.0** — Academic research free, commercial use requires license.

See [LICENSE](LICENSE) for full terms.

---

## Files in This Package

| File                             | Purpose                          |
| -------------------------------- | -------------------------------- |
| `fault_events.csv`               | Data: fault events               |
| `vehicle_fleet.csv`              | Data: vehicle metadata           |
| `ner_annotations.csv`            | Data: NER annotations            |
| `knowledge_graph_triples.csv`    | Data: knowledge graph            |
| `README_DATASET.md`              | This file — quick start guide    |
| `LICENSE`                        | Legal terms                      |
| `.zenodo.json`                   | DOI metadata                     |
| `data_availability_statement.md` | Full provenance & quality report |


