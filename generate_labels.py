import os

# 设置主文件夹路径
main_folder = r'C:\Users\22213\Desktop\机台测试图集(old)'

# 收集所有新生成的txt文件内容，合并写入labels.txt，并归一化数值
all_lines = []
values = []

# 先收集所有行和数值
for subfolder in os.listdir(main_folder):
    subfolder_path = os.path.join(main_folder, subfolder)
    if os.path.isdir(subfolder_path):
        new_txt_path = os.path.join(subfolder_path, f"{subfolder}all_sharpness_values.txt")
        if os.path.exists(new_txt_path):
            with open(new_txt_path, 'r', encoding='utf-8') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) == 2:
                        all_lines.append((parts[0], float(parts[1])))
                        values.append(float(parts[1]))

# 计算最大最小值
if values:
    # 先对原值取倒数，避免除以0
    inv_values = []
    for name, value in all_lines:
        if value == 0:
            inv_value = 0
        else:
            inv_value = 1 / value
        inv_values.append((name, inv_value))
    # 对倒数值进行归一化
    inv_only = [v for _, v in inv_values]
    min_inv = min(inv_only)
    max_inv = max(inv_only)
    range_inv = max_inv - min_inv if max_inv != min_inv else 1.0
    # 写入labels.txt
    labels_path = os.path.join(main_folder, 'labels.txt')
    with open(labels_path, 'w', encoding='utf-8') as f:
        for name, inv_value in inv_values:
            norm_inv = (inv_value - min_inv) / range_inv
            f.write(f"{name} {norm_inv:.6f}\n")