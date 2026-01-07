import os

def check_data_files(data_file_path):
    """检查数据文件中列出的图像文件是否存在"""
    missing_files = []
    existing_files = 0
    total_files = 0
    
    with open(data_file_path, 'r') as f:
        lines = f.readlines()
    
    for line_num, line in enumerate(lines, 1):
        parts = line.strip().split(" ")
        if len(parts) != 2:
            print(f"Warning: Line {line_num} has incorrect format: {line.strip()}")
            continue
            
        image_path = parts[0].strip()
        total_files += 1
        
        if not os.path.exists(image_path):
            missing_files.append((line_num, image_path))
        else:
            existing_files += 1
    
    print(f"总文件数: {total_files}")
    print(f"存在文件数: {existing_files}")
    print(f"缺失文件数: {len(missing_files)}")
    
    if missing_files:
        print("\n缺失的文件:")
        for line_num, file_path in missing_files[:10]:  # 只显示前10个
            print(f"  行 {line_num}: {file_path}")
        if len(missing_files) > 10:
            print(f"  ... 还有 {len(missing_files) - 10} 个文件缺失")
    
    return existing_files, len(missing_files)

if __name__ == "__main__":
    data_file = "newDataTotal.txt"
    if os.path.exists(data_file):
        check_data_files(data_file)
    else:
        print(f"数据文件 {data_file} 不存在") 