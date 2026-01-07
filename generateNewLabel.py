import re
import os

def modify_labels(input_file, output_file):
    """
    修改标签文件中的数值
    1.bmp -> 0.8
    2.bmp -> 0.78
    3.bmp -> 0.76
    以此类推，每次减少0.02
    """
    
    with open(input_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    modified_lines = []
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
            
        # 使用正则表达式匹配文件名中的数字
        match = re.search(r'(\d+)\.bmp\s+(.+)$', line)
        if match:
            number = int(match.group(1))
            # 计算新的数值：0.8 - (number-1) * 0.02
            new_value = 0.8 - (number - 1) * 0.02
            # 替换原数值
            new_line = re.sub(r'(\d+\.bmp)\s+[^\s]+', r'\1 ' + str(new_value), line)
            modified_lines.append(new_line)
        else:
            # 如果不符合格式，保持原样
            modified_lines.append(line)
    
    # 写入新文件
    with open(output_file, 'w', encoding='utf-8') as f:
        for line in modified_lines:
            f.write(line + '\n')
    
    print(f"处理完成！")
    print(f"输入文件：{input_file}")
    print(f"输出文件：{output_file}")
    print(f"共处理 {len(modified_lines)} 行数据")

if __name__ == "__main__":
    input_file = "newDataTotal.txt"
    output_file = "newDataTotal_modified.txt"
    
    if os.path.exists(input_file):
        modify_labels(input_file, output_file)
    else:
        print(f"错误：找不到输入文件 {input_file}")
