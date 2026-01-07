#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
路径替换脚本
将文件中的 /home/zhushuang/WangJingJing/@newDataTotal.txt 路径替换为 /home/zhushuang/WangJingJing/
并将所有的反斜杠 \ 替换为正斜杠 /
然后将所有的双斜杠 // 替换为单斜杠 /
"""

import os
import sys

def replace_paths_in_file(input_file, output_file=None):
    """
    替换文件中的路径
    
    Args:
        input_file (str): 输入文件路径
        output_file (str): 输出文件路径，如果为None则覆盖原文件
    """
    # 如果输出文件未指定，则覆盖原文件
    if output_file is None:
        output_file = input_file
    
    try:
        # 读取原文件内容
        with open(input_file, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # 执行替换
        # 1. 先替换路径
        old_path = r"/home/zhushuang/WangJingJing/@newDataTotal.txt"
        new_path = r"/home/zhushuang/WangJingJing/"
        new_content = content.replace(old_path, new_path)
        
        # 2. 再将所有的反斜杠替换为正斜杠
        new_content = new_content.replace('\\', '/')
        
        # 3. 将所有的双斜杠替换为单斜杠
        while '//' in new_content:
            new_content = new_content.replace('//', '/')
        
        # 写入新文件
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(new_content)
        
        # 统计替换次数
        path_replace_count = content.count(old_path)
        slash_replace_count = content.count('\\')
        double_slash_count = content.count('//')
        
        print(f"替换完成！")
        print(f"原文件: {input_file}")
        print(f"输出文件: {output_file}")
        print(f"路径替换了 {path_replace_count} 处")
        print(f"反斜杠替换了 {slash_replace_count} 处")
        print(f"双斜杠替换了 {double_slash_count} 处")
        
        return True
        
    except FileNotFoundError:
        print(f"错误：找不到文件 {input_file}")
        return False
    except Exception as e:
        print(f"错误：{str(e)}")
        return False

def main():
    """主函数"""
    # 默认处理 newDataTotal.txt 文件
    input_file = "newDataTotal.txt"
    
    # 检查命令行参数
    if len(sys.argv) > 1:
        input_file = sys.argv[1]
    
    # 检查文件是否存在
    if not os.path.exists(input_file):
        print(f"错误：文件 {input_file} 不存在")
        return
    
    # 执行替换
    success = replace_paths_in_file(input_file)
    
    if success:
        print("路径替换成功！")
    else:
        print("路径替换失败！")

if __name__ == "__main__":
    main()
