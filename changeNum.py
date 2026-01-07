with open('newDataTotal.txt', 'r', encoding='utf-8') as f:
    content = f.read()
content = content.replace('E:\\new_data', '/home/zhushuang/WangJingJing')
content = content.replace('\\', '/')
with open('newDataTotal.txt', 'w', encoding='utf-8') as f:
    f.write(content)
