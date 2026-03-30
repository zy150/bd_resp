# !/usr/bin/env python3
# -*- coding: UTF-8 -*-
#
import os
import json
import random
import shutil
import numpy as np
 
def set_seed(seed):
    """Set seed.
    """
    random.seed(seed)
    np.random.seed(seed)

set_seed(2024)

def load_json(filenamejson):
    with open(filenamejson) as f:
        raw_data = json.load(f)
    return raw_data
 
 
def merge_coco_json(file_path, image_path, save_path):
    file_count = 0
    files = next(os.walk(file_path))[2]
    for x in range(len(files)):
        # file_suffix = str(files[x]).split(".")[1]
        # file_name = str(files[x]).split(".")[0]
        if files[x].split(".")[-1] != "json":
            continue
        # 计数
        file_count = file_count + 1
        # 组合文件路径
        filenamejson = file_path + str(files[x])
        # 读取文件
        if x == 0:
            # 第一个文件作为root
            root_data = load_json(filenamejson)
        else:
            raw_data = load_json(filenamejson)
            ###追加images
            root_images_len = len(root_data['images'])
            raw_images_len = len(raw_data['images'])
            for i in range(raw_images_len):
                raw_data['images'][i]['id'] = int(raw_data['images'][i]['id']) + int(root_images_len)
                
            for j, image in enumerate(raw_data['images']):
                file_name = image['file_name']
                if not os.path.exists(file_name):
                    file_name = "images/" + file_name.split('/')[-1]
                    if not os.path.exists(file_name):
                        print(f"{file_name} is not exist!!!")
                        print(filenamejson)
                        continue
                    else:
                        raw_data['images'][j]['file_name'] = file_name
            root_data['images'].extend(raw_data['images'])
 
            ###追加annotations
            root_annotations_len = len(root_data['annotations'])
            raw_annotations_len = len(raw_data['annotations'])
            for j in range(raw_annotations_len):
                raw_data['annotations'][j]['id'] = int(raw_data['annotations'][j]['id']) + int(root_annotations_len)
                raw_data['annotations'][j]['image_id'] = int(raw_data['annotations'][j]['image_id']) + int(
                    root_images_len)
            root_data['annotations'].extend(raw_data['annotations'])
 
    temp = []
    for m in root_data["categories"]:
        if m not in temp:
            temp.append(m)
    root_data["categories"] = temp
    print("共处理 {0} 个json文件".format(file_count))
    print("共找到 {0} 个类别".format(str(root_data["categories"]).count('name', 0, len(str(root_data["categories"])))))
 
    # json_str = json.dumps(root_data)
    # with open('/Users/duanbokun/Downloads/布局解析/coco/json/label_studio.json', 'w') as json_file:
    #     json_file.write(json_str)
    # 写出合并文件
    train_data, val_data, test_data = split_coco_json(root_data, image_path, split_ratio=(0.8, 0.2, 0), save_path=save_path)
    os.makedirs(f'{save_path}/annotations/', exist_ok=True)
    if train_data is not None:
        with open(f'{save_path}/annotations/instances_train2017.json', 'w', encoding="utf8") as json_file:
            json_file.write(json.dumps(train_data))
    if val_data is not None:
        with open(f'{save_path}/annotations/instances_val2017.json', 'w', encoding="utf8") as json_file:
            json_file.write(json.dumps(val_data))
    if test_data is not None:
        with open(f'{save_path}/annotations/instances_test2017.json', 'w', encoding="utf8") as json_file:
            json_file.write(json.dumps(test_data))
    print("Done!")
 

def split_coco_json(root_data, image_path, split_ratio, save_path, is_shuffle=True):
    # 划分训练集和测试集
    categories = root_data['categories']
    annotations = root_data['annotations']
    images = root_data['images']
    info = root_data['info']
    if is_shuffle:
        indexes = np.random.permutation(len(images))
        images = [images[i] for i in indexes]
    
    p1 = int(len(images) * split_ratio[0])
    p2 = int(len(images) * (split_ratio[0] + split_ratio[1]))
    print(f"总数据: {len(images)}, 训练集: {p1}, 验证集: {p2 - p1}, 测试集: {len(images) - p2}" )
    train_images = images[:p1]
    val_images = images[p1:p2]
    test_images = images[p2:]
    train_ids, val_ids, test_ids = [], [], []
    train_annotations, val_annotations, test_annotations = [], [], []
    os.makedirs(f'{save_path}/train2017/', exist_ok=True)
    os.makedirs(f'{save_path}/val2017/', exist_ok=True)
    os.makedirs(f'{save_path}/test2017/', exist_ok=True)
    for i in range(len(train_images)):
        file_name = train_images[i]['file_name'].split('/')[-1]
        train_images[i]['file_name'] = file_name
        train_id = train_images[i]['id']
        train_ids.append(train_id)
        shutil.copy(f'{image_path}/{file_name}', f'{save_path}/train2017/{file_name}')
    for i in range(len(val_images)):
        file_name = val_images[i]['file_name'].split('/')[-1]
        val_images[i]['file_name'] = file_name
        val_id = val_images[i]['id']
        val_ids.append(val_id)
        shutil.copy(f'{image_path}/{file_name}', f'{save_path}/val2017/{file_name}')
    for i in range(len(test_images)):
        file_name = test_images[i]['file_name'].split('/')[-1]
        test_images[i]['file_name'] = file_name
        test_id = test_images[i]['id']
        test_ids.append(test_id)
        shutil.copy(f'{image_path}/{file_name}', f'{save_path}/test2017/{file_name}')
    for sub_annotations in annotations:
        if sub_annotations['image_id'] in train_ids:
            train_annotations.append(sub_annotations)
        elif sub_annotations['image_id'] in val_ids:
            val_annotations.append(sub_annotations)
        else:
            test_annotations.append(sub_annotations)

    if len(train_images) > 0:
        train_data = {'images': train_images, 
                    'categories': categories, 
                    'annotations': train_annotations, 
                    'info': info}
    else:
        train_data = None
    if len(val_images) > 0:
        val_data = {'images': val_images, 
                    'categories': categories, 
                    'annotations': val_annotations, 
                    'info': info}
    else:
        val_data = None
    if len(test_images) > 0:
        test_data = {'images': test_images, 
                    'categories': categories, 
                    'annotations': test_annotations, 
                    'info': info}
    else:
        test_data = None
    return train_data, val_data, test_data


file_path = "/data/duanbokukn/finparser_sever/call_stats_tmp/tmp/finparser_layout_20250701/jsons/"  # 待合并的路径
image_path = "/data/duanbokukn/finparser_sever/call_stats_tmp/tmp/finparser_layout_20250701/images"  # 图片路径
if __name__ == "__main__":
    save_path = "/data/duanbokukn/finparser_sever/call_stats_tmp/tmp/dataset/general_coco_20260330/"  # 合并后的路径
    if os.path.exists(save_path):
        # shutil.rmtree(save_path)
        print('文件夹已存在')
    else:
        merge_coco_json(file_path, image_path, save_path)
