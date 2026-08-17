import os
import cv2
import shutil

SRC = "data/processed"
DST = "data/processed_v2"

if os.path.exists(DST):
    shutil.rmtree(DST)

for split in ["train","val"]:   

    split_src = os.path.join(SRC,split)

    for cls in os.listdir(split_src):

        class_dir = os.path.join(split_src,cls)

        for img_name in os.listdir(class_dir):

            img_path = os.path.join(class_dir,img_name)
            img = cv2.imread(img_path)

            if img is None:
                continue

            save_dir = os.path.join(DST,split,cls)
            os.makedirs(save_dir,exist_ok=True)

            # original
            cv2.imwrite(os.path.join(save_dir,img_name),img)

            # flipped
            flip = cv2.flip(img,1)
            cv2.imwrite(os.path.join(save_dir,"flip_"+img_name),flip)