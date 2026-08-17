
import os
import cv2
import random
import shutil

RAW_DIR = "data/raw"
PROCESSED_DIR = "data/processed"

IMG_SIZE = 224

# deterministic split
random.seed(42)


def create_dirs():
    """
    Create train/val/test folders
    """
    for split in ["train", "val", "test"]:
        os.makedirs(os.path.join(PROCESSED_DIR, split), exist_ok=True)


def get_image_files(folder_path):
    """
    Return only valid image files
    """
    valid_ext = (".jpg", ".jpeg", ".png")

    images = [
        f for f in sorted(os.listdir(folder_path))
        if f.lower().endswith(valid_ext)
    ]

    return images


def get_valid_classes():
    """
    Ignore folders with fewer than 3 images
    """
    classes = []

    for folder in sorted(os.listdir(RAW_DIR)):

        folder_path = os.path.join(RAW_DIR, folder)

        if not os.path.isdir(folder_path):
            continue

        images = get_image_files(folder_path)

        if len(images) >= 3:
            classes.append(folder)

    return classes


def split_dataset(images):
    """
    Split images into train/val/test
    """

    images = images.copy()
    random.shuffle(images)

    n = len(images)

    train_end = int(0.8 * n)
    val_end = int(0.9 * n)

    train = images[:train_end]
    val = images[train_end:val_end]
    test = images[val_end:]

    return train, val, test


def resize_and_save(src, dst):
    """
    Resize image and save to destination
    """

    img = cv2.imread(src)

    if img is None:
        print("Skipping invalid image:", src)
        return

    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

    cv2.imwrite(dst, img)


def process_class(class_name):
    """
    Process all images of one class
    """

    class_path = os.path.join(RAW_DIR, class_name)

    images = get_image_files(class_path)

    train, val, test = split_dataset(images)

    splits = {
        "train": train,
        "val": val,
        "test": test
    }

    for split_name, split_images in splits.items():

        split_dir = os.path.join(PROCESSED_DIR, split_name, class_name)

        os.makedirs(split_dir, exist_ok=True)

        for img_name in split_images:

            src = os.path.join(class_path, img_name)
            dst = os.path.join(split_dir, img_name)

            resize_and_save(src, dst)


def main():

    # remove old processed data to avoid duplication   --> this ensures that train data and test data is separated properly and there is no data leakage between them
    if os.path.exists(PROCESSED_DIR):
        shutil.rmtree(PROCESSED_DIR)

    create_dirs()

    classes = get_valid_classes()

    print("Number of valid classes:", len(classes))

    for c in classes:
        process_class(c)


if __name__ == "__main__":
    main()