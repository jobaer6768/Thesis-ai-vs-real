import os
from datasets import load_from_disk

def prepare_dataset():
    # Load dataset
    print("Loading original dataset from './data'...")
    dataset = load_from_disk('./data')
    train_data = dataset['train']

    print("Label feature names:", train_data.features['label'].names)
    
    # Create target directories
    base_dir = "data-1"
    dirs_to_create = [
        f"{base_dir}/train/AI",
        f"{base_dir}/train/Real",
        f"{base_dir}/test/AI",
        f"{base_dir}/test/Real"
    ]
    
    for d in dirs_to_create:
        os.makedirs(d, exist_ok=True)

    # Requirements
    req_train = 1000
    req_test = 200

    # Counters
    ai_train = 0
    real_train = 0
    ai_test = 0
    real_test = 0

    print(f"\nExtracting {req_train} train and {req_test} test images for each class...")

    for i in range(len(train_data)):
        # Check if we have collected all required images
        if ai_train >= req_train and ai_test >= req_test and real_train >= req_train and real_test >= req_test:
            break
            
        sample = train_data[i]
        label = sample.get('label')
        img = sample.get('image')
        
        if not img:
            continue
            
        # Label 0: AiArtData, Label 1: RealArt
        if label == 0:
            if ai_train < req_train:
                ai_train += 1
                img.save(f"{base_dir}/train/AI/ai_train_{ai_train}.png")
                # Print progress
                if ai_train % 200 == 0:
                    print(f"Extracted {ai_train}/{req_train} AI train images...")
            elif ai_test < req_test:
                ai_test += 1
                img.save(f"{base_dir}/test/AI/ai_test_{ai_test}.png")
        
        elif label == 1:
            if real_train < req_train:
                real_train += 1
                img.save(f"{base_dir}/train/Real/real_train_{real_train}.png")
                # Print progress
                if real_train % 200 == 0:
                    print(f"Extracted {real_train}/{req_train} Real train images...")
            elif real_test < req_test:
                real_test += 1
                img.save(f"{base_dir}/test/Real/real_test_{real_test}.png")

    print(f"\nExtraction complete!")
    print(f"Train - AI: {ai_train}, Real: {real_train}")
    print(f"Test  - AI: {ai_test}, Real: {real_test}")

if __name__ == "__main__":
    prepare_dataset()
