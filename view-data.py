import os
from datasets import load_from_disk

# data ফোল্ডার থেকে ডেটাসেট লোড করা
dataset = load_from_disk('./data')
train_data = dataset['train']

print("Label feature names:", train_data.features['label'].names)
# 0: 'AiArtData', 1: 'RealArt'

# ফোল্ডার তৈরি করা
os.makedirs("sample_images/AiArt", exist_ok=True)
os.makedirs("sample_images/RealArt", exist_ok=True)

ai_count = 0
real_count = 0
max_images = 200

print(f"\n--- Saving {max_images} images for each category ---")

for i in range(len(train_data)):
    # দুটি ক্যাটাগরিরই ২০০টি করা ছবি সেভ হয়ে গেলে লুপ থেকে বের হয়ে যাব
    if ai_count >= max_images and real_count >= max_images:
        break
        
    sample = train_data[i]
    label = sample.get('label')
    img = sample.get('image')
    
    if img:
        if label == 0 and ai_count < max_images:
            # 0 হচ্ছে AiArtData
            ai_count += 1
            filename = f"sample_images/AiArt/ai_sample_{ai_count}.png"
            img.save(filename)
            if ai_count % 50 == 0:
                print(f"Saved {ai_count} AI images...")
                
        elif label == 1 and real_count < max_images:
            # 1 হচ্ছে RealArt
            real_count += 1
            filename = f"sample_images/RealArt/real_sample_{real_count}.png"
            img.save(filename)
            if real_count % 50 == 0:
                print(f"Saved {real_count} Real images...")

print(f"\n✅ Successfully saved {ai_count} AI images and {real_count} Real images!")
