from torchvision import transforms


train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomApply([
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.03)], 
    p=0.2), 
    transforms.RandomApply([
        transforms.RandomAffine(degrees=5, translate=(0.03, 0.03), scale=(0.97, 1.03))], 
    p=0.2)
])