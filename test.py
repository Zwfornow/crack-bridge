
from torch.utils.data import DataLoader

from dataLoader import Crack500Dataset, detection_collate_fn, visualize_sample

if __name__ == "__main__":
    dataset = Crack500Dataset(
        root="crack500",
        min_area=80
    )

    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=True,
        collate_fn=detection_collate_fn,
        num_workers=4
    )

    for images, targets in loader:
        print(len(images))
        print(targets[0]["boxes"].shape)
        visualize_sample(images[0], targets[0])
        break