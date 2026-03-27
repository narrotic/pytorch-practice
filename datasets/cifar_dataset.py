import os
import time
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader

# =============================================================================
# 1. Custom Dataset implementation
# =============================================================================

class CustomCIFARDataset(Dataset):
    """
    A professional-grade Custom Dataset wrapping CIFAR-10.
    
    In PyTorch, a Custom Dataset must inherit from `torch.utils.data.Dataset`
    and override exactly two methods:
    1. __len__: Returns the total size of the dataset.
    2. __getitem__: Fetches a single data sample and its corresponding label for a given index.
    
    Why wrap an existing dataset? 
    Real-world scenarios often require custom loading logic, dynamic augmentations, 
    or multi-modal inputs (e.g., loading an image and its corresponding text metadata).
    """

    def __init__(self, root_dir: str = './data', train: bool = True, transform=None):
        """
        Initializes the dataset.
        
        Args:
            root_dir (str): Directory where the dataset is stored or will be downloaded.
            train (bool): If True, creates dataset from training set, otherwise from test set.
            transform (callable, optional): Optional transform to be applied on a sample.
        """
        super().__init__()
        self.root_dir = root_dir
        self.train = train
        self.transform = transform
        
        # In a real scenario, you might read a pandas dataframe or list of file paths here.
        # For this practice, we download the official CIFAR-10 as our base data source.
        self.cifar_data = torchvision.datasets.CIFAR10(
            root=self.root_dir, 
            train=self.train, 
            download=True,
            transform=None  # We handle transforms in __getitem__ for demonstration
        )

    def __len__(self) -> int:
        """
        Tells the DataLoader how many samples are in our dataset.
        """
        return len(self.cifar_data)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        """
        Retrieves the indexed data point.
        
        The DataLoader will call this method iteratively or in parallel 
        (if num_workers > 0) to assemble batches.
        """
        # 1. Load the raw data/label
        image, label = self.cifar_data[idx]
        
        # 2. Apply transformations (e.g., converting PIL image to Tensor, normalization)
        if self.transform is not None:
            image = self.transform(image)
        else:
            # Fallback if no transform is provided
            image = transforms.ToTensor()(image)
            
        return image, label


# =============================================================================
# 2. DataLoader Configuration & Instantiation
# =============================================================================

def get_cifar_dataloaders(
    batch_size: int = 128,
    num_workers: int = 4,
    pin_memory: bool = True,
    root_dir: str = './data'
) -> tuple[DataLoader, DataLoader]:
    """
    Constructs and returns DataLoaders for training and validation.
    
    Professional Dataloader principles:
    - batch_size: How many samples per batch to load. Larger batches improve GPU 
                  parallelism but cost VRAM.
    - shuffle: Set to True for train (so the model doesn't learn sequence order), 
               False for validation (order doesn't matter, improves reproducibility).
    - num_workers: Number of CPU subprocesses to use for data loading. 
                   0 means data is loaded in the main process (blocking).
                   Optimal value is often 4 x num_GPUs or matched to CPU cores.
    - pin_memory: If True, the data loader will copy Tensors into CUDA pinned memory 
                  before returning them. This enables dramatically faster asynchronous 
                  transfer from CPU RAM to GPU VRAM.
    """
    # Standard ResNet/CIFAR transforms
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.4914, 0.4822, 0.4465), 
                             std=(0.2023, 0.1994, 0.2010))
    ])

    train_dataset = CustomCIFARDataset(root_dir=root_dir, train=True, transform=transform)
    test_dataset = CustomCIFARDataset(root_dir=root_dir, train=False, transform=transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,          # MUST shuffle training data to prevent cyclical artifacts
        num_workers=num_workers, # Asynchronous loading in background CPU processes
        pin_memory=pin_memory,   # Use non-paged memory for fast PCIe transfers to GPU
        drop_last=True         # Drops the last incomplete batch to keep sizes consistent
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,         # No need to shuffle test/val data
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False
    )

    return train_loader, test_loader


# =============================================================================
# 3. GPU Utilization and Data Loading Bottlenecks
# =============================================================================

def simulate_training_epoch(dataloader: DataLoader, device: torch.device):
    """
    A mock training loop to measure the speed of the data pipeline.
    """
    start_time = time.time()
    
    for batch_idx, (images, labels) in enumerate(dataloader):
        # The transfer from CPU to GPU occurs here
        # If pin_memory=True, this .to() operation happens asynchronously and much faster
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        
        # Simulate a forward/backward pass (GPU compute)
        # Using a tiny sleep to simulate some GPU workload
        time.sleep(0.01) 
        
        if batch_idx >= 50: # Run for 50 batches for benchmarking
            break
            
    end_time = time.time()
    return end_time - start_time


def run_dataloader_benchmark():
    """
    Demonstrates hardware-aware data loading optimization.
    
    Explanation of the "GPU Starvation" problem:
    ---------------------------------------------
    A GPU is an incredibly fast calculator. While the GPU is computing Batch N, 
    the CPU should be preparing and moving Batch N+1 into RAM/VRAM.
    If data loading is single-threaded (num_workers=0), the GPU sits idle while waiting,
    resulting in "GPU Starvation".
    
    HOWEVER, optimal configuration depends heavily on the hardware architecture:
    - Desktops/Linux (Discrete NVIDIA GPUs): You MUST use high num_workers and 
      pin_memory=True to maximize PCIe bandwidth.
    - Apple Silicon (macOS): Uses Unified Memory Architecture (UMA) where CPU and GPU 
      share physical RAM. pin_memory actually adds overhead, and the macOS 'spawn' 
      multiprocessing method is extremely slow to initialize compared to Linux 'fork'.
    """
    print("\n--- Starting Hardware-Aware Dataloader Benchmark ---")
    
    # Auto-detect optimal settings based on hardware architecture
    if torch.cuda.is_available():
        device = torch.device('cuda')
        optimal_workers = min(4, os.cpu_count() or 1)
        optimal_pin = True
        print(f"Hardware detected: {device.type.upper()} (Discrete GPU with PCIe bus)")
        print(f"Strategy: Maximize num_workers ({optimal_workers}) and set pin_memory=True")
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
        optimal_workers = 0 
        optimal_pin = False
        print(f"Hardware detected: {device.type.upper()} (Apple Silicon Unified Memory)")
        print("Strategy: num_workers=0 (to avoid slow macOS 'spawn') and pin_memory=False (no PCIe transfer needed)")
    else:
        device = torch.device('cpu')
        optimal_workers = min(2, os.cpu_count() or 1)
        optimal_pin = False
        print(f"Hardware detected: {device.type.upper()}")
        print("Strategy: Moderate num_workers for CPU inference")
        
    print("\n[Scenario A] Standard Config: num_workers=0, pin_memory=False")
    bad_train_loader, _ = get_cifar_dataloaders(
        batch_size=128, num_workers=0, pin_memory=False
    )
    time_bad = simulate_training_epoch(bad_train_loader, device)
    print(f"Time taken (50 batches): {time_bad:.3f} seconds")

    print(f"\n[Scenario B] Hardware-Aware Config: num_workers={optimal_workers}, pin_memory={optimal_pin}")
    good_train_loader, _ = get_cifar_dataloaders(
        batch_size=128, num_workers=optimal_workers, pin_memory=optimal_pin
    )
    time_good = simulate_training_epoch(good_train_loader, device)
    print(f"Time taken (50 batches): {time_good:.3f} seconds")
    
    # Calculate difference
    if time_bad > time_good:
        improvement = (time_bad - time_good) / time_bad * 100
        print(f"\nResult: Hardware-aware config was {improvement:.1f}% faster!")
    else:
         print(f"\nResult: As expected for {device.type.upper()} architecture, the 'Standard Config' was optimal for small tests!")
    print("--------------------------------------------------------------------")


if __name__ == "__main__":
    # To test this file, run: python datasets/cifar_dataset.py
    run_dataloader_benchmark()
