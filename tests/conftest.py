import torch

torch.set_num_threads(1)  # tiny batches: more threads only add contention
