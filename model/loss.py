import torch
import torch.nn.functional as F
import torch.distributed as dist
from torch import nn

try:
    import torch.distributed.nn
    has_distributed = True
except ImportError:
    has_distributed = False


def is_dist_avail_and_initialized():
    """Check if distributed training is available and initialized."""
    if not dist.is_available():
        return False
    if not dist.is_initialized():
        return False
    return True


def get_world_size():
    """Get the number of processes in distributed training."""
    if not is_dist_avail_and_initialized():
        return 1
    return dist.get_world_size()


def get_rank():
    """Get the rank of the current process."""
    if not is_dist_avail_and_initialized():
        return 0
    return dist.get_rank()


def gather_features(
        image_features,
        text_features,
        local_loss=False,
        gather_with_grad=False,
        rank=0,
        world_size=1,
):
    """
    Gather image and text features from all distributed processes.
    Based on OpenCLIP's implementation for distributed contrastive learning.
    
    Args:
        image_features: (N, D) tensor of image features from local batch
        text_features: (N, D) tensor of text features from local batch
        local_loss: If True, only use local features for query side (memory efficient)
        gather_with_grad: If True, use torch.distributed.nn.all_gather which supports grad
        rank: Current process rank (global rank, not local)
        world_size: Total number of processes
        
    Returns:
        all_image_features: (N * world_size, D) gathered image features
        all_text_features: (N * world_size, D) gathered text features
    """
    assert has_distributed, 'torch.distributed did not import correctly, please use a PyTorch version with support.'
    
    if gather_with_grad:
        all_image_features = torch.cat(torch.distributed.nn.all_gather(image_features), dim=0)
        all_text_features = torch.cat(torch.distributed.nn.all_gather(text_features), dim=0)
    else:
        gathered_image_features = [torch.zeros_like(image_features) for _ in range(world_size)]
        gathered_text_features = [torch.zeros_like(text_features) for _ in range(world_size)]
        dist.all_gather(gathered_image_features, image_features)
        dist.all_gather(gathered_text_features, text_features)
        
        if not local_loss:
            # Replace local chunk with original tensor to preserve gradients
            gathered_image_features[rank] = image_features
            gathered_text_features[rank] = text_features
            
        all_image_features = torch.cat(gathered_image_features, dim=0)
        all_text_features = torch.cat(gathered_text_features, dim=0)

    return all_image_features, all_text_features


class ClipLoss(nn.Module):
    """
    Standard CLIP contrastive loss with distributed training support.
    Based on OpenCLIP's implementation with multi-positive extension.
    
    Computes bidirectional contrastive loss:
    - Image-to-text: For each image, find the matching text
    - Text-to-image: For each text, find the matching image
    
    With distributed training, features are gathered across all GPUs to enlarge
    the negative sample pool.
    
    Args:
        local_loss: If True, compute loss using local queries against global keys.
        gather_with_grad: If True, gradients flow through all gathered features.
        cache_labels: If True, cache ground truth labels for efficiency.
        rank: Current process global rank in distributed training.
        world_size: Total number of distributed processes.
    """

    def __init__(
            self,
            local_loss=False,
            gather_with_grad=False,
            cache_labels=False,
            rank=0,
            world_size=1,
    ):
        super().__init__()
        self.local_loss = local_loss
        self.gather_with_grad = gather_with_grad
        self.cache_labels = cache_labels
        self.rank = rank
        self.world_size = world_size

        self.prev_num_logits = 0
        self.labels = {}

    def get_ground_truth(self, device, num_logits) -> torch.Tensor:
        """Get ground truth labels for contrastive loss."""
        if self.prev_num_logits != num_logits or device not in self.labels:
            labels = torch.arange(num_logits, device=device, dtype=torch.long)
            if self.world_size > 1 and self.local_loss:
                labels = labels + num_logits * self.rank
            if self.cache_labels:
                self.labels[device] = labels
                self.prev_num_logits = num_logits
        else:
            labels = self.labels[device]
        return labels

    def get_logits(self, image_features, text_features, logit_scale):
        """Compute similarity logits between image and text features."""
        if self.world_size > 1:
            all_image_features, all_text_features = gather_features(
                image_features,
                text_features,
                local_loss=self.local_loss,
                gather_with_grad=self.gather_with_grad,
                rank=self.rank,
                world_size=self.world_size,
            )

            if self.local_loss:
                logits_per_image = logit_scale * image_features @ all_text_features.T
                logits_per_text = logit_scale * text_features @ all_image_features.T
            else:
                logits_per_image = logit_scale * all_image_features @ all_text_features.T
                logits_per_text = logits_per_image.T
        else:
            logits_per_image = logit_scale * image_features @ text_features.T
            logits_per_text = logit_scale * text_features @ image_features.T

        return logits_per_image, logits_per_text

    def forward(self, image_features, text_features, logit_scale):
        device = image_features.device
        logits_per_image, logits_per_text = self.get_logits(image_features, text_features, logit_scale)
        labels = self.get_ground_truth(device, logits_per_image.shape[0])

        total_loss = (
            F.cross_entropy(logits_per_image, labels) +
            F.cross_entropy(logits_per_text, labels)
        ) / 2

        return total_loss

