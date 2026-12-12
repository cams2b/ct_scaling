import torch.nn as nn


class cache_text_encoder(nn.Module):
    """
    Projection over a precomputed report embedding (Qwen3-Embedding-8B, cached per volume) into the
    shared space.
    """

    def __init__(self, embedding_dim, output_dim, proj_type="mlp"):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.output_dim = output_dim
        self.proj_type = proj_type

        if proj_type == "linear":
            self.proj = nn.Linear(embedding_dim, output_dim, bias=False)
        else:
            hidden_size = (embedding_dim + output_dim) // 2
            self.proj = nn.Sequential(nn.Linear(embedding_dim, hidden_size, bias=False),
                                      nn.GELU(),
                                      nn.Linear(hidden_size, output_dim, bias=False))

    def forward(self, x):
        return self.proj(x)
