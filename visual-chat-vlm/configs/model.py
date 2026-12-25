from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class ModelConfig:
    name: str

    # Tokenizer
    vocab_size: int = 32768

    # Language decoder
    dim: int = 1536
    num_layers: int = 33
    num_heads: int = 24
    num_kv_heads: int = 8
    hidden_dim: int = 4096

    max_seq_len: int = 4096
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    dropout: float = 0.0

    # Vision encoder
    image_size: int = 224
    patch_size: int = 16
    vision_dim: int = 768
    vision_layers: int = 16
    vision_heads: int = 12
    vision_mlp_ratio: int = 4

    # Architecture options
    tie_embeddings: bool = True
    gradient_checkpointing: bool = True

    # Scaling target
    tokens_per_parameter: float = 20.0

    def __post_init__(self):
        assert self.dim % self.num_heads == 0
        assert self.num_heads % self.num_kv_heads == 0
        assert self.vision_dim % self.vision_heads == 0
        assert self.image_size % self.patch_size == 0
        assert self.head_dim % 2 == 0

    @property
    def head_dim(self):
        return self.dim // self.num_heads

    @property
    def num_patches(self):
        return (self.image_size // self.patch_size) ** 2

    @property
    def language_parameters(self):
        d = self.dim
        kv_dim = self.num_kv_heads * self.head_dim

        embeddings = self.vocab_size * d

        attention = (
            d * d
            + d * kv_dim
            + d * kv_dim
            + d * d
        )

        swiglu = 3 * d * self.hidden_dim
        norms = 2 * d

        blocks = self.num_layers * (
            attention + swiglu + norms
        )

        final_norm = d

        output = (
            0 if self.tie_embeddings
            else self.vocab_size * d
        )

        return embeddings + blocks + final_norm + output

    @property
    def vision_parameters(self):
        d = self.vision_dim

        patch_projection = (
            3 * self.patch_size**2 * d
        )

        positional_embeddings = self.num_patches * d

        attention = 4 * d * d

        mlp = (
            2 * d * d * self.vision_mlp_ratio
        )

        # Two LayerNorms with weight and bias
        norms = 4 * d

        blocks = self.vision_layers * (
            attention + mlp + norms
        )

        final_norm = 2 * d

        return (
            patch_projection
            + positional_embeddings
            + blocks
            + final_norm
        )

    @property
    def projector_parameters(self):
        return (
            self.vision_dim * self.dim
            + self.dim * self.dim
        )

    @property
    def total_parameters(self):
        return (
            self.language_parameters
            + self.vision_parameters
            + self.projector_parameters
        )

    @property
    def target_tokens(self):
        return int(
            self.language_parameters
            * self.tokens_per_parameter
        )

    def to_dict(self):
        return asdict(self)

    def summary(self):
        print(f"\nModel: {self.name}")
        print("=" * 55)
        print(f"Language:  {self.language_parameters:,}")
        print(f"Vision:    {self.vision_parameters:,}")
        print(f"Projector: {self.projector_parameters:,}")
        print(f"Total:     {self.total_parameters:,}")
        print(f"Tokens:    {self.target_tokens:,}")
        print(f"Context:   {self.max_seq_len:,}")
        print(f"Patches:   {self.num_patches:,}")
        print("=" * 55)


MODEL_CONFIGS = {
    "300m": ModelConfig(
        name="visual-chat-vlm-300m",
        dim=1024,
        num_layers=20,
        num_heads=16,
        num_kv_heads=4,
        hidden_dim=2816,
        vision_dim=512,
        vision_layers=12,
        vision_heads=8,
    ),

    "600m": ModelConfig(
        name="visual-chat-vlm-600m",
        dim=1280,
        num_layers=28,
        num_heads=20,
        num_kv_heads=5,
        hidden_dim=3456,
        vision_dim=640,
        vision_layers=14,
        vision_heads=10,
    ),

    "1b": ModelConfig(
        name="visual-chat-vlm-1b",
    ),
}


def get_model_config(size="1b"):
    if size not in MODEL_CONFIGS:
        raise ValueError(
            f"Unknown model size {size}. "
            f"Available: {list(MODEL_CONFIGS)}"
        )

    return MODEL_CONFIGS[size]