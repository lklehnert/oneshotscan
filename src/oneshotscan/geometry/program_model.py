"""Image-conditioned causal prediction of discrete source-address programs."""

import torch
from torch import nn
from torch.nn import functional as functional

from oneshotscan.geometry.address_program import AddressProgramCodec


class ProgramDecoderBlock(nn.Module):
    def __init__(self, dimension, heads):
        super().__init__()
        self.dimension = dimension
        self.heads = heads
        self.head_dimension = dimension // heads
        self.self_norm = nn.LayerNorm(dimension)
        self.self_qkv = nn.Linear(dimension, 3 * dimension)
        self.self_output = nn.Linear(dimension, dimension)
        self.cross_norm = nn.LayerNorm(dimension)
        self.cross_query = nn.Linear(dimension, dimension)
        self.cross_kv = nn.Linear(dimension, 2 * dimension)
        self.cross_output = nn.Linear(dimension, dimension)
        self.feed_norm = nn.LayerNorm(dimension)
        self.feed_forward = nn.Sequential(
            nn.Linear(dimension, 4 * dimension),
            nn.GELU(),
            nn.Linear(4 * dimension, dimension),
        )

    def split_heads(self, values):
        batch, length, _ = values.shape
        return values.reshape(batch, length, self.heads, self.head_dimension).transpose(
            1, 2
        )

    def merge_heads(self, values):
        batch, _, length, _ = values.shape
        return values.transpose(1, 2).reshape(batch, length, self.dimension)

    def forward(self, values, memory):
        query, key, value = self.self_qkv(self.self_norm(values)).chunk(3, dim=-1)
        attended = functional.scaled_dot_product_attention(
            self.split_heads(query),
            self.split_heads(key),
            self.split_heads(value),
            dropout_p=0.0,
            is_causal=True,
        )
        values = values + self.self_output(self.merge_heads(attended))
        query = self.split_heads(self.cross_query(self.cross_norm(values)))
        key, value = self.cross_kv(memory).chunk(2, dim=-1)
        attended = functional.scaled_dot_product_attention(
            query, self.split_heads(key), self.split_heads(value), dropout_p=0.0
        )
        values = values + self.cross_output(self.merge_heads(attended))
        return values + self.feed_forward(self.feed_norm(values))

    def make_cache(self, memory, maximum_length):
        key, value = self.cross_kv(memory).chunk(2, dim=-1)
        key, value = self.split_heads(key), self.split_heads(value)
        shape = (memory.shape[0], self.heads, maximum_length, self.head_dimension)
        return {
            "key": torch.empty(shape, device=key.device, dtype=key.dtype),
            "value": torch.empty(shape, device=value.device, dtype=value.dtype),
            "cross_key": key,
            "cross_value": value,
        }

    def step(self, values, position, cache):
        query, key, value = self.self_qkv(self.self_norm(values)).chunk(3, dim=-1)
        query, key, value = map(self.split_heads, (query, key, value))
        cache["key"][:, :, position : position + 1] = key
        cache["value"][:, :, position : position + 1] = value
        attended = functional.scaled_dot_product_attention(
            query,
            cache["key"][:, :, : position + 1],
            cache["value"][:, :, : position + 1],
            dropout_p=0.0,
        )
        values = values + self.self_output(self.merge_heads(attended))
        query = self.split_heads(self.cross_query(self.cross_norm(values)))
        attended = functional.scaled_dot_product_attention(
            query, cache["cross_key"], cache["cross_value"], dropout_p=0.0
        )
        values = values + self.cross_output(self.merge_heads(attended))
        return values + self.feed_forward(self.feed_norm(values))


class AddressProgramModel(nn.Module):
    """Read RGB and emit a complete sampling program without a supplied prefix."""

    def __init__(
        self,
        material_hw=(17, 13),
        *,
        dimension=128,
        heads=4,
        decoder_layers=3,
        image_grid=16,
        image_side=256,
    ):
        super().__init__()
        self.codec = AddressProgramCodec(tuple(material_hw))

        if type(dimension) is not int or dimension < 32 or dimension % 8:
            raise ValueError("The model dimension must be a multiple of eight >= 32")

        if type(heads) is not int or heads < 1 or dimension % heads:
            raise ValueError("The attention head count must divide the model dimension")

        if type(decoder_layers) is not int or not 1 <= decoder_layers <= 16:
            raise ValueError("The decoder needs between one and sixteen layers")

        if type(image_grid) is not int or not 2 <= image_grid <= 64:
            raise ValueError("The image token grid side must be an integer in 2..64")

        if type(image_side) is not int or not 64 <= image_side <= 1024:
            raise ValueError("The input side must be an integer in 64..1024")

        if self.codec.sequence_length > 65536:
            raise ValueError("This decoder supports at most 65,536 program tokens")

        self.configuration = {
            "material_hw": list(material_hw),
            "dimension": dimension,
            "heads": heads,
            "decoder_layers": decoder_layers,
            "image_grid": image_grid,
            "image_side": image_side,
        }
        layers = []
        incoming = 3

        for outgoing in (32, 64, 96, dimension):
            layers.extend(
                (
                    nn.Conv2d(incoming, outgoing, 3, stride=2, padding=1),
                    nn.GroupNorm(8, outgoing),
                    nn.GELU(),
                )
            )
            incoming = outgoing

        self.image_features = nn.Sequential(*layers)
        self.image_pool = nn.AdaptiveAvgPool2d((image_grid, image_grid))
        self.image_position = nn.Parameter(
            torch.empty(1, image_grid * image_grid, dimension)
        )
        self.image_norm = nn.LayerNorm(dimension)
        self.token_embedding = nn.Embedding(self.codec.vocabulary_size, dimension)
        self.token_position = nn.Parameter(
            torch.empty(1, self.codec.sequence_length, dimension)
        )
        self.decoder = nn.ModuleList(
            [ProgramDecoderBlock(dimension, heads) for _ in range(decoder_layers)]
        )
        self.output_norm = nn.LayerNorm(dimension)
        self.output = nn.Linear(dimension, self.codec.vocabulary_size)
        self.grammar = tuple(int(token) for token in self.codec.forced_tokens())
        nn.init.normal_(self.image_position, std=0.02)
        nn.init.normal_(self.token_position, std=0.02)

    def encode_image(self, image):
        if image.ndim != 4 or image.shape[1] != 3 or min(image.shape[-2:]) < 32:
            raise ValueError(
                "Program prediction requires batched RGB images >= 32 pixels"
            )

        if not image.is_floating_point():
            raise ValueError("Program-model RGB must use floating-point values")

        features = self.image_pool(self.image_features(image))
        memory = features.flatten(2).transpose(1, 2)
        return self.image_norm(memory + self.image_position)

    def forward_tokens(self, memory, prefix):
        if prefix.ndim != 2 or prefix.dtype != torch.long:
            raise ValueError(
                "Training prefixes must be batched integer token sequences"
            )

        length = prefix.shape[1]

        if (
            not 1 <= length <= self.codec.sequence_length
            or prefix.shape[0] != memory.shape[0]
        ):
            raise ValueError("The program prefix has an incompatible length or batch")

        values = self.token_embedding(prefix) + self.token_position[:, :length]

        for block in self.decoder:
            values = block(values, memory)

        return self.output(self.output_norm(values))

    def forward(self, image, prefix):
        return self.forward_tokens(self.encode_image(image), prefix)

    def make_cache(self, memory):
        if torch.is_grad_enabled():
            raise ValueError("Cached decoding requires gradients disabled")

        return [
            block.make_cache(memory, self.codec.sequence_length)
            for block in self.decoder
        ]

    def decode_step(self, token, position, caches):
        if torch.is_grad_enabled() or not 0 <= position < self.codec.sequence_length:
            raise ValueError(
                "Cached decoding requires a valid position and disabled gradients"
            )

        values = (
            self.token_embedding(token)
            + self.token_position[:, position : position + 1]
        )

        for block, cache in zip(self.decoder, caches, strict=True):
            values = block.step(values, position, cache)

        return self.output(self.output_norm(values))

    @torch.inference_mode()
    def generate(self, image):
        memory = self.encode_image(image)
        caches = self.make_cache(memory)
        tokens = torch.zeros(
            (image.shape[0], self.codec.sequence_length),
            device=image.device,
            dtype=torch.long,
        )
        tokens[:, 0] = self.codec.START

        for position in range(self.codec.sequence_length - 1):
            logits = self.decode_step(
                tokens[:, position : position + 1], position, caches
            )
            forced = self.grammar[position + 1]

            if forced >= 0:
                tokens[:, position + 1] = forced
            else:
                tokens[:, position + 1] = logits[:, 0, :256].argmax(dim=-1)

        return tokens


def program_loss(logits, targets, predicted_byte_mask, *, ordinal_weight=0.0):
    if not 0 <= ordinal_weight <= 10:
        raise ValueError("The ordinal-cost weight must lie in 0..10")

    selected = logits[:, predicted_byte_mask, :256]
    expected = targets[:, predicted_byte_mask]
    cross_entropy = functional.cross_entropy(
        selected.reshape(-1, 256), expected.reshape(-1)
    )
    values = torch.arange(256, device=logits.device, dtype=selected.dtype)
    mean_byte = torch.sum(selected.softmax(dim=-1) * values, dim=-1)
    ordinal = torch.mean(((mean_byte - expected) / 255) ** 2)
    loss = cross_entropy + ordinal_weight * ordinal
    return loss, {
        "cross_entropy": cross_entropy.detach(),
        "ordinal_cost": ordinal.detach(),
    }
