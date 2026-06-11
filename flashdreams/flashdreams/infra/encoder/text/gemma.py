# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Gemma decoder text encoder used by SANA-style checkpoints."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import Tensor

from flashdreams.infra.encoder import Encoder, EncoderConfig


@dataclass(kw_only=True)
class GemmaPromptEmbeddings:
    """Text embeddings and masks for positive/negative prompts."""

    cond: Tensor
    cond_mask: Tensor
    uncond: Tensor
    uncond_mask: Tensor

    def to(self, device: torch.device | str) -> "GemmaPromptEmbeddings":
        """Move all tensors to ``device``."""
        return GemmaPromptEmbeddings(
            cond=self.cond.to(device),
            cond_mask=self.cond_mask.to(device),
            uncond=self.uncond.to(device),
            uncond_mask=self.uncond_mask.to(device),
        )


@dataclass(kw_only=True)
class GemmaTextEncoderConfig(EncoderConfig):
    """Config for a causal-LM Gemma decoder used as a text feature extractor."""

    _target: type["GemmaTextEncoder"] = field(default_factory=lambda: GemmaTextEncoder)

    model_path: str | Path
    model_max_length: int = 300
    chi_prompt: tuple[str, ...] = ()
    dtype: torch.dtype = torch.bfloat16


class GemmaTextEncoder(Encoder):
    """Encode prompts with ``AutoModelForCausalLM(...).get_decoder()``."""

    config: GemmaTextEncoderConfig

    def __init__(self, config: GemmaTextEncoderConfig) -> None:
        super().__init__(config)
        self.config = config
        from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

        model_path = str(Path(config.model_path).expanduser())
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.tokenizer.padding_side = "right"
        self.text_encoder = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=config.dtype,
        ).get_decoder()
        self.text_encoder.eval()
        self.requires_grad_(False)

    @property
    def device(self) -> torch.device:
        return next(self.text_encoder.parameters()).device

    def _encode_one(self, text: str, *, max_length: int) -> tuple[Tensor, Tensor]:
        tokens = self.tokenizer(
            [text],
            max_length=max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        ).to(self.device)
        embeddings = self.text_encoder(
            tokens.input_ids,
            tokens.attention_mask,
        )[0]
        return embeddings, tokens.attention_mask

    @torch.no_grad()
    def forward(
        self,
        prompt: str,
        negative_prompt: str = "",
    ) -> GemmaPromptEmbeddings:
        """Encode a positive prompt plus one unconditional/negative prompt."""
        max_length = int(self.config.model_max_length)
        chi_prompt = "\n".join(self.config.chi_prompt)
        if chi_prompt:
            prompt = chi_prompt + prompt
            max_length_all = len(self.tokenizer.encode(chi_prompt)) + max_length - 2
        else:
            max_length_all = max_length

        cond, cond_mask = self._encode_one(prompt, max_length=max_length_all)
        select_index = [0] + list(range(-max_length + 1, 0))
        cond = cond[:, None][:, :, select_index]
        cond_mask = cond_mask[:, select_index]

        uncond, uncond_mask = self._encode_one(
            negative_prompt,
            max_length=max_length,
        )
        return GemmaPromptEmbeddings(
            cond=cond,
            cond_mask=cond_mask,
            uncond=uncond[:, None],
            uncond_mask=uncond_mask,
        )
