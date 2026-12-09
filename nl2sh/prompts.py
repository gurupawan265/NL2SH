"""
Single source of truth for NL2SH Supervised Fine-Tuning (SFT) prompt definitions.
Ensures 100% prompt parity across dataset preparation, training, evaluation, and Qwen inference.
"""

from __future__ import annotations

from typing import Dict, List, Optional


SFT_SYSTEM_PROMPT = (
    "You are an expert Linux shell assistant. Your task is to translate natural "
    "language instructions into exact, executable Bash commands. Output only "
    "the command with no markdown, explanation, or preamble."
)


def build_sft_messages(
    instruction: str,
    command: Optional[str] = None,
    system_prompt: str = SFT_SYSTEM_PROMPT,
) -> List[Dict[str, str]]:
    """
    Construct Qwen2.5 ChatML message list for SFT training or inference.

    Args:
        instruction: Natural-language user instruction.
        command: Target Bash command (included during training; omit/None for inference).
        system_prompt: System prompt string (defaults to canonical SFT_SYSTEM_PROMPT).

    Returns:
        List of role/content message dicts ready for tokenizer.apply_chat_template().
    """
    messages: List[Dict[str, str]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": instruction.strip()},
    ]
    if command is not None:
        messages.append({"role": "assistant", "content": command.strip()})
    return messages
