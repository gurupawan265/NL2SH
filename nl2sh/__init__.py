"""
NL2SH shared package for canonical prompt definitions and core utilities.
"""

from .prompts import SFT_SYSTEM_PROMPT, build_sft_messages

__all__ = ["SFT_SYSTEM_PROMPT", "build_sft_messages"]
