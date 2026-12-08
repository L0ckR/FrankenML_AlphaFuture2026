"""Offline Qwen-reference request admission, distinct from API token spending.

The response allowance is a client reservation, not a server generation limit.
The hosting service may use a different chat template; its additional text is
covered by a conservative allowance rather than claimed as exactly tokenized.
"""
from __future__ import annotations

from dataclasses import dataclass
import os


def _integer(name, default, minimum, maximum):
    try:
        value = int(os.environ.get(name, default))
    except (TypeError, ValueError):
        value = default
    return max(minimum, min(maximum, value))


@dataclass(frozen=True)
class ContextBudget:
    window_tokens: int = 65536
    reply_reserve_tokens: int = 8192
    template_overhead_tokens: int = 1024
    packing_slack_tokens: int = 1024
    explicit_char_cap: int | None = None

    @classmethod
    def from_env(cls):
        window = _integer("FRANKEN_LLM_CONTEXT_TOKENS", 65536, 4096, 1048576)
        return cls(window_tokens=window,
            reply_reserve_tokens=_integer("FRANKEN_LLM_REPLY_RESERVE_TOKENS", 8192, 1024, window-2048),
            explicit_char_cap=(_integer("FRANKEN_LLM_CONTEXT_CHARS", 1000000, 8000, 1000000)
                               if "FRANKEN_LLM_CONTEXT_CHARS" in os.environ else None))

    def assess(self, system, content, *, packing=False):
        from frankenml_qwen_tokens import count_details
        system_count, content_count = count_details(system), count_details(content)
        text_tokens = system_count["tokens"] + content_count["tokens"]
        slack = self.packing_slack_tokens if packing else 0
        total = text_tokens + self.template_overhead_tokens + self.reply_reserve_tokens + slack
        exact = system_count.get("exact", False) and content_count.get("exact", False)
        return {"fits": total <= self.window_tokens,
            "window_tokens": self.window_tokens, "system_tokens": system_count["tokens"],
            "content_tokens": content_count["tokens"],
            "input_tokens": text_tokens + self.template_overhead_tokens,
            "template_overhead_reserved_tokens": self.template_overhead_tokens,
            "reserved_response_tokens": self.reply_reserve_tokens,
            "packing_slack_tokens": slack, "total_budgeted_tokens": total,
            "token_count_method": "qwen3.8_reference_bpe" if exact else "qwen3.8_reference_with_utf8_upper_bound",
            "text_token_count_exact_for_reference": exact,
            "server_template_exact": False, "server_output_limit_set": False}

    def payload_char_limit(self, system):
        # This is only an initial packing size. Every packed request is then
        # measured using BPE; four characters per token is never an admission.
        empty = self.assess(system, "", packing=True)
        available = max(0, self.window_tokens-empty["total_budgeted_tokens"])
        initial = max(8000, min(1000000, 4*available))
        return min(initial, self.explicit_char_cap) if self.explicit_char_cap is not None else initial

    def summary(self):
        return {"window_tokens": self.window_tokens, "reply_reserve_tokens": self.reply_reserve_tokens,
            "template_overhead_reserved_tokens": self.template_overhead_tokens,
            "explicit_payload_char_cap": self.explicit_char_cap,
            "tokenizer_reference": "Qwen/Qwen3.8-27B", "runtime_downloads": False,
            "server_output_limit_set": False,
            "scope": "Client admission in Qwen-reference tokens; hosting template/output and other model tokenizers may differ."}
