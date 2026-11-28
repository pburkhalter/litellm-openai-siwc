"""Use a ChatGPT plan from LiteLLM through OpenAI's "Sign in with ChatGPT" token sharing for open-source apps.

Unofficial; not affiliated with OpenAI or LiteLLM. Runtime: Python standard library only. Only
`litellm_openai_siwc.provider` imports LiteLLM.
"""

__version__ = "0.1.0"

#: LiteLLM provider name (`model: openai_siwc/<alias>`); must not be one of LiteLLM's built-in names.
PROVIDER = "openai_siwc"
