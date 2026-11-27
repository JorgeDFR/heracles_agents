from importlib import import_module
from importlib.util import find_spec
from typing import Union

# Provider SDKs are optional extras. Hugging Face uses the standard library.
_PROVIDERS = (
    ("openai", "openai", "OpenaiClientConfig"),
    ("anthropic", "anthropic", "AnthropicClientConfig"),
    ("ollama", "ollama", "OllamaClientConfig"),
    ("huggingface", None, "HuggingFaceClientConfig"),
    ("bedrock", "boto3", "BedrockClientConfig"),
    ("openrouter", "openrouter", "OpenRouterClientConfig"),
)

AVAILABLE_PROVIDERS = tuple(
    (name, client) for name, sdk, client in _PROVIDERS
    if sdk is None or find_spec(sdk) is not None
)

ModelInterfaceConfigType = Union[tuple(
    getattr(import_module(f".{name}.{name}_client", __package__), client)
    for name, client in AVAILABLE_PROVIDERS
)]


def get_client_union_type():
    return ModelInterfaceConfigType
