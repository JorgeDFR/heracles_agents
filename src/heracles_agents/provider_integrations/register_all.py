from importlib import import_module

from .model_client_interfaces import AVAILABLE_PROVIDERS

for name, _ in AVAILABLE_PROVIDERS:
    import_module(f".{name}.{name}_agent_integration", __package__)
