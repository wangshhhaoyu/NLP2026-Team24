"""Package initialisation.

The environment has no direct route to ``huggingface.co``, so every Hub
request must go through a mirror.  The endpoint has to be set *before*
``huggingface_hub`` is imported (it reads the variable once, at import time),
which is why it lives here rather than in :mod:`src.config`.
"""
import os

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "10")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
