"""Credentials are read from the environment; nothing is stored in the repository."""
import os

HF_TOKEN = os.environ.get("HF_TOKEN", "")
TABPFN_TOKEN = os.environ.get("TABPFN_TOKEN", "")
