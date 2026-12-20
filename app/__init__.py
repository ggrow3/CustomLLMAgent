"""Tri-mode local-first agent system."""

import os

# PydanticAI prints a banner and checks for updates over the network by
# default. Neither belongs in a local-first tool, so both are switched off
# before the library is imported anywhere.
os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
os.environ.setdefault("PYDANTIC_AI_NO_VERSION_CHECK", "1")
