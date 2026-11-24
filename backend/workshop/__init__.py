"""Workshop simulation services."""

import os

# Spawned workers import Workshop before loading training and simulation modules.
if os.environ.get("WORKSHOP_RUNTIME_MANIFESTS"):
    from .runtime_install import activate

    activate()
