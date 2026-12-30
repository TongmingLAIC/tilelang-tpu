"""Multi-head latent attention decode with compressed and rotary cache inputs."""
from .paged_device import run_mla as run

OPERATORS = {"mla_decode": run}
