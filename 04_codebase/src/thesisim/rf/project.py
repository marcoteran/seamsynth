"""S1 RF configuration independent of survey generation or pedestrian execution."""

from pathlib import Path

from thesisim.core.config import load_config
from thesisim.rf.config import PropagationConfig, default_propagation
from thesisim.rf.placement import RadioLayout, default_layout
from thesisim.rf.stochastic import RFNoiseConfig, ReceiverProfile, default_noise
from thesisim.world.composition import WorldProject
from thesisim.world.project import load_world_project


class RFProject(WorldProject):
    """Saved world, transmitter placement, propagation and receiver/noise settings."""

    radios: RadioLayout
    propagation: PropagationConfig
    rf_noise: RFNoiseConfig
    receiver: ReceiverProfile


def load_rf_project(path: Path | None = None) -> RFProject:
    """Load explicit YAML or compose shipped E0 defaults without generating data."""
    if path is not None:
        return load_config(path, RFProject)
    noise, receiver = default_noise()
    return RFProject(
        **load_world_project().model_dump(),
        radios=default_layout(),
        propagation=default_propagation(),
        rf_noise=noise,
        receiver=receiver,
    )
