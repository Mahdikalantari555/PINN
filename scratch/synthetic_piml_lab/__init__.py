"""CPU-first synthetic physics-informed remote-sensing research lab."""
from .simulator import GroundTruth, ObservationDataset, SimulationConfig, SyntheticBundle, generate_dataset
from .hls_observation import adapt_hls_scene

__all__ = [
    "GroundTruth", "ObservationDataset", "SimulationConfig", "SyntheticBundle",
    "generate_dataset", "adapt_hls_scene",
]
