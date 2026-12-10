"""CPU-first synthetic physics-informed remote-sensing research lab."""
from .simulator import GroundTruth, ObservationDataset, SimulationConfig, SyntheticBundle, generate_dataset
__all__ = ["GroundTruth", "ObservationDataset", "SimulationConfig", "SyntheticBundle", "generate_dataset"]
