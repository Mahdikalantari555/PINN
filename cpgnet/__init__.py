"""CPGNet crop-identity-free, physics-guided vegetation state modeling."""
from .model import CPGNet, CPGNetOutput
from .physics import GrowthPhysics, PhysicsConfig
__all__ = ["CPGNet", "CPGNetOutput", "GrowthPhysics", "PhysicsConfig"]

from .data import prepare_multisensor_chunk
__all__.append("prepare_multisensor_chunk")

from .hls import extract_hls_pixel_chunk
__all__.append("extract_hls_pixel_chunk")

from .s1 import extract_s1_pixel_chunk
__all__.append("extract_s1_pixel_chunk")
