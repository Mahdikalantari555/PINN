"""CPGNet crop-identity-free, physics-guided vegetation state modeling."""
from .model import CPGNet, CPGNetOutput
from .physics import GrowthPhysics, PhysicsConfig
__all__ = ["CPGNet", "CPGNetOutput", "GrowthPhysics", "PhysicsConfig"]
