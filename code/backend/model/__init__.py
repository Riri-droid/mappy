"""
Model initialization and package exports
"""

from .detector import PavementMarkingDetector

# Alias for backwards compatibility
EnhancedPavementDetector = PavementMarkingDetector

__all__ = [
    'PavementMarkingDetector',
    'EnhancedPavementDetector',
]
