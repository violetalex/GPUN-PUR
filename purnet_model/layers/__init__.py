"""
物理计算层模块
"""

from .transmissibility import (
    TransmissibilityConv3d,
    FullTransmissibilityCalculator
)

from .pressure_solver import (
    PressureEquationSolver,
    MultiPhasePressureSolver
)

from .velocity import (
    VelocityConv3d,
    VelocityCalculatorWithGravity,
    VelocityPostProcessor
)

from .saturation import (
    SaturationConv3d,
    ImplicitSaturationSolver,
    AdaptiveSaturationUpdater
)

from .boundary import (
    BoundaryConditionLayer,
    WellBoundaryCondition,
    DynamicBoundaryCondition
)

from .calculation import (
    ReservoirCalculationLayer,
    MultiStepCalculationLayer
)

__all__ = [
    # Transmissibility
    'TransmissibilityConv3d',
    'FullTransmissibilityCalculator',
    
    # Pressure Solver
    'PressureEquationSolver',
    'MultiPhasePressureSolver',
    
    # Velocity
    'VelocityConv3d',
    'VelocityCalculatorWithGravity',
    'VelocityPostProcessor',
    
    # Saturation
    'SaturationConv3d',
    'ImplicitSaturationSolver',
    'AdaptiveSaturationUpdater',
    
    # Boundary
    'BoundaryConditionLayer',
    'WellBoundaryCondition',
    'DynamicBoundaryCondition',
    
    # Calculation
    'ReservoirCalculationLayer',
    'MultiStepCalculationLayer',
]
