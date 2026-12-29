"""
Copy utilities for FiberNet core classes.

Provides deep copy functionality for safe object duplication.
"""

from copy import deepcopy
from typing import Optional
from .fiber import Fiber
from .material import Material
from .network import FiberNetwork, Crosslink


def copy_fiber(fiber: Fiber, new_id: Optional[int] = None) -> Fiber:
    """
    Create a deep copy of a Fiber object.
    
    Parameters
    ----------
    fiber : Fiber
        The fiber to copy.
    new_id : int, optional
        New fiber ID. If None, uses the original ID.
    
    Returns
    -------
    Fiber
        Deep copy of the fiber.
    """
    result = deepcopy(fiber)
    if new_id is not None:
        result.fiber_id = new_id
    return result


def copy_material(material: Material) -> Material:
    """
    Create a deep copy of a Material object.
    
    Parameters
    ----------
    material : Material
        The material to copy.
    
    Returns
    -------
    Material
        Deep copy of the material.
    """
    return deepcopy(material)


def copy_network(network: FiberNetwork) -> FiberNetwork:
    """
    Create a deep copy of a FiberNetwork object.
    
    Parameters
    ----------
    network : FiberNetwork
        The network to copy.
    
    Returns
    -------
    FiberNetwork
        Deep copy of the network with all fibers and crosslinks duplicated.
    """
    # One deepcopy memo preserves deliberately shared materials/crosslink
    # records inside the copy while detaching them from the original.
    return deepcopy(network)
