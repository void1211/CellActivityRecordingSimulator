"""Calculation utilities for spike amplitude scaling and distance calculations."""

from typing import List
import numpy as np


def calculate_scaled_spike_amplitude(
    spike_amp_list: List[float],
    distance: float,
    atten_time: float,
) -> List[float]:
    """Scale spike amplitudes based on distance and attenuation time.
    
    Args:
        spike_amp_list: List of spike amplitudes
        distance: Distance between unit and contact
        atten_time: Attenuation time constant
        
    Returns:
        List of scaled spike amplitudes
    """
    attenuation_factor = (distance / atten_time + 1) ** 2
    return [amp / attenuation_factor for amp in spike_amp_list]


def calculate_distance_two_objects(obj1, obj2) -> float:
    """Calculate Euclidean distance between two objects with x, y, z coordinates.
    
    Args:
        obj1: First object with x, y, z attributes
        obj2: Second object with x, y, z attributes
        
    Returns:
        Euclidean distance
        
    Raises:
        ValueError: If objects don't have required attributes
    """
    try:
        vx = obj1.x - obj2.x
        vy = obj1.y - obj2.y
        vz = obj1.z - obj2.z
        return np.sqrt(vx ** 2 + vy ** 2 + vz ** 2)
    except AttributeError:
        raise ValueError("Objects must have x, y, and z attributes")


def calculate_cosine_similarity(
    template1: List[float],
    template2: List[float],
) -> float:
    """Calculate cosine similarity between two templates.
    
    Args:
        template1: First template
        template2: Second template
        
    Returns:
        Cosine similarity value between -1.0 and 1.0
    """
    # Convert to numpy arrays
    t1 = np.array(template1)
    t2 = np.array(template2)

    # Normalize
    t1_norm = t1 / np.linalg.norm(t1)
    t2_norm = t2 / np.linalg.norm(t2)

    # Calculate cosine similarity
    similarity = np.dot(t1_norm, t2_norm)

    # Clamp to [-1.0, 1.0]
    return max(-1.0, min(1.0, similarity))
