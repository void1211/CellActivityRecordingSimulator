"""Base object class for spatial entities."""

from typing import List


class BaseObject:
    """Base class for objects with 3D spatial coordinates.
    
    Attributes:
        x: X coordinate (float)
        y: Y coordinate (float)
        z: Z coordinate (float)
    """
    
    def __init__(self, x: float = 0.0, y: float = 0.0, z: float = 0.0) -> None:
        """Initialize base object with spatial coordinates.
        
        Args:
            x: X coordinate
            y: Y coordinate
            z: Z coordinate
        """
        self.x = x
        self.y = y
        self.z = z

    def __str__(self) -> str:
        return f"BaseObject[{self.x}, {self.y}, {self.z}]"

    def __repr__(self) -> str:
        return self.__str__()

    def set_position(self, x: float, y: float, z: float = 0.0) -> None:
        """Set the position of the object.
        
        Args:
            x: X coordinate
            y: Y coordinate
            z: Z coordinate
        """
        self.x = x
        self.y = y
        self.z = z

    def get_position(self) -> List[float]:
        """Get the position as a list.
        
        Returns:
            List of [x, y, z] coordinates
        """
        return [self.x, self.y, self.z]
