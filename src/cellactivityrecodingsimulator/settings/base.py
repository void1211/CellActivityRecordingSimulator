"""Base settings class."""


class BaseSettings:
    """Base class for settings sections."""
    
    def __init__(self, data: dict = None) -> None:
        """Initialize base settings.
        
        Args:
            data: Settings data dictionary
        """
        self.data = data

    def to_dict(self) -> dict:
        """Convert to dictionary.
        
        Returns:
            Settings dictionary
        """
        return self.data

    def validate(self) -> list[str]:
        """Validate settings.
        
        Returns:
            List of error messages (empty if valid)
        """
        if isinstance(self.data, dict):
            return []
        else:
            return ["Invalid data type"]
