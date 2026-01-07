"""ECG signal digitization modules."""

from .digitize_leads import SimpleECGDigitizer, process_directory

__all__ = [
    'SimpleECGDigitizer',
    'process_directory',
]

