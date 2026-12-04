import pandas as pd

class Spectrum(pd.DataFrame):
    # This list contains the names of custom attributes to propagate
    _metadata = ["metadata"]

    def __init__(self, data=None, metadata=None, *args, **kwargs):
        super().__init__(data, *args, **kwargs)
        # Initialize the metadata attribute
        # If no metadata is provided, we default to an empty Series
        self.metadata = metadata if metadata is not None else pd.Series(dtype='object')

    @property
    def _constructor(self):
        """This ensures that operations like slicing return a Spectrum object."""
        return Spectrum
