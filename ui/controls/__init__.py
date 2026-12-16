"""The five control tabs, one module each. Tab order matches the menu bar."""

from .adjust import AdjustTab
from .globals import GlobalTab
from .local import LocalTab
from .motion import MotionTab
from .structures import StructuresTab

__all__ = ["AdjustTab", "GlobalTab", "LocalTab", "MotionTab", "StructuresTab"]

# Tab order in the controls panel.
TABS = (AdjustTab, GlobalTab, LocalTab, StructuresTab, MotionTab)
