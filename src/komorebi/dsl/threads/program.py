"""A class with threads made a program: checked when it is written, its report."""

from komorebi.dsl.threads.cut import cut_class
from komorebi.dsl.threads.owner import Owner
from komorebi.dsl.threads.report import report
from komorebi.errors import ProgramError

TAKEN = ("report", "run", "threads")  # a program's own names, which no state may take


def prepare(cls):
    """Checks the class's state and gives it `report()`; True when it has threads."""
    owner = Owner(cls)
    if not owner.threads:
        return False
    for name in owner.placed:
        if name in TAKEN:
            raise ProgramError(
                f"{cls.__name__}.{name}: program.{name} is the program's own; give the "
                "state another name"
            )
    cls.report = classmethod(lambda cls: report(cut_class(cls)))
    return True
