# black_hole.py
from dataclasses import dataclass

@dataclass
class BlackHole:
    M: float = 1.0
    enable_disk: bool = True
    r_disk_in: float = 2.1
    r_disk_out: float = 10.0
    r_escape: float = 70.0  # tighter for speed

    @property
    def r_h(self) -> float:
        return 2.0 * self.M

    def to_tuple(self):
        return (float(self.M), float(self.r_h), bool(self.enable_disk),
                float(self.r_disk_in), float(self.r_disk_out), float(self.r_escape))
