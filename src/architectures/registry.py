"""Canonical architecture IDs. Historical mode strings are not globally replaced."""
from dataclasses import dataclass

@dataclass(frozen=True)
class Architecture:
    name: str
    module: str
    origin: str
    legacy_ids: tuple[str, ...]

ARCHITECTURES = (
    Architecture('NEXUS','nexus','COMPLEXUS-0001',('NEXUS', 'random_slow')),
    Architecture('FRACTA','fracta','COMPLEXUS-0001',('FRACTA', 'fractal_slow')),
    Architecture('EQUINOX','equinox','COMPLEXUS-0002',('PHASE_mean',)),
    Architecture('EQUINOX-S','equinox_s','MEMORIA-0002/0003',('EQUINOX-S32','EQUINOX-S63')),
    Architecture('RATE-S','rate_s','MEMORIA-0002/0003; PREDICTION-0001',('RATE-S63',)),
    Architecture('CHRONOS-128','chronos','CHIMERA-0002',('ROT-M128','CHRONOS')),
    Architecture('TRINITY','trinity','PREDICTION-0001/0002/0003/0003B',('TRINITY_v1','TRINITY_serial','TRINITY_gated','CE_quadratic128')),
    Architecture('ADAM v0.6','adam','EDEN-0005C',('ADAM_V06',)),
    Architecture('AEON','aeon','EDEN-0006B',('ADAM_TRINITY','ADAM–TRINITY')),
)

def resolve(name):
    for entry in ARCHITECTURES:
        if name == entry.name or name in entry.legacy_ids:
            return entry
    raise KeyError(name)
