"""Versioned, local-only checkpoints. NEVER unpickle an untrusted checkpoint.

The whole object graph is serialized, including NumPy RNG states and the
physiological environment. Hashes detect accidental corruption, not malicious
content. Explicit trusted=True is mandatory for loading.
"""
from pathlib import Path
import hashlib
import json
import os
import pickle
import platform
import tempfile
import zipfile
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = 1


# Version-1 code dependencies. Unrelated future modules do not invalidate this schema.
SOURCE_FILES = ('src/architectures/__init__.py', 'src/architectures/_backbone.py', 'src/architectures/_complex_geometry.py', 'src/architectures/_context.py', 'src/architectures/_fractal_reference.py', 'src/architectures/_fractal_topology.py', 'src/architectures/_lifetime.py', 'src/architectures/_memory_encoding.py', 'src/architectures/_memory_rules.py', 'src/architectures/_multiscale.py', 'src/architectures/_navigation.py', 'src/architectures/_parallel.py', 'src/architectures/_perception.py', 'src/architectures/_physiology.py', 'src/architectures/_synapse.py', 'src/architectures/adam.py', 'src/architectures/aeon.py', 'src/architectures/chronos.py', 'src/architectures/equinox.py', 'src/architectures/equinox_s.py', 'src/architectures/fracta.py', 'src/architectures/nexus.py', 'src/architectures/rate_s.py', 'src/architectures/registry.py', 'src/architectures/trinity.py', 'src/checkpointing/__init__.py', 'src/checkpointing/checkpoint.py', 'src/environment/eden.py', 'src/environment/eden_life.py', 'src/geometry/fractal.py', 'src/networks/adam.py', 'src/networks/adam_continuous.py', 'src/networks/recurrent.py', 'src/networks/refractory.py', 'src/synapses/trace_stdp.py')

def source_hash():
    h = hashlib.sha256()
    for name in SOURCE_FILES:
        path = ROOT / name
        h.update(name.encode() + b"\0")
        h.update(path.read_bytes())
    return h.hexdigest()

def state_digest(obj):
    """Digest the serialized complete state (same runtime/version)."""
    return hashlib.sha256(pickle.dumps(obj, protocol=5)).hexdigest()


def save(obj, path, *, label=None):
    from src.architectures.aeon import AEON
    from src.architectures.trinity import Trinity
    from src.architectures.adam import ADAM
    if not isinstance(obj, (AEON, Trinity, ADAM)):
        raise TypeError('Checkpoint requires a consolidated AEON, TRINITY or ADAM object')
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = pickle.dumps(obj, protocol=5)
    metadata = {'schema': SCHEMA, 'class': type(obj).__module__ + '.' + type(obj).__name__,
                'label': label, 'source_sha256': source_hash(),
                'payload_sha256': hashlib.sha256(payload).hexdigest(),
                'python': platform.python_version(), 'numpy': np.__version__}
    fd, name = tempfile.mkstemp(dir=path.parent, suffix='.tmp')
    os.close(fd)
    try:
        with zipfile.ZipFile(name, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr('metadata.json', json.dumps(metadata, indent=2))
            archive.writestr('state.pkl', payload)
        # Atomic no-overwrite commit on the same filesystem.
        os.link(name, path)
    finally:
        Path(name).unlink(missing_ok=True)
    return metadata


def load(path, *, trusted=False):
    if not trusted:
        raise ValueError('Only load locally created trusted checkpoints; pass trusted=True explicitly.')
    with zipfile.ZipFile(path) as archive:
        if sorted(archive.namelist()) != ['metadata.json', 'state.pkl']:
            raise ValueError('Unexpected checkpoint members')
        meta = json.loads(archive.read('metadata.json'))
        if meta['schema'] != SCHEMA:
            raise ValueError('Unsupported checkpoint schema')
        if meta['source_sha256'] != source_hash():
            raise ValueError('Source version differs; do not silently restore incompatible state')
        if meta['python'] != platform.python_version() or meta['numpy'] != np.__version__:
            raise ValueError('Runtime version differs; reproduce the original environment')
        payload = archive.read('state.pkl')
        if hashlib.sha256(payload).hexdigest() != meta['payload_sha256']:
            raise ValueError('Checkpoint payload checksum mismatch')
    obj = pickle.loads(payload)
    if type(obj).__module__ + '.' + type(obj).__name__ != meta['class']:
        raise ValueError('Unexpected restored object class')
    return obj
