"""Streaming SHA-256 on Python 3.8+, with the 3.11 fast path when available."""
import hashlib


def sha256_file(path, force_stream=False):
    with open(path, 'rb') as stream:
        if hasattr(hashlib, 'file_digest') and not force_stream:
            return hashlib.file_digest(stream, 'sha256').hexdigest()
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
        return digest.hexdigest()
