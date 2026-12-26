"""Keeps the parsed contents of recently viewed files in memory. Callers share the objects and must not change them.

shortcut: the budget counts the bytes of the source files, and the objects take up to about 9 times as much memory.
Each server process has its own cache, and a deleted dataset stays in it until it is evicted. Measure the objects or
share the cache when memory runs short or many processes parse the same files.
"""
import threading
from collections import OrderedDict

from django.conf import settings

_lock = threading.Lock()
_entries = OrderedDict()  # {key: (file size, parsed contents)}, least recently used first


def get_or_parse(key, size, parse):
    """The cached contents under key, or those that parse() returns. size is that of the file in bytes."""
    with _lock:
        if key in _entries:
            _entries.move_to_end(key)
            return _entries[key][1]
    contents = parse()  # Without the lock, so requests for other files do not wait
    if size <= settings.PARSED_FILES_MAX_BYTES:
        with _lock:
            _entries[key] = size, contents
            _entries.move_to_end(key)
            while sum(size for size, _ in _entries.values()) > settings.PARSED_FILES_MAX_BYTES:
                _entries.popitem(last=False)
    return contents


def clear():
    with _lock:
        _entries.clear()
