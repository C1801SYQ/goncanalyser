"""Settings, the frame chain, sources and the worker threads.

Only `worker` imports Qt. `settings`, `pipeline` and `source` stay importable
without a QApplication. `settings` uses Qt to locate the config directory.
"""
