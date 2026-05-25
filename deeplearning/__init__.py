"""Deep-learning SR — versioned per training run.

Every train.py invocation creates a NEW immutable checkpoints/<model>/vN/ dir.
registry.json is the source of truth; default code resolves to 'latest' per model.
"""
