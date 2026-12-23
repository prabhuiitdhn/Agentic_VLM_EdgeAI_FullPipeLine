"""mamoe = Multi-Agent Mixture-of-Experts.

A standalone teaching/research project: several specialised agents (experts) talk over a message bus,
a router decides who answers (sparse gating), an aggregator fuses answers and runs a structured debate when
they disagree, and a critic checks the final text. See docs/00_index.md.

It reuses the sibling `edgevlm` project READ-ONLY through mamoe/adapters.py (the only place that imports it).
"""

__version__ = "0.1.0"
