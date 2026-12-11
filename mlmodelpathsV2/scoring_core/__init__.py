"""Scoring-period children of the 12 mlmodelpathsV2 parents (x.yz2 = 15, x.yz3 = 10, x.yz4 = 5 minutes).

Each child is its parent with ONE change: early stopping and the reported test scores use N-minute clock
periods instead of 30-minute ones. The three children of a parent are trained together (one training per
fold, each child keeps the trees up to its own early-stopping point). See README.md.

Nothing in core/, rolling_core/ or the parent folders is modified.
"""
