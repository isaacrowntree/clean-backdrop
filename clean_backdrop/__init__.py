"""clean-backdrop: removes shadows, seams and marks from studio backdrops while keeping the subject.

Shadow lift + frequency separation (clean_backdrop.core) around a birefnet-portrait subject mask
(clean_backdrop.segment). Entry points: the `clean-backdrop` CLI (clean_backdrop.cli), the web UI
(clean_backdrop.web, or app.py) and the batch script (clean_backdrop.batch, or batch.py).
"""

__version__ = "3.1.0"
