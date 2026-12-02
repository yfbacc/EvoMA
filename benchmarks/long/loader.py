from pathlib import Path

from benchmarks.bundle import case_ids, load_entities, pipeline_inputs

ROOT = Path(__file__).resolve().parent


def list_cases(root=None):
    return case_ids(root or ROOT)


def load_case(case_id, root=None):
    """Load state-0 entities and validate their reference images by SHA-256."""
    return load_entities(root or ROOT, case_id)


def longvideogen_inputs(case_id, root=None, language="en", interactive=False):
    """Build pipeline keyword arguments for one case in the selected language."""
    return pipeline_inputs(root or ROOT, case_id, language, interactive)
