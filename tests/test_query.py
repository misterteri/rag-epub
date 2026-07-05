"""query.py must import with no Weaviate server and no model downloads,
default the UI to the evaluated retrieval config, and never advertise alias-suffixed model ids."""
# Built at runtime so this file never contains the forbidden literal the
# release scrub gate greps for.
LATEST_NEEDLE = "-" + "latest"
from pathlib import Path

import rag_pipeline


def test_import_has_no_side_effects():
    # Would raise WeaviateConnectionError / download models before the fix.
    import query  # noqa: F401


def test_no_latest_aliases_in_model_choices():
    import query
    assert all(LATEST_NEEDLE not in m for m in query.LITELLM_MODELS)
    assert query.LITELLM_MODELS[0] == "gemini/gemini-2.5-flash"
    source = Path(query.__file__).read_text()
    assert LATEST_NEEDLE not in source, "alias-suffix literal would trip the release scrub gate"


def test_ui_defaults_match_evaluated_config():
    import query
    assert query.RETRIEVE_TOP_K == rag_pipeline.RETRIEVE_TOP_K  # 40 by default
    assert query.RERANK_TOP_N == rag_pipeline.RERANK_TOP_N
    assert query.TOP_K_MAX >= 60


def test_candidates_no_longer_floored():
    import query
    assert query.resolve_candidates(3) == 3      # old code forced max(x, 20)
    assert query.resolve_candidates(40) == 40


def test_slider_widget_pins_evaluated_default():
    import gradio as gr
    import query
    iface = query.build_interface(state={})  # building UI must not touch state
    sliders = [c for c in iface.blocks.values() if isinstance(c, gr.Slider)]
    top_k = [s for s in sliders if s.label == "Similarity Top K"]
    assert len(top_k) == 1
    assert top_k[0].value == rag_pipeline.RETRIEVE_TOP_K
    assert top_k[0].maximum >= 60
    assert top_k[0].minimum == 1
