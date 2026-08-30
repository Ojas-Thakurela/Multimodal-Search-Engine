"""Streamlit UI for the Food101 multimodal search engine.

Run with:
    streamlit run app/streamlit_app.py
"""

import sys
from pathlib import Path

import streamlit as st
from PIL import Image

# Make src/ importable when run via `streamlit run app/streamlit_app.py`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from mmse.search import SearchEngine  # noqa: E402

DEFAULT_FINETUNED_DIR = Path(__file__).resolve().parent.parent / "models" / "clip-food101-finetuned"
DEFAULT_BASE_MODEL = "openai/clip-vit-base-patch32"
DEFAULT_INDEX = str(Path(__file__).resolve().parent.parent / "index" / "food101.index")
DEFAULT_META = str(Path(__file__).resolve().parent.parent / "index" / "food101_meta.json")

st.set_page_config(page_title="Food101 Multimodal Search", layout="wide")


@st.cache_resource
def get_engine(model_name: str, index_path: str, meta_path: str) -> SearchEngine:
    return SearchEngine.from_paths(model_name, index_path, meta_path)


def render_grid(results, columns=4):
    if not results:
        st.info("No results.")
        return
    cols = st.columns(columns)
    for i, r in enumerate(results):
        with cols[i % columns]:
            st.image(r["path"], caption=f"{r['label']} ({r['score']:.3f})", use_container_width=True)


st.title("Food101 Multimodal Search")

with st.sidebar:
    st.header("Settings")
    default_model = str(DEFAULT_FINETUNED_DIR) if DEFAULT_FINETUNED_DIR.exists() else DEFAULT_BASE_MODEL
    model_name = st.text_input("Model (hub id or local checkpoint dir)", value=default_model)
    index_path = st.text_input("FAISS index path", value=DEFAULT_INDEX)
    meta_path = st.text_input("Metadata path", value=DEFAULT_META)
    k = st.slider("Number of results (k)", min_value=4, max_value=30, value=12)

if not Path(index_path).exists() or not Path(meta_path).exists():
    st.warning(
        "No index found yet. Run `python -m mmse.build_index` first "
        "(see README for the full pipeline)."
    )
    st.stop()

try:
    engine = get_engine(model_name, index_path, meta_path)
except Exception as e:
    st.error(f"Failed to load model/index: {e}")
    st.stop()

tab_text, tab_image = st.tabs(["Text -> Image", "Image -> Text/Image"])

with tab_text:
    with st.form("text_search_form"):
        query = st.text_input("Search query", placeholder="e.g. sushi, chocolate cake")
        submitted = st.form_submit_button("Search")
    if submitted and query.strip():
        results = engine.search_by_text(query.strip(), k)
        render_grid(results)

with tab_image:
    uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    if uploaded is not None:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, caption="Uploaded image", width=300)

        st.subheader("Similar images")
        results = engine.search_by_image(image, k)
        render_grid(results)

        st.subheader("Best matching food categories (zero-shot)")
        predictions = engine.zero_shot_classify(image, top_k=5)
        st.bar_chart({label: prob for label, prob in predictions})
