
import json
import tempfile
import zipfile
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Dandelion Africa Activity Processor",
    page_icon="🌱",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading Whisper and GLiNER models (first run only)...")
def load_models():
    """Load ASR + NLP once per server process; Streamlit reruns this script on every click."""
    from src.asr import transcribe
    from src.nlp import gliner_system

    asr = transcribe.make_whisper(
        transcribe.resolve_default_model(device="auto"),
        "auto",
        transcribe.DEFAULT_BATCH_SIZE,
    )
    asr.load()
    nlp = gliner_system.GLiNERSystem()
    nlp._load_model()  # warm up now rather than on the first message
    return asr, nlp


st.title("🌱 Dandelion Africa Activity Processor")
st.write("Process community activity messages and audio recordings.")

# Warm the model cache on page load so the first "Process" click is fast.
try:
    load_models()
except Exception as exc:
    st.error(f"Model loading failed: {exc}")

mode = st.radio(
    "Choose input type",
    ["Text message", "Upload files"],
    horizontal=True,
)

text = ""
uploads = []

if mode == "Text message":
    text = st.text_area(
        "Enter a WhatsApp-style message",
        placeholder="We screened 28 women in Nakuru today.",
        height=140,
    )
else:
    uploads = st.file_uploader(
        "Upload audio or message files",
        # Mirrors src.pipeline.pipeline AUDIO_SUFFIXES / TEXT_SUFFIXES (not imported
        # here so the page loads without pulling in the ML stack).
        type=[
            "wav", "mp3", "mp4", "m4a", "aac", "mov", "webm", "opus", "ogg", "flac",
            "txt", "md", "json", "jsonl", "csv", "zip",
        ],
        accept_multiple_files=True,
    )

if st.button("Process", type="primary"):
    if mode == "Text message" and not text.strip():
        st.warning("Please enter a message first.")
    elif mode == "Upload files" and not uploads:
        st.warning("Please upload a file first.")
    else:
        try:
            from src.pipeline.pipeline import run_on_input

            asr, nlp = load_models()

            with tempfile.TemporaryDirectory() as tmp:
                workdir = Path(tmp)
                input_dir = workdir / "inputs"
                output_dir = workdir / "outputs"
                input_dir.mkdir()
                output_dir.mkdir()

                if mode == "Text message":
                    (input_dir / "message.txt").write_text(
                        text, encoding="utf-8"
                    )
                else:
                    for uploaded in uploads:
                        destination = input_dir / Path(uploaded.name).name
                        destination.write_bytes(uploaded.getvalue())
                        # The pipeline only unpacks a .zip passed directly, not one
                        # inside a folder, so extract archives here.
                        if destination.suffix.lower() == ".zip":
                            with zipfile.ZipFile(destination) as zf:
                                zf.extractall(input_dir / destination.stem)
                            destination.unlink()

                with st.spinner("Processing with the AI pipeline..."):
                    result = run_on_input(
                        input_dir, out_dir=output_dir, asr_backend=asr, nlp_system=nlp
                    )

                csv_path = output_dir / "outputs.csv"
                json_path = output_dir / "records.json"

                if csv_path.exists():
                    csv_data = csv_path.read_bytes()
                    st.subheader("Processed activity records")
                    st.dataframe(pd.read_csv(csv_path), use_container_width=True)
                    st.download_button(
                        "Download CSV",
                        csv_data,
                        "dandelion_results.csv",
                        "text/csv",
                    )

                if json_path.exists():
                    json_data = json_path.read_bytes()
                    st.subheader("Structured JSON output")
                    st.json(json.loads(json_data.decode("utf-8")))
                    st.download_button(
                        "Download JSON",
                        json_data,
                        "dandelion_results.json",
                        "application/json",
                    )

                if not csv_path.exists() and not json_path.exists():
                    st.warning(
                        f"No expected output files were found. Pipeline returned: {result}"
                    )

        except Exception as exc:
            st.error(f"Processing failed: {exc}")
