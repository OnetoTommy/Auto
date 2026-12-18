"""Streamlit web app: speak into the microphone or upload a WAV file, get text back.

Run:  streamlit run app.py   then open http://localhost:8501
"""
import hashlib
import io
import os

import streamlit as st

from src.config import load_config
from src.inference import load_checkpoint_model, transcribe
from src.lm import build_beam_decoder, resolve_decoding

st.set_page_config(page_title="Speech to Text", page_icon="🎤", layout="centered")

CFG = load_config() if os.path.exists("config.yaml") else None
CKPT_DIR = os.environ.get("CHECKPOINT_DIR") or (CFG["paths"]["checkpoint_dir"] if CFG else "checkpoints")
MODEL_FILES = {"wav2vec 2.0": "wav2vec2_best.pt", "BiLSTM": "bilstm_best.pt", "Basic RNN": "rnn_best.pt"}


@st.cache_resource(show_spinner="Loading model...")
def get_model(path: str, mtime: float):
    """Loaded once per checkpoint file (mtime makes it reload after retraining)."""
    return load_checkpoint_model(path, "cpu")


def lm_settings(model_name: str):
    """Returns (settings, None) if beam search + LM can run here, else (None, reason)."""
    if CFG is None:
        return None, "config.yaml not found."
    try:
        import kenlm  # noqa: F401
        import pyctcdecode  # noqa: F401
    except ImportError:
        return None, "Install it with `pip install pyctcdecode https://github.com/kpu/kenlm/archive/master.zip`."
    try:
        return resolve_decoding(CFG, model_name, CFG["paths"]["results_dir"]), None
    except FileNotFoundError:
        return None, "Download the language model with `python -m src.prepare_lm`."


@st.cache_resource(show_spinner="Loading language model (first time only)...")
def get_beam_decoder(lm_path: str, alpha: float, beta: float, beam_width: int):
    return build_beam_decoder({"lm_path": lm_path, "alpha": alpha, "beta": beta, "beam_width": beam_width})


def plot_spectrogram(extractor, audio_bytes):
    import matplotlib.pyplot as plt

    if extractor.is_waveform:  # wav2vec 2.0 reads the raw waveform; show a Log-Mel view anyway
        from src.features import FeatureExtractor
        extractor = FeatureExtractor()
    feats = extractor(io.BytesIO(audio_bytes)).numpy().T  # (n_mels, time)
    fig, ax = plt.subplots(figsize=(8, 2.6))
    ax.imshow(feats, origin="lower", aspect="auto", cmap="magma")
    ax.set_xlabel("Frame (10 ms)")
    ax.set_ylabel("Mel bin")
    fig.tight_layout()
    return fig


st.title("🎤 Speech-to-Text")
st.caption("CTC models trained on 10 h of LibriSpeech. Speak or upload short English audio.")

available = {label: os.path.join(CKPT_DIR, f) for label, f in MODEL_FILES.items()
             if os.path.exists(os.path.join(CKPT_DIR, f))}
if not available:
    st.error(
        f"No trained model found in `{CKPT_DIR}/`.\n\n"
        "Train one with `python -m src.train --model bilstm`, or copy `bilstm_best.pt` / `rnn_best.pt` "
        "from Colab into that folder, then refresh this page."
    )
    st.stop()

st.session_state.setdefault("history", [])
st.session_state.setdefault("seen", {})  # input key -> (digest, text), so reruns don't re-transcribe

with st.sidebar:
    st.header("Settings")
    choice = st.selectbox("Model", list(available))
    ckpt_path = available[choice]
    model, extractor, ckpt = get_model(ckpt_path, os.path.getmtime(ckpt_path))
    st.caption(
        f"Best epoch {ckpt.get('epoch', '?')} · validation WER "
        f"{ckpt['valid_wer']:.1%} · {ckpt.get('num_params', 0):,} parameters"
        if ckpt.get("valid_wer") is not None else ""
    )
    settings, lm_reason = lm_settings(ckpt["model_name"])
    use_lm = st.toggle("Beam search + language model", value=settings is not None, disabled=settings is None,
                       help="Rescores the model's output with a LibriSpeech 3-gram word model. "
                            "Fixes many spelling mistakes; a little slower than greedy decoding.")
    if lm_reason:
        st.caption(f"Language model unavailable. {lm_reason}")
    decoder = (get_beam_decoder(settings["lm_path"], settings["alpha"], settings["beta"], settings["beam_width"])
               if use_lm and settings else None)
    mode = f"{choice} + LM" if decoder is not None else choice
    show_spec = st.toggle("Show Log-Mel spectrogram", value=False)
    if st.button("Clear history"):
        st.session_state.history = []
        st.session_state.seen = {}


def handle_audio(audio_bytes: bytes, key: str, icon: str):
    digest = hashlib.md5(audio_bytes + mode.encode()).hexdigest()
    seen = st.session_state.seen.get(key)
    if seen is None or seen[0] != digest:
        try:
            with st.spinner("Transcribing..."):
                text = transcribe(io.BytesIO(audio_bytes), model, extractor, decoder=decoder)
        except Exception as e:  # unreadable / unsupported audio
            st.error(f"Could not read this audio: {e}")
            return
        st.session_state.seen[key] = (digest, text)
        st.session_state.history.append((icon, mode, text))
    text = st.session_state.seen[key][1]
    if text:
        st.success(text)
    else:
        st.warning("No speech recognized. Try speaking louder or closer to the microphone.")
    if show_spec:
        st.pyplot(plot_spectrogram(extractor, audio_bytes))


live_tab, upload_tab = st.tabs(["🎤 Live Voice", "📁 Upload File"])

with live_tab:
    recording = st.audio_input("Click the mic, speak, then click again to stop")
    if recording is not None:
        handle_audio(recording.getvalue(), "mic", "🎤")

with upload_tab:
    uploaded = st.file_uploader("Upload a WAV file", type=["wav"])
    if uploaded is not None:
        st.audio(uploaded)
        handle_audio(uploaded.getvalue(), "upload", "📁")

if st.session_state.history:
    st.divider()
    st.subheader("History")
    for icon, model_name, text in reversed(st.session_state.history):
        st.markdown(f"{icon} **{model_name}** · {text or '_(no speech recognized)_'}")
