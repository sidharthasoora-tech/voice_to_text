
import os
import tempfile
import streamlit as st
from faster_whisper import WhisperModel

# PAGE CONFIG
st.set_page_config(
    page_title="Voice to Text",
    page_icon="🎙️",
    layout="centered"
)

# LANGUAGES
LANGUAGES = {
    "Auto Detect": None,
    "English": "en",
    "Hindi": "hi",
    "Telugu": "te",
    "Tamil": "ta",
    "Bengali": "bn",
    "Marathi": "mr",
    "Kannada": "kn",
    "Malayalam": "ml",
    "Gujarati": "gu",
    "Urdu": "ur",
    "French": "fr",
    "Spanish": "es",
    "German": "de",
    "Japanese": "ja"
}

# SESSION STATE
if "result" not in st.session_state:
    st.session_state.result = None

if "widget_key" not in st.session_state:
    st.session_state.widget_key = 0


def clear_audio():
    st.session_state.result = None
    st.session_state.widget_key += 1


# LOAD MODEL
@st.cache_resource(show_spinner=False)
def load_model(size):
    return WhisperModel(
        size,
        device="cpu",
        compute_type="int8"
    )


# TIME FORMAT
def format_time(seconds):
    ms = round(seconds * 1000)

    hours, ms = divmod(ms, 3600000)
    minutes, ms = divmod(ms, 60000)
    seconds, ms = divmod(ms, 1000)

    return f"{hours:02}:{minutes:02}:{seconds:02},{ms:03}"


# CREATE SRT
def create_srt(segments):
    lines = []

    for i, seg in enumerate(segments, 1):
        lines.append(
            f"{i}\n"
            f"{format_time(seg['start'])} --> "
            f"{format_time(seg['end'])}\n"
            f"{seg['text']}\n"
        )

    return "\n".join(lines)


# SIDEBAR
st.sidebar.title("Settings")

model_size = st.sidebar.selectbox(
    "Model Size",
    ["tiny", "base", "small", "medium"],
    index=0
)

language = st.sidebar.selectbox(
    "Language",
    list(LANGUAGES.keys())
)

task = st.sidebar.radio(
    "Task",
    ["Transcribe", "Translate to English"]
)

# MAIN PAGE
st.title("🎙️ Voice to Text Converter")

st.write(
    "Upload an audio file or record your voice "
    "to convert speech into text."
)

st.divider()

# AUDIO INPUT
upload_tab, record_tab = st.tabs(
    ["📁 Upload Audio", "🎤 Record Audio"]
)

audio = None
key = st.session_state.widget_key

with upload_tab:
    uploaded = st.file_uploader(
        "Choose audio file",
        type=["mp3", "wav", "m4a", "ogg", "flac", "webm", "mp4"],
        key=f"upload_{key}"
    )

    if uploaded is not None:
        audio = uploaded

with record_tab:
    recorded = st.audio_input(
        "Record your voice",
        key=f"record_{key}"
    )

    if recorded is not None:
        audio = recorded


# PROCESS AUDIO
if audio is not None:

    audio_bytes = audio.getvalue()

    st.audio(audio_bytes)

    # Use the actual bytes to identify the selected audio
    import hashlib
    audio_id = hashlib.sha256(audio_bytes).hexdigest()

    col1, col2 = st.columns(2)

    with col1:
        convert = st.button(
            "📝 Convert to Text",
            type="primary",
            use_container_width=True
        )

    with col2:
        st.button(
            "🗑️ Clear Audio",
            on_click=clear_audio,
            use_container_width=True
        )

    if convert:

        temp_path = None

        try:
            # Save audio temporarily
            suffix = os.path.splitext(
                getattr(audio, "name", "")
            )[1] or ".wav"

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=suffix
            ) as temp:

                temp.write(audio_bytes)
                temp_path = temp.name

            with st.spinner(
                "Loading Whisper model and transcribing..."
            ):

                model = load_model(model_size)

                segments_iterator, info = model.transcribe(
                    temp_path,
                    language=LANGUAGES[language],
                    task=(
                        "translate"
                        if task == "Translate to English"
                        else "transcribe"
                    ),
                    beam_size=5,
                    vad_filter=True
                )

                segments = []

                for segment in segments_iterator:
                    segments.append({
                        "start": segment.start,
                        "end": segment.end,
                        "text": segment.text.strip()
                    })

                transcript = " ".join(
                    item["text"] for item in segments
                )

                if not transcript.strip():
                    st.warning(
                        "No speech detected. Please try another audio file."
                    )
                    st.session_state.result = None

                else:
                    st.session_state.result = {
                        "audio_id": audio_id,
                        "text": transcript,
                        "segments": segments,
                        "language": info.language,
                        "probability": info.language_probability,
                        "duration": info.duration
                    }

        except Exception as error:
            st.error(f"Transcription error: {error}")

            with st.expander("View detailed error"):
                st.exception(error)

        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

    # DISPLAY RESULT
    result = st.session_state.result

    if result and result["audio_id"] == audio_id:

        st.divider()

        st.success(
            f"Language: {result['language']} | "
            f"Confidence: {result['probability'] * 100:.1f}%"
        )

        st.write(
            f"Duration: {result['duration']:.2f} seconds"
        )

        st.subheader("📝 Transcript")

        st.text_area(
            "Converted Text",
            value=result["text"],
            height=220
        )

        with st.expander("View Timestamps"):
            for seg in result["segments"]:
                st.write(
                    f"{seg['start']:.2f}s - "
                    f"{seg['end']:.2f}s: {seg['text']}"
                )

        st.subheader("Download Transcript")

        c1, c2 = st.columns(2)

        with c1:
            st.download_button(
                "⬇️ Download TXT",
                data=result["text"],
                file_name="transcript.txt",
                mime="text/plain",
                use_container_width=True
            )

        with c2:
            st.download_button(
                "⬇️ Download SRT",
                data=create_srt(result["segments"]),
                file_name="transcript.srt",
                mime="text/plain",
                use_container_width=True
            )

else:
    st.info("Upload an audio file or record your voice to begin.")

# FOOTER
st.divider()

st.caption(
    "🎙️ Voice to Text | Powered by Streamlit and Faster-Whisper"
)
