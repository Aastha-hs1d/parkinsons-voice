# streamlit_app.py
import streamlit as st
import requests
import json
import os
from PIL import Image
import io

API_URL = "http://127.0.0.1:8000/predict"  # local API we started earlier

st.set_page_config(page_title="Parkinson's Voice Demo", layout="centered")

st.markdown("# Parkinson's Early Detection (voice) — Demo")
st.markdown(
    "Upload a WAV file. The app sends it to the local prediction API, shows: "
    "**ML probability**, **fuzzy score**, and the **final fused score**. "
    "If jitter/shimmer/HNR are available, they'll be shown too."
)

uploaded = st.file_uploader("Upload a WAV file", type=["wav", "wav.wav", "wave"])
col1, col2 = st.columns([2,1])

with col1:
    if uploaded:
        st.audio(uploaded, format="audio/wav")
        if st.button("Analyze"):
            # Show spinner while waiting
            with st.spinner("Uploading and analyzing..."):
                try:
                    files = {"audio": ("upload.wav", uploaded.getvalue(), "audio/wav")}
                    resp = requests.post(API_URL, files=files, timeout=30)
                except requests.exceptions.RequestException as e:
                    st.error(f"Failed to reach API: {e}")
                    st.stop()

                if resp.status_code != 200:
                    st.error(f"API error ({resp.status_code}): {resp.text}")
                    st.stop()

                data = resp.json()

                # Pretty JSON
                st.subheader("Raw prediction (API response)")
                st.json(data)

                # Main numbers
                ml_prob = data.get("ml_probability", None)
                fuzzy_comp = data.get("fuzzy_component", None)
                final = data.get("final_score", None)
                acoustics = data.get("acoustics", {})

                st.markdown("### Key scores")
                st.metric("ML probability (P(PD))", f"{ml_prob:.3f}" if ml_prob is not None else "N/A")
                st.metric("Fuzzy score (0-1)", f"{fuzzy_comp:.3f}" if fuzzy_comp is not None else "N/A")
                st.metric("Final fused score", f"{final:.3f}" if final is not None else "N/A")

                # Interpretation
                st.markdown("### Interpretation")
                if final is not None:
                    if final >= 0.6:
                        st.success("High risk (model suggests Parkinson's-like features).")
                    elif final >= 0.4:
                        st.warning("Moderate risk — ambiguous, needs clinical judgement.")
                    else:
                        st.info("Low risk (model suggests healthy-like features).")
                else:
                    st.info("No final score to interpret.")

                # Acoustic measures if present
                if acoustics:
                    st.markdown("### Acoustic measures (from Praat/parselmouth if available)")
                    jitter = acoustics.get("jitter", None)
                    shimmer = acoustics.get("shimmer", None)
                    hnr = acoustics.get("hnr", None)
                    cols = st.columns(3)
                    cols[0].write(f"**Jitter:** {jitter:.6f}" if jitter is not None else "Jitter: N/A")
                    cols[1].write(f"**Shimmer:** {shimmer:.6f}" if shimmer is not None else "Shimmer: N/A")
                    cols[2].write(f"**HNR:** {hnr:.3f}" if hnr is not None else "HNR: N/A")

                # Optionally show saved figures if exist
                st.markdown("### Saved analysis figures (if available)")
                figs = {
                    "ROC (baseline vs hybrid)": "figures/roc_baseline_vs_hybrid.png",
                    "Confusion matrix (hybrid)": "figures/confusion_hybrid.png",
                    "Per-fold acc (hybrid)": "figures/hybrid_acc_boxplot.png"
                }
                for title, path in figs.items():
                    if os.path.exists(path):
                        st.write(f"**{title}**")
                        img = Image.open(path)
                        st.image(img, use_column_width=True)
                    else:
                        st.write(f"**{title}** — not found")

                # Download JSON results
                st.markdown("### Download results")
                b = json.dumps(data, indent=2).encode("utf-8")
                st.download_button("Download JSON", b, file_name="prediction.json", mime="application/json")

with col2:
    st.markdown("## Quick guide")
    st.write(
        "- Upload a short sustained vowel or phrase wav (same style used in dataset).\n"
        "- The API returns ML probability (model), fuzzy score (expert rules), and final fused score.\n"
        "- Use figures below for offline evaluation plots.\n"
        "- If parselmouth is not installed, acoustics will show placeholders."
    )
    st.markdown("## Controls")
    st.write("- The fusion weight is currently fixed on server-side (alpha=0.7).")
    st.write("- Want to change it? Edit server code (`src.fuzzy_logic` or fusion code) and restart the API.")

st.markdown("---")
st.markdown("If the app is broken, paste the error text here and I will fix it. Don’t send a screenshot of gibberish.")

