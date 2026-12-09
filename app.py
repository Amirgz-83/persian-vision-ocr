"""Local Persian Vision OCR interface. Author: Amirhossein Goudarzi."""
import hashlib
import html
import json

import cv2
import streamlit as st
import pandas as pd

from src.application import (
    ApplicationConfig, OCRApplication, RESEARCH_CONFIG, decode_image,
    MAX_REFERENCE_CHARACTERS, UPSCALE_PRESETS,
)
from src.normalization_presets import NORMALIZATION_PRESETS
from src.ocr import OCRConfig
from src.presets import PIPELINE_PRESETS


def display_image(image, caption):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if image.ndim == 3 else image
    st.image(rgb, caption=caption, use_container_width=True)


def preset_label(name):
    return name.replace("_", " ")


def display_text(text):
    safe = html.escape(text)
    st.markdown(
        '<div dir="rtl" lang="fa" style="white-space:pre-wrap;overflow-wrap:anywhere;'
        'text-align:right;line-height:2;padding:1rem;border:1px solid #64748b;'
        'border-radius:8px;min-height:80px;font-size:1.15rem">'
        + safe + '</div>', unsafe_allow_html=True,
    )


def main():
    st.set_page_config(page_title="Persian Vision OCR", page_icon="🔎", layout="wide")
    st.markdown("""<style>
    div[data-testid="stTextArea"] textarea {direction:rtl;text-align:right;font-size:1.1rem;}
    div[data-testid="stMetric"] {border:1px solid #334155;border-radius:12px;padding:12px;}
    </style>""", unsafe_allow_html=True)
    st.title("Persian Vision OCR")
    st.caption("Applied AI research • Computer vision • Persian text recognition • v1.0.0")
    st.info("Designed for printed Persian text lines. Full-page and handwritten recognition are not validated.")
    with st.sidebar:
        st.header("Recognition settings")
        mode = st.radio("Mode", ["Research", "Advanced"])
        if mode == "Research":
            config = RESEARCH_CONFIG
            st.write("Bicubic 2× · fas · OEM 1 · PSM 7")
            st.write("N11 — Conservative + Persian digits")
            st.caption("Selected research settings; interactive runs are not formal benchmark runs.")
        else:
            choices = list(PIPELINE_PRESETS) + list(UPSCALE_PRESETS)
            preprocessing = st.selectbox("Image preprocessing", choices,
                                        index=choices.index(RESEARCH_CONFIG.preprocessing), format_func=preset_label)
            normalization = st.selectbox("Text normalization", list(NORMALIZATION_PRESETS),
                                         index=list(NORMALIZATION_PRESETS).index(RESEARCH_CONFIG.normalization), format_func=preset_label)
            oem = st.selectbox("OCR engine mode (OEM)", [0, 1, 2, 3], index=1,
                               help="Legacy modes require compatible trained data.")
            psm = st.selectbox("Page segmentation mode (PSM)", list(range(3, 14)), index=4)
            config = ApplicationConfig(preprocessing=preprocessing, normalization=normalization,
                                       ocr=OCRConfig(language="fas", oem=oem, psm=psm))
            st.caption("Advanced settings are exploratory, not validated research configurations.")
        st.divider()
        st.caption("Local processing · No external OCR API")
        st.caption("Author: Amirhossein Goudarzi")
        st.markdown("[GitHub repository](https://github.com/Amirgz-83/persian-vision-ocr) · [Research release](https://github.com/Amirgz-83/persian-vision-ocr/releases/tag/v0.7.0) · [Research documentation](https://drive.google.com/drive/folders/1HO2EiPoUv0v2xOoynXANviu9GTj3ZK4J?usp=drive_link)")
    work, research, about = st.tabs(["Recognition workspace", "Research dashboard", "About"])
    with work:
        uploaded = st.file_uploader("Upload a Persian text image", type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"],
                                    help="Single-frame image, up to 20 MiB and 4 million input pixels.")
        reference = st.text_area("Reference text (optional)", max_chars=MAX_REFERENCE_CHARACTERS,
                                 help="Enter the correct transcription to calculate CER and WER against the same reference.")
        ref = reference if reference.strip() else None
        if uploaded is None:
            st.session_state.pop("ocr_result", None)
            st.caption("Upload an image to begin.")
        else:
            data = uploaded.getvalue()
            signature = (hashlib.sha256(data).hexdigest(), config, ref)
            stored = st.session_state.get("ocr_result")
            if stored is not None and stored[0] != signature:
                st.session_state.pop("ocr_result", None)
            try:
                image = decode_image(data)
            except (ValueError, TypeError) as exc:
                st.session_state.pop("ocr_result", None)
                st.error(str(exc))
            else:
                preview = st.radio("Image preview layout", ["Side by side", "Full width"], horizontal=True)
                if preview == "Side by side":
                    left, right = st.columns(2)
                else:
                    left, right = st.container(), st.container()
                with left:
                    display_image(image, f"Original • {image.shape[1]} × {image.shape[0]} px")
                if st.button("Run OCR", type="primary"):
                    st.session_state.pop("ocr_result", None)
                    try:
                        with st.spinner("Recognizing Persian text..."):
                            result = OCRApplication().run(image, config=config, reference=ref)
                        st.session_state["ocr_result"] = (signature, result)
                    except Exception as exc:
                        # Avoid exposing machine-specific paths in the interface.
                        st.error(f"Recognition failed ({type(exc).__name__}). Check Tesseract, Persian trained data, image limits and OCR settings.")
                stored = st.session_state.get("ocr_result")
                if stored is not None and stored[0] == signature:
                    result = stored[1]
                    with right:
                        processed = result.processed_image
                        display_image(processed, f"Processed • {processed.shape[1]} × {processed.shape[0]} px")
                    if result.is_empty:
                        st.warning("The OCR engine returned no text. Try another image or advanced settings.")
                    st.subheader("Recognition results")
                    raw, normalized = st.columns(2)
                    with raw:
                        st.markdown("**Raw OCR**")
                        display_text(result.raw_text)
                    with normalized:
                        st.markdown("**Normalized OCR**")
                        display_text(result.normalized_text)
                    st.subheader("Service timing")
                    for col, label, value in zip(st.columns(4), ["Preprocessing", "OCR", "Normalization", "Total service"],
                                                [result.preprocessing_ms, result.ocr_ms, result.normalization_ms, result.total_ms]):
                        col.metric(label, f"{value:.2f} ms")
                    st.caption("Single interactive execution; excludes upload decoding and browser rendering. Not the repeated research benchmark.")
                    st.subheader("Optional accuracy evaluation")
                    if result.raw_metrics is not None and result.normalized_metrics is not None:
                        for col, key, label in zip(st.columns(2), ("cer_percent", "wer_percent"), ("CER", "WER")):
                            before = result.raw_metrics[key]
                            after = result.normalized_metrics[key]
                            delta = after - before
                            if round(delta, 2) == 0:
                                delta_text = "0.00 pp vs raw"
                                delta_color = "off"
                            else:
                                delta_text = f"{delta:+.2f} pp vs raw"
                                delta_color = "inverse"
                            col.metric(
                                f"Normalized {label}", f"{after:.2f}%",
                                delta_text, delta_color=delta_color,
                            )
                        st.table({"Metric": ["CER (%)", "WER (%)"],
                                  "Raw": [f"{result.raw_metrics[k]:.4f}" for k in ("cer_percent", "wer_percent")],
                                  "Normalized": [f"{result.normalized_metrics[k]:.4f}" for k in ("cer_percent", "wer_percent")]})
                        st.caption("Prediction-only policy: reference unchanged apart from standard metric preparation. Lower is better; insertion errors can produce rates above 100%.")
                    else:
                        st.caption("Provide reference text and run OCR to calculate CER and WER.")
                    st.subheader("Export results")
                    a, b, c = st.columns(3)
                    a.download_button("Raw TXT", result.raw_text.encode("utf-8"), "ocr_raw.txt", "text/plain")
                    b.download_button("Normalized TXT", result.normalized_text.encode("utf-8"), "ocr_normalized.txt", "text/plain")
                    c.download_button("Result JSON", json.dumps(result.to_dict(), ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8"), "ocr_result.json", "application/json")
                else:
                    with right:
                        st.caption("Processed image appears after recognition.")
    with research:
        st.header("Validated research milestone v0.7.0")
        st.caption("IDPL-PFOD • 3,000 held-out images • Frozen protocol • Prediction-only evaluation")
        a, b, c = st.columns(3)
        a.metric("Relative CER reduction", "25.39%")
        b.metric("Relative WER reduction", "33.20%")
        c.metric("Held-out images", "3,000")
        st.table({"Metric": ["Corpus CER (%)", "Corpus WER (%)", "Empty predictions", "Exact matches", "Mean estimated latency (ms)"],
                  "Baseline": ["27.0634", "52.7011", "315", "103", "44.0160"],
                  "Combined": ["20.1922", "35.2037", "368", "297", "61.3590"]})
        st.subheader("Held-out error rates (%)")
        st.bar_chart(pd.DataFrame({"Baseline": [27.063356, 52.701051], "Combined": [20.192223, 35.203662]}, index=["CER", "WER"]), stack=False)
        st.subheader("Background-specific CER (%)")
        st.bar_chart(pd.DataFrame
        ({"Baseline": [13.945611, 38.343966, 47.693452], "Combined": [5.109802, 32.569477, 46.275385]}, index=["Plain", "Noisy", "Texture"]), stack=False)
        st.caption("Background comparisons are exploratory; the texture-specific image effect was inconclusive.")
        st.write("Combined CER change: −6.8711 percentage points (95% paired bootstrap CI: −7.5578 to −6.1928). All three primary CER comparisons remained significant after Holm correction.")
        st.warning("Accuracy gains coexist with increased latency and empty predictions. Results are specific to one printed text-line dataset and one pretrained engine. No new OCR model was trained.")
        st.markdown("[Research release and source code](https://github.com/Amirgz-83/persian-vision-ocr/releases/tag/v0.7.0)")
        st.caption("Research results are historical measurements, not live application metrics.")

    with about:
        st.header("About Persian Vision OCR")
        st.write("Academic research and engineering project by Amirhossein Goudarzi. The application integrates OpenCV image processing, pretrained Tesseract OCR and Persian Unicode normalization.")
        st.info("Validated scope: printed Persian text lines. Advanced settings are exploratory. Application outputs do not modify the frozen research protocol or historical results.")
        st.write("Images are processed locally. No external OCR API is used.")
        st.markdown("[Source code](https://github.com/Amirgz-83/persian-vision-ocr) · [Research milestone v0.7.0](https://github.com/Amirgz-83/persian-vision-ocr/releases/tag/v0.7.0)")
        st.caption("Original source code: MIT. Third-party datasets and models have separate licensing terms.")


if __name__ == "__main__":
    main()
