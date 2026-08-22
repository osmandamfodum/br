import os
import cv2
import h5py
import tempfile
import numpy as np
import streamlit as st
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB3, Xception
from tensorflow.keras.applications.efficientnet import preprocess_input as eff_prep
from tensorflow.keras.applications.xception import preprocess_input as xc_prep


# ============================================================
# STREAMLIT CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Brain Tumor Classification Dashboard",
    page_icon="🧠",
    layout="wide"
)


# ============================================================
# CLASS CONFIGURATION
# MUST MATCH TRAINING
# ============================================================

CLASS_NAMES = [
    "Meningioma",
    "Glioma",
    "Pituitary"
]

NUM_CLASSES = 3


# ============================================================
# MODEL ARCHITECTURES
# MATCHES THE FINAL TRAINED MODELS
# ============================================================

def build_efficientnet_model():
    """
    Rebuilds the exact EfficientNetB3 architecture used
    during training when loading weights-only files.
    """

    base = EfficientNetB3(
        weights=None,
        include_top=False,
        input_shape=(240, 240, 3)
    )

    x = base.output

    x = layers.GlobalAveragePooling2D()(x)

    x = layers.BatchNormalization()(x)

    x = layers.Dense(
        256,
        activation="relu"
    )(x)

    x = layers.Dropout(
        0.5
    )(x)

    outputs = layers.Dense(
        NUM_CLASSES,
        activation="softmax"
    )(x)

    model = models.Model(
        inputs=base.input,
        outputs=outputs
    )

    return model


def build_xception_model():
    """
    Rebuilds the exact Xception architecture used
    during training when loading weights-only files.
    """

    base = Xception(
        weights=None,
        include_top=False,
        input_shape=(299, 299, 3)
    )

    x = base.output

    x = layers.GlobalAveragePooling2D()(x)

    x = layers.BatchNormalization()(x)

    x = layers.Dense(
        256,
        activation="relu"
    )(x)

    x = layers.Dropout(
        0.5
    )(x)

    outputs = layers.Dense(
        NUM_CLASSES,
        activation="softmax"
    )(x)

    model = models.Model(
        inputs=base.input,
        outputs=outputs
    )

    return model


# ============================================================
# MODEL LOADING
# ============================================================

@st.cache_resource
def load_model_file(model_source, model_type):

    if model_source is None:
        return None

    # --------------------------------------------------------
    # Uploaded Streamlit file
    # --------------------------------------------------------

    if not isinstance(model_source, str):

        extension = os.path.splitext(
            model_source.name
        )[1]

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=extension
        ) as tmp:

            tmp.write(model_source.getvalue())

            file_path = tmp.name

        is_temp = True

    else:

        file_path = model_source
        is_temp = False

    # --------------------------------------------------------
    # Check file
    # --------------------------------------------------------

    if not os.path.exists(file_path):

        if is_temp:
            os.remove(file_path)

        return None

    # --------------------------------------------------------
    # Prevent Git LFS pointer files
    # --------------------------------------------------------

    if os.path.getsize(file_path) < 10000:

        if is_temp:
            os.remove(file_path)

        return None

    model = None

    # ========================================================
    # ATTEMPT 1
    # Load complete Keras model
    # ========================================================

    try:

        model = tf.keras.models.load_model(
            file_path,
            compile=False
        )

        st.sidebar.success(
            f"{model_type} loaded as complete model"
        )

    except Exception as full_model_error:

        # ====================================================
        # ATTEMPT 2
        # Rebuild exact architecture and load weights
        # ====================================================

        try:

            if model_type == "EfficientNetB3":

                model = build_efficientnet_model()

            elif model_type == "Xception":

                model = build_xception_model()

            else:

                raise ValueError(
                    f"Unknown model type: {model_type}"
                )

            model.load_weights(file_path)

            st.sidebar.success(
                f"{model_type} weights loaded successfully"
            )

        except Exception as weight_error:

            st.sidebar.error(
                f"Failed to load {model_type}"
            )

            st.sidebar.code(
                str(weight_error)
            )

            model = None

    # --------------------------------------------------------
    # Remove temporary uploaded file
    # --------------------------------------------------------

    if is_temp and os.path.exists(file_path):

        os.remove(file_path)

    return model


# ============================================================
# LOAD MRI IMAGE
# Supports:
# JPG
# JPEG
# PNG
# MAT
# ============================================================

def load_image_bytes(uploaded_file):

    file_bytes = uploaded_file.getvalue()

    filename = uploaded_file.name.lower()

    # ========================================================
    # FIGSHARE MATLAB FILE
    # ========================================================

    if filename.endswith(".mat"):

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".mat"
        ) as tmp:

            tmp.write(file_bytes)

            tmp_path = tmp.name

        try:

            with h5py.File(
                tmp_path,
                "r"
            ) as f:

                data = f["cjdata"]

                # MATLAB/HDF5 orientation
                img_raw = np.array(
                    data["image"]
                ).T

                # Normalize exactly to 0-255
                img_norm = cv2.normalize(
                    img_raw,
                    None,
                    0,
                    255,
                    cv2.NORM_MINMAX
                )

                img_rgb = cv2.cvtColor(
                    img_norm.astype(np.uint8),
                    cv2.COLOR_GRAY2RGB
                )

        finally:

            if os.path.exists(tmp_path):
                os.remove(tmp_path)

        return img_rgb

    # ========================================================
    # STANDARD IMAGE
    # ========================================================

    np_arr = np.frombuffer(
        file_bytes,
        np.uint8
    )

    img_bgr = cv2.imdecode(
        np_arr,
        cv2.IMREAD_COLOR
    )

    if img_bgr is None:

        return None

    return cv2.cvtColor(
        img_bgr,
        cv2.COLOR_BGR2RGB
    )


# ============================================================
# CONFIDENCE CHART
# ============================================================

def plot_confidence(
    predictions,
    title,
    color
):

    fig, ax = plt.subplots(
        figsize=(7, 3)
    )

    y_pos = np.arange(
        len(CLASS_NAMES)
    )

    percentages = predictions * 100

    ax.barh(
        y_pos,
        percentages,
        color=color
    )

    ax.set_yticks(
        y_pos
    )

    ax.set_yticklabels(
        CLASS_NAMES,
        fontsize=11
    )

    ax.invert_yaxis()

    ax.set_xlabel(
        "Confidence (%)"
    )

    ax.set_xlim(
        0,
        100
    )

    ax.set_title(
        title,
        fontsize=12,
        fontweight="bold"
    )

    for i, value in enumerate(percentages):

        ax.text(
            min(value + 1, 96),
            i,
            f"{value:.2f}%",
            va="center",
            fontweight="bold"
        )

    plt.tight_layout()

    return fig


# ============================================================
# PREDICTION FUNCTION
# ============================================================

def predict_efficientnet(
    model,
    image
):

    img = cv2.resize(
        image,
        (240, 240)
    )

    img = img.astype(
        np.float32
    )

    # Match training preprocessing
    img = eff_prep(img)

    tensor = np.expand_dims(
        img,
        axis=0
    )

    predictions = model(
        tensor,
        training=False
    ).numpy()[0]

    return predictions


def predict_xception(
    model,
    image
):

    img = cv2.resize(
        image,
        (299, 299)
    )

    img = img.astype(
        np.float32
    )

    # Match Xception preprocessing
    img = xc_prep(img)

    tensor = np.expand_dims(
        img,
        axis=0
    )

    predictions = model(
        tensor,
        training=False
    ).numpy()[0]

    return predictions


# ============================================================
# PAGE HEADER
# ============================================================

st.title(
    "🧠 Brain Tumor MRI Diagnostic Dashboard"
)

st.markdown(
    """
Upload a brain MRI slice in **JPG, JPEG, PNG, or native Figshare MAT format**.

The system compares two independently trained deep-learning models:

- **EfficientNetB3**
- **Xception**

The models classify the MRI into:

**Meningioma · Glioma · Pituitary**
"""
)


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.header(
    "Model Configuration"
)


# ============================================================
# MODEL UPLOAD
# ============================================================

st.sidebar.subheader(
    "Upload Model Files"
)

eff_file = st.sidebar.file_uploader(
    "EfficientNetB3 model",
    type=["keras", "h5"],
    key="eff_model"
)

xc_file = st.sidebar.file_uploader(
    "Xception model",
    type=["keras", "h5"],
    key="xc_model"
)


# ============================================================
# LOCAL MODEL PATHS
# ============================================================

st.sidebar.subheader(
    "Local Model Paths"
)

eff_path = st.sidebar.text_input(
    "EfficientNetB3 Path",
    value="best_efficientnet_b3.keras"
)

xc_path = st.sidebar.text_input(
    "Xception Path",
    value="best_xception.keras"
)


# ============================================================
# LOAD MODELS
# ============================================================

with st.spinner(
    "Loading trained models..."
):

    source_eff = (
        eff_file
        if eff_file is not None
        else eff_path
    )

    source_xc = (
        xc_file
        if xc_file is not None
        else xc_path
    )

    model_eff = load_model_file(
        source_eff,
        "EfficientNetB3"
    )

    model_xc = load_model_file(
        source_xc,
        "Xception"
    )


# ============================================================
# MODEL STATUS
# ============================================================

col_status1, col_status2 = st.sidebar.columns(
    2
)

if model_eff is not None:

    col_status1.success(
        "EffNet Ready"
    )

else:

    col_status1.error(
        "EffNet Missing"
    )


if model_xc is not None:

    col_status2.success(
        "Xception Ready"
    )

else:

    col_status2.error(
        "Xception Missing"
    )


# ============================================================
# MRI UPLOAD
# ============================================================

uploaded_file = st.file_uploader(
    "Choose an MRI Scan",
    type=[
        "jpg",
        "jpeg",
        "png",
        "mat"
    ],
    key="mri_upload"
)


# ============================================================
# PROCESS MRI
# ============================================================

if uploaded_file is not None:

    img_rgb = load_image_bytes(
        uploaded_file
    )

    if img_rgb is None:

        st.error(
            "Unable to decode the uploaded image."
        )

    else:

        st.write("---")

        # ====================================================
        # DISPLAY IMAGE
        # ====================================================

        col_img, col_results = st.columns(
            [1, 2]
        )

        with col_img:

            st.image(
                img_rgb,
                caption="Uploaded MRI Scan",
                use_container_width=True
            )

        # ====================================================
        # RESULTS
        # ====================================================

        with col_results:

            st.subheader(
                "Model Predictions"
            )

            # =================================================
            # EFFICIENTNET
            # =================================================

            preds_eff = None
            idx_eff = None

            if model_eff is not None:

                preds_eff = predict_efficientnet(
                    model_eff,
                    img_rgb
                )

                idx_eff = int(
                    np.argmax(preds_eff)
                )

                st.markdown(
                    f"""
                    ### EfficientNetB3

                    **Prediction:**  
                    ## {CLASS_NAMES[idx_eff]}

                    **Confidence:**  
                    {preds_eff[idx_eff] * 100:.2f}%
                    """
                )

                fig_eff = plot_confidence(
                    preds_eff,
                    "EfficientNetB3 Confidence",
                    "#1f77b4"
                )

                st.pyplot(
                    fig_eff
                )

                plt.close(
                    fig_eff
                )

            else:

                st.warning(
                    "EfficientNetB3 model is not loaded."
                )

            st.write("---")

            # =================================================
            # XCEPTION
            # =================================================

            preds_xc = None
            idx_xc = None

            if model_xc is not None:

                preds_xc = predict_xception(
                    model_xc,
                    img_rgb
                )

                idx_xc = int(
                    np.argmax(preds_xc)
                )

                st.markdown(
                    f"""
                    ### Xception

                    **Prediction:**  
                    ## {CLASS_NAMES[idx_xc]}

                    **Confidence:**  
                    {preds_xc[idx_xc] * 100:.2f}%
                    """
                )

                fig_xc = plot_confidence(
                    preds_xc,
                    "Xception Confidence",
                    "#ff7f0e"
                )

                st.pyplot(
                    fig_xc
                )

                plt.close(
                    fig_xc
                )

            else:

                st.warning(
                    "Xception model is not loaded."
                )


# ============================================================
# MODEL AGREEMENT
# ============================================================

if (
    uploaded_file is not None
    and
    model_eff is not None
    and
    model_xc is not None
    and
    preds_eff is not None
    and
    preds_xc is not None
):

    st.write("---")

    st.header(
        "Model Comparison"
    )

    comparison_col1, comparison_col2 = st.columns(
        2
    )

    with comparison_col1:

        st.metric(
            "EfficientNetB3",
            CLASS_NAMES[idx_eff],
            f"{preds_eff[idx_eff] * 100:.2f}% confidence"
        )

    with comparison_col2:

        st.metric(
            "Xception",
            CLASS_NAMES[idx_xc],
            f"{preds_xc[idx_xc] * 100:.2f}% confidence"
        )

    # ========================================================
    # AGREEMENT / DISAGREEMENT
    # ========================================================

    if idx_eff == idx_xc:

        st.success(
            f"""
            **Model Agreement**

            Both models predicted:

            ### {CLASS_NAMES[idx_eff]}
            """
        )

    else:

        st.warning(
            f"""
            **Model Disagreement**

            EfficientNetB3 predicted:

            **{CLASS_NAMES[idx_eff]}**

            Xception predicted:

            **{CLASS_NAMES[idx_xc]}**
            """
        )

    # ========================================================
    # PROBABILITY TABLE
    # ========================================================

    st.subheader(
        "Probability Comparison"
    )

    import pandas as pd

    comparison_df = pd.DataFrame(
        {
            "Class": CLASS_NAMES,
            "EfficientNetB3 (%)": preds_eff * 100,
            "Xception (%)": preds_xc * 100
        }
    )

    comparison_df["EfficientNetB3 (%)"] = comparison_df[
        "EfficientNetB3 (%)"
    ].round(2)

    comparison_df["Xception (%)"] = comparison_df[
        "Xception (%)"
    ].round(2)

    st.dataframe(
        comparison_df,
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# FOOTER
# ============================================================

st.write("---")

st.caption(
    "Research prototype — AI-based brain MRI classification. "
    "Predictions are experimental and should not be used as a standalone clinical diagnosis."
)
