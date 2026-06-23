import os
import streamlit as st
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.metrics import roc_curve, auc, precision_recall_curve
from sklearn.preprocessing import label_binarize

# -------------------------------------------------
# Page Configuration
# -------------------------------------------------
st.set_page_config(
    page_title="Epileptic Seizure Detection - Academic Demo",
    page_icon="🧠",
    layout="wide"
)
# -------------------------------------------------
# Professional Tab Styling
# -------------------------------------------------
st.markdown("""
<style>

/* Increase spacing between tabs */
button[data-baseweb="tab"] {
    font-size: 18px;
    padding: 12px 24px;
    margin-right: 10px;
}

/* Active tab highlight */
button[data-baseweb="tab"][aria-selected="true"] {
    border-bottom: 4px solid #FF4B4B;
    font-weight: 600;
}

/* Remove excessive top gap */
.block-container {
    padding-top: 2rem;
}

/* Make headers cleaner */
h1, h2, h3 {
    letter-spacing: 0.5px;
}

/* Improve divider spacing */
hr {
    margin-top: 1rem;
    margin-bottom: 1rem;
}

</style>
""", unsafe_allow_html=True)

# -------------------------------------------------
# Load Resources
# -------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        os.path.join(BASE_DIR, "Epilepsy_Trained_Model.h5")
    )

@st.cache_resource
def load_scaler():
    return (
        np.load(os.path.join(BASE_DIR, "train_mean.npy")),
        np.load(os.path.join(BASE_DIR, "train_std.npy")),
    )

model = load_model()
mean, std = load_scaler()

# -------------------------------------------------
# Header
# -------------------------------------------------
st.title("🧠 Epileptic Seizure Detection System")
st.markdown("### Dashboard")
st.divider()

# -------------------------------------------------
# Tabs Layout
# -------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📂 Batch Prediction",
    "📊 Analytics & Evaluation",
    "📈 Sample Visualization",
    "⚡ Real-Time Prediction",
    "🧠 Model Architecture"
])

# =================================================
# TAB 1 — BATCH PREDICTION
# =================================================
with tab1:

    st.subheader("Upload EEG Dataset (178 features per sample)")

    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)

        st.write("Preview:")
        st.dataframe(df.head(), use_container_width=True)

        if "y" in df.columns:
            y_true = df["y"].values
            X = df.drop(columns=["Unnamed: 0", "y"], errors="ignore").values
        else:
            y_true = None
            X = df.values

        if X.shape[1] != 178:
            st.error("Input must contain exactly 178 feature columns.")
            st.stop()

        X = X.astype(np.float32)
        X = X.reshape(-1, 178, 1)

        mean_r = mean.reshape(1, 178, 1)
        std_r = std.reshape(1, 178, 1)
        X = (X - mean_r) / std_r

        with st.spinner("Running LSTM model..."):
            predictions = model.predict(X, verbose=0)

        pred_classes = np.argmax(predictions, axis=1)

        # Define seizure classes properly
        SEIZURE_CLASSES = [2]   # update if needed

        seizure_binary = np.isin(pred_classes, SEIZURE_CLASSES).astype(int)

        result_df = pd.DataFrame({
            "Predicted_Class": pred_classes,
            "Seizure (1=Yes)": seizure_binary,
            "Confidence (%)": np.max(predictions, axis=1) * 100
        })

        st.success("Prediction Completed")

        col1, col2, col3 = st.columns(3)
        col1.metric("Total Samples", len(result_df))
        col2.metric("Seizure Cases", int(seizure_binary.sum()))
        col3.metric("Seizure %", f"{seizure_binary.mean()*100:.2f}%")

        st.dataframe(result_df, use_container_width=True)

        st.download_button(
            "Download Results",
            result_df.to_csv(index=False).encode(),
            "prediction_results.csv",
            "text/csv"
        )

        st.session_state["pred_classes"] = pred_classes
        st.session_state["y_true"] = y_true
        st.session_state["probabilities"] = predictions
        st.session_state["X_original"] = X.reshape(-1, 178)

# =================================================
# TAB 2 — ANALYTICS & EVALUATION
# =================================================
with tab2:

    st.subheader("Model Performance Analysis")

    if "pred_classes" in st.session_state:

        pred_classes = st.session_state["pred_classes"]
        y_true = st.session_state["y_true"]
        probabilities = st.session_state["probabilities"]

        # Prediction Distribution
        st.markdown("### Prediction Distribution")
        class_counts = pd.Series(pred_classes).value_counts().sort_index()
        st.bar_chart(class_counts)

        # Probability Histogram
        st.markdown("### Confidence Distribution")
        confidences = np.max(probabilities, axis=1)
        fig, ax = plt.subplots()
        ax.hist(confidences, bins=20)
        ax.set_xlabel("Confidence")
        ax.set_ylabel("Frequency")
        st.pyplot(fig)

        # Confusion Matrix
        if y_true is not None:
            st.markdown("### Confusion Matrix")

            cm = confusion_matrix(y_true, pred_classes)

            fig, ax = plt.subplots()
            im = ax.imshow(cm)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            ax.set_title("Confusion Matrix")
            plt.colorbar(im)
            st.pyplot(fig)

            st.markdown("### Classification Report")
            report = classification_report(y_true, pred_classes)
            st.text(report)
            # ----------------------------
            # Multi-class ROC Curves
            # ----------------------------
            st.markdown("### Multi-Class ROC Curves")

            y_bin = label_binarize(y_true, classes=[0,1,2,3,4])

            fig, ax = plt.subplots()
            for i in range(5):
                fpr, tpr, _ = roc_curve(y_bin[:, i], probabilities[:, i])
                roc_auc = auc(fpr, tpr)
                ax.plot(fpr, tpr, label=f"Class {i} (AUC={roc_auc:.2f})")

            ax.set_xlabel("False Positive Rate")
            ax.set_ylabel("True Positive Rate")
            ax.legend()
            st.pyplot(fig)

            # ----------------------------
            # Precision-Recall Curves
            # ----------------------------
            st.markdown("### Multi-Class Precision-Recall Curves")

            fig, ax = plt.subplots()
            for i in range(5):
                precision, recall, _ = precision_recall_curve(
                    y_bin[:, i], probabilities[:, i]
                )
                ax.plot(recall, precision, label=f"Class {i}")

            ax.set_xlabel("Recall")
            ax.set_ylabel("Precision")
            ax.legend()
            st.pyplot(fig)
        else:
            st.info("True labels not found in uploaded dataset.")

    else:
        st.info("Run batch prediction first.")

# =================================================
# TAB 3 — SAMPLE VISUALIZATION
# =================================================
with tab3:

    st.subheader("Individual Sample Waveform")

    if "X_original" in st.session_state:

        X_original = st.session_state["X_original"]
        pred_classes = st.session_state["pred_classes"]

        sample_index = st.slider(
            "Select Sample Index",
            0,
            len(X_original) - 1,
            0
        )

        fig, ax = plt.subplots()
        ax.plot(X_original[sample_index])
        ax.set_title(f"EEG Signal — Predicted Class: {pred_classes[sample_index]}")
        ax.set_xlabel("Time Step")
        ax.set_ylabel("Amplitude")
        st.pyplot(fig)
        # ----------------------------
        # Probability Radar Chart
        # ----------------------------
        if "probabilities" in st.session_state:
            st.markdown("### Probability Radar Chart")

            probs = st.session_state["probabilities"][sample_index]

            num_classes = 5
            angles = np.linspace(0, 2*np.pi, num_classes, endpoint=False)
            probs_closed = np.concatenate([probs, [probs[0]]])
            angles_closed = np.concatenate([angles, [angles[0]]])

            fig = plt.figure()
            ax = fig.add_subplot(111, polar=True)
            ax.plot(angles_closed, probs_closed)
            ax.fill(angles_closed, probs_closed, alpha=0.25)
            ax.set_xticks(angles)
            ax.set_xticklabels(["0","1","2","3","4"])
            st.pyplot(fig)
        # ----------------------------
        # Pseudo Attention (Simulated)
        # ----------------------------
        st.markdown("### Pseudo-Attention Heatmap (Simulated)")

        attention = np.abs(X_original[sample_index])
        fig, ax = plt.subplots()
        ax.imshow(attention.reshape(1, -1), aspect="auto")
        ax.set_xlabel("Time Step")
        ax.set_yticks([])
        st.pyplot(fig)
        # ----------------------------
        # Gradient-based Feature Importance
        # ----------------------------
        st.markdown("### Feature Importance (Gradient-Based Approximation)")

        sample_tensor = tf.convert_to_tensor(
            X_original[sample_index].reshape(1,178,1),
            dtype=tf.float32
        )

        with tf.GradientTape() as tape:
            tape.watch(sample_tensor)
            prediction = model(sample_tensor)
            class_idx = tf.argmax(prediction[0])
            loss = prediction[:, class_idx]

        grads = tape.gradient(loss, sample_tensor)

        if grads is not None:
            importance = np.abs(grads.numpy().reshape(-1))
        else:
            importance = np.zeros(178)

        fig, ax = plt.subplots()
        ax.plot(importance)
        ax.set_xlabel("Feature Index")
        ax.set_ylabel("Importance")
        st.pyplot(fig)
        # ----------------------------
        # Animated Neural Activity Simulation
        # ----------------------------
        st.markdown("### Neural Activity Simulation")

        placeholder = st.empty()

        for scale in np.linspace(0.2, 1.0, 5):
            fig, ax = plt.subplots()
            ax.plot(X_original[sample_index] * scale)
            ax.set_ylim(
                X_original[sample_index].min(),
                X_original[sample_index].max()
            )
            placeholder.pyplot(fig)
            plt.close(fig)

    else:
        st.info("Upload dataset first.")

# =================================================
# TAB 4 — REAL-TIME SINGLE SAMPLE PREDICTION
# =================================================
with tab4:

    st.subheader("Manual Feature Input (Single Sample)")

    with st.form("single_sample_form"):
        input_values = []
        cols = st.columns(6)

        for i in range(178):
            col = cols[i % 6]
            val = col.number_input(f"F{i+1}", value=0.0)
            input_values.append(val)

        submit = st.form_submit_button("Predict")

    if submit:
        sample = np.array(input_values).reshape(1, 178, 1).astype(np.float32)
        sample = (sample - mean.reshape(1, 178, 1)) / std.reshape(1, 178, 1)

        with st.spinner("Predicting..."):
            prob = model.predict(sample, verbose=0)
        pred = np.argmax(prob)

        st.success(f"Predicted Class: {pred}")
        st.write("Confidence:", float(np.max(prob))*100, "%")

# =================================================
# TAB 5 — MODEL ARCHITECTURE
# =================================================
with tab5:

    st.markdown("## 🧠 Model Architecture Overview")
    st.markdown("Detailed structural summary of the trained LSTM network.")
    st.divider()

    # ----------------------------
    # Extract model summary
    # ----------------------------
    summary_data = []

    for layer in model.layers:
        summary_data.append([
            layer.name,
            layer.__class__.__name__,
            layer.output_shape,
            layer.count_params()
        ])

    summary_df = pd.DataFrame(
        summary_data,
        columns=["Layer Name", "Layer Type", "Output Shape", "Parameters"]
    )

    # ----------------------------
    # Parameter Statistics
    # ----------------------------
    total_params = model.count_params()
    trainable_params = np.sum(
        [np.prod(v.shape) for v in model.trainable_variables]
    )
    non_trainable_params = total_params - trainable_params

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Parameters", f"{total_params:,}")
    col2.metric("Trainable Parameters", f"{trainable_params:,}")
    col3.metric("Non-Trainable Parameters", f"{non_trainable_params:,}")

    st.divider()

    # ----------------------------
    # Architecture Table
    # ----------------------------
    st.markdown("### Layer-wise Structure")

    st.dataframe(
        summary_df,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # ----------------------------
    # Compact Text Summary (Optional)
    # ----------------------------
    with st.expander("View Raw Keras Summary"):
        summary_lines = []
        model.summary(print_fn=lambda x: summary_lines.append(x))
        st.text("\n".join(summary_lines))