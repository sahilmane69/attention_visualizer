import streamlit as st
import torch
import plotly.express as px
import pandas as pd
from transformers import AutoTokenizer, AutoModel

st.set_page_config(
    page_title="Attention Visualizer",
    layout="wide"
)

# Load pretrained model
@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(
        "google-bert/bert-base-uncased"
    )

    model = AutoModel.from_pretrained(
        "google-bert/bert-base-uncased",
        attn_implementation="eager"
    )

    model.eval()
    return tokenizer, model


tokenizer, model = load_model()

st.title("Attention Mechanism Visualizer")

sentence = st.text_area(
    "Enter your sentence",
    "The robot picked up the box because it was heavy."
)

if not sentence.strip():
    st.stop()

# Tokenization
inputs = tokenizer(
    sentence,
    return_tensors="pt",
    truncation=True,
    max_length=128
)

tokens = tokenizer.convert_ids_to_tokens(
    inputs["input_ids"][0].tolist()
)

# Extract attention weights
with torch.inference_mode():
    outputs = model(**inputs, output_attentions=True)

attentions = outputs.attentions

# Select layer and head
col1, col2 = st.columns(2)

with col1:
    layer = st.selectbox("Select Layer", range(len(attentions)))

with col2:
    head = st.selectbox(
        "Select Head",
        range(attentions[layer].shape[1])
    )

matrix = attentions[layer][0, head].cpu().numpy()

labels = [f"{i}: {token}" for i, token in enumerate(tokens)]

# Attention heatmap
st.subheader("Attention Heatmap")

fig = px.imshow(
    matrix,
    x=labels,
    y=labels,
    color_continuous_scale="Blues",
    zmin=0,
    zmax=1,
    labels={
        "x": "Key Token",
        "y": "Query Token",
        "color": "Attention Weight"
    }
)

st.plotly_chart(fig)

# Individual token attention
st.subheader("Token-Level Attention")

query = st.selectbox(
    "Select Token",
    range(len(tokens)),
    format_func=lambda i: labels[i]
)

fig = px.bar(
    x=labels,
    y=matrix[query],
    labels={
        "x": "Token",
        "y": "Attention Weight"
    }
)

st.plotly_chart(fig)

# Download attention matrix
df = pd.DataFrame(matrix, index=labels, columns=labels)

st.download_button(
    "Download Attention Matrix",
    df.to_csv(),
    "attention.csv",
    "text/csv"
)