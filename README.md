# Attention Mechanism Visualizer

A hands-on exploration of Transformer internals — from implementing scaled dot-product attention with NumPy to visualizing real attention weights from BERT.

**Python · NumPy · PyTorch · Hugging Face · Plotly · Streamlit**

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sahilmane69/attention_visualizer/blob/main/attention_visualizer.ipynb)

## Project Preview

<p align="center">
  <img src="assets/attention-heatmap.png" alt="Streamlit dashboard with BERT attention heatmap" width="850">
</p>

Explore BERT's **12 layers and 12 attention heads**, inspect how individual tokens attend to each other, and export attention matrices as CSV.

<details open>
<summary><b>Token-level attention</b></summary>
<p align="center">
  <img src="assets/token-level-attention.png" alt="Bar chart showing attention weights for a selected token" width="850">
</p>
</details>

## Attention from Scratch

<p align="center">
  <img src="assets/attention-formula.png" alt="Attention(Q, K, V) = softmax(QK transpose / square root of d_k) V" width="560">
</p>

- **Query (Q):** what a token is looking for.
- **Key (K):** what each token can match.
- **Value (V):** information combined using attention weights.

The notebook implements the formula using NumPy, verifies normalized attention weights, and demonstrates causal masking before exploring pretrained BERT.

<p align="center">
  <img src="assets/self-attention-heatmap.png" alt="NumPy self-attention heatmap for I love AI" width="420">
</p>

## Getting Started

```bash
git clone https://github.com/sahilmane69/attention_visualizer.git
cd attention_visualizer
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open `http://localhost:8501`. The first run downloads the pretrained model.

## Project Structure

- [attention_visualizer.ipynb](attention_visualizer.ipynb) — attention mathematics, NumPy and BERT experiments.
- [app.py](app.py) — interactive dashboard.
- [requirements.txt](requirements.txt) — Python dependencies.

## References

[Attention Is All You Need](https://arxiv.org/abs/1706.03762) · [BERT](https://huggingface.co/google-bert/bert-base-uncased) · [BertViz](https://github.com/jessevig/bertviz)

> Attention weights show token-to-token information mixing, not a complete explanation of the model's reasoning.
