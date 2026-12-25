# Attention Mechanism Visualizer

 Understand how Transformers process context by building attention from scratch, then visualizing attention weights inside a real pretrained language model.

**Tech stack:** Python · NumPy · PyTorch · Hugging Face Transformers · Matplotlib · Plotly · Google Colab

---

## 1. What are we building?

Imagine you give a Transformer this sentence:

> The robot picked up the box because it was heavy.

When processing `it`, the model can combine information from other tokens, such as `robot`, `box` and `heavy`.

Rather than treating every token equally, attention learns weights for how much information to mix from each token.

We will build a tool where you can:

- Enter any sentence and see how it is tokenized.
- Calculate attention weights ourselves using NumPy.
- Display token-to-token attention as a heatmap.
- Extract real attention matrices from BERT.
- Explore different layers, heads and individual tokens.
- Compare how attention changes when the sentence changes.

No training, dataset collection, API key or paid model is required. The first model download needs internet access.

## 2. Before we start

You only need beginner Python, arrays, matrix multiplication and a little PyTorch. We will learn the required Transformer concepts during the project.

| Tool | Why we're using it |
| --- | --- |
| NumPy | Implement the attention formula without hiding the mathematics |
| Matplotlib | Draw our first heatmap |
| PyTorch | Run a pretrained Transformer locally or on Colab |
| Hugging Face Transformers | Load a tokenizer, model and attention tensors |
| Plotly | Interactive graphs with hover values |
| Streamlit (optional) | Turn the notebook into a shareable web application |

**Development environment:** Start in Google Colab. CPU is enough for short sentences; a GPU is optional. Later, move the code to VS Code if you want to make a web app.

## 3. Understand the attention mechanism

### Why attention?

Words can depend on other words, even if they are far apart. A Transformer builds contextual representations by combining information across token positions.

Self-attention allows each token to take information from other allowed tokens in the same sequence.

### Query, Key and Value (Q, K, V)

![Query, Key and Value explained](images/qkv.png)

Think of looking for a book in a library:

- **Query:** what are you looking for?
- **Key:** what information is available to match your search?
- **Value:** what information do you actually retrieve from the matching books?

In a Transformer, these are learned numerical vectors, not literal search terms.

Each input token is represented by a vector. The model learns three different projection matrices:

```text
Q = X × Wq
K = X × Wk
V = X × Wv
```

Here, X contains token representations. Wq, Wk and Wv are learned during training. For our toy example, we choose small Q, K and V matrices manually so we can see every calculation.

### The formula

```math
\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
```

| Step | Calculation | Meaning |
| --- | --- | --- |
| 1 | Q × Kᵀ | Compare queries against all keys |
| 2 | Divide by √dₖ | Keep dot products from becoming excessively large |
| 3 | Softmax across each row | Turn scores into weights that sum to 1 |
| 4 | Multiply weights by V | Mix value vectors into contextual token representations |

Here dₖ is the length of each key/query vector.

**Important:** An attention matrix contains the weights, not the output representations. We visualize the weights before multiplying by V.

## 4. Phase 1 — Set up the notebook

Open [Google Colab](https://colab.research.google.com/) and create a notebook named `attention_visualizer.ipynb`.

Run this in the first cell:

```python
%pip install -q numpy matplotlib torch "transformers>=4.48,<5" "plotly>=5.5"
```

Then import our libraries:

```python
import numpy as np
import matplotlib.pyplot as plt
```

The version range keeps the example on the Transformers 4.x API. If an environment needs a restart after installing packages, restart the runtime and rerun the imports.

## 5. Phase 2 — Build self-attention from scratch

Let's use a simple three-token sentence:

```text
I love AI
```

Each token will have a two-dimensional query, key and value vector. These are artificial teaching values, not actual embeddings from a trained model.

```python
tokens = ["I", "love", "AI"]

Q = np.array([
    [1., 0.],
    [0., 1.],
    [1., 1.]
])

K = Q.copy()

V = np.array([
    [2., 0.],
    [0., 2.],
    [2., 2.]
])
```

### Step 1: Calculate similarity scores

```python
d_k = K.shape[-1]
scores = (Q @ K.T) / np.sqrt(d_k)

print(np.round(scores, 2))
```

Expected output:

```text
[[0.71 0.00 0.71]
 [0.00 0.71 0.71]
 [0.71 0.71 1.41]]
```

- Q and K each have shape (3, 2).
- K.T has shape (2, 3).
- The score matrix has shape (3, 3): every query against every key.

### Step 2: Apply softmax

```python
def softmax(x):
    exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)

weights = softmax(scores)
print(np.round(weights, 2))
```

Expected output:

```text
[[0.40 0.20 0.40]
 [0.20 0.40 0.40]
 [0.25 0.25 0.50]]
```

Softmax makes the values non-negative and normalizes each row. Subtracting the maximum improves numerical stability.

![Calculated scaled scores and attention weights](images/attention-heatmaps.png)

How to read this graph:

- Every **row** represents the token asking for information (query).
- Every **column** represents the token it is attending to (key).
- A darker cell represents a greater weight.
- Each row sums to approximately 1, allowing for rounding.

### Step 3: Mix the values

```python
output = weights @ V

print(np.round(output, 2))
assert np.allclose(weights.sum(axis=-1), 1)
```

Expected output:

```text
[[1.60 1.20]
 [1.20 1.60]
 [1.50 1.50]]
```

Consider the token AI. Its output is approximately the weighted combination:

```text
0.248 × [2, 0] + 0.248 × [0, 2] + 0.503 × [2, 2]
≈ [1.50, 1.50]
```

![Attention distribution of the query AI](images/token-focus.png)

Notice that the output is a feature vector, not a new word.

### Step 4: Put everything into a function

```python
def scaled_dot_product_attention(Q, K, V, mask=None):
    scores = (Q @ K.T) / np.sqrt(K.shape[-1])

    if mask is not None:
        # True = allowed; each query must have at least one allowed key.
        if not np.all(np.any(mask, axis=-1)):
            raise ValueError("A query has no allowed keys")
        scores = np.where(mask, scores, -np.inf)

    weights = softmax(scores)
    return weights @ V, weights

output, weights = scaled_dot_product_attention(Q, K, V)
```

This function implements single-head attention for two-dimensional Q, K and V matrices.

## 6. Phase 3 — Visualize the attention matrix

Create a reusable plotting function:

```python
def plot_attention(weights, tokens):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(weights, cmap="Blues", vmin=0, vmax=1)

    ax.set_xticks(range(len(tokens)), tokens, rotation=45)
    ax.set_yticks(range(len(tokens)), tokens)
    ax.set_xlabel("Key token")
    ax.set_ylabel("Query token")
    ax.set_title("Self-Attention Heatmap")

    if len(tokens) <= 12:
        for i in range(len(tokens)):
            for j in range(len(tokens)):
                ax.text(j, i, f"{weights[i, j]:.2f}",
                        ha="center", va="center",
                        color="white" if weights[i, j] > .6 else "black")

    fig.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.show()

plot_attention(weights, tokens)
```

You have now made the first working attention visualizer from scratch.

Try changing Q and K and see how the heatmap responds. If you change only V, the attention weights remain the same but the output vectors change.

## 7. Phase 4 — Extract attention from a real Transformer

We used manually chosen numbers so far. Now let's use **BERT base**, a pretrained Transformer encoder that can attend to tokens on both sides of a position.

This model has 12 encoder layers, 12 attention heads per layer and a hidden size of 768.

- A **layer** builds a new representation from the previous layer's output.
- A **head** is a parallel attention operation with its own learned projections.
- Different heads can exhibit different patterns. There is no guarantee that a specific head always learns a particular grammatical rule.

### Load the model

```python
import torch
from transformers import AutoTokenizer, AutoModel

model_name = "google-bert/bert-base-uncased"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(
    model_name,
    attn_implementation="eager"
)
model.eval()
```

- The tokenizer converts text into token IDs.
- AutoModel loads the pretrained encoder.
- Eager attention is requested to expose the actual attention matrices.
- `eval()` disables dropout for inference.

### Tokenize and run inference

```python
def extract_attention(sentence):
    inputs = tokenizer(
        sentence,
        return_tensors="pt",
        truncation=True,
        max_length=128
    )

    with torch.inference_mode():
        outputs = model(**inputs, output_attentions=True)

    if outputs.attentions is None:
        raise RuntimeError("Attention weights were not returned")

    labels = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0].tolist())
    return labels, outputs.attentions

sentence = "The robot picked up the box because it was heavy."
tokens, attentions = extract_attention(sentence)

print(tokens)
print(len(attentions))
print(attentions[0].shape)
```

BERT usually adds `[CLS]` and `[SEP]` around the sentence. It may also split words into smaller subword tokens, often marked with `##`.

For the displayed sentence, the expected tensor shape is:

```text
12 layers
torch.Size([1, 12, 13, 13])
```

The number of tokens depends on the tokenizer and input. The general shape of each layer is:

```text
(batch_size, number_of_heads, query_tokens, key_tokens)
```

### Pick a layer and head

```python
layer = 0
head = 0

matrix = attentions[layer][0, head].cpu().numpy()

print(matrix.shape)
assert matrix.shape == (len(tokens), len(tokens))
assert np.allclose(matrix.sum(axis=-1), 1, atol=1e-5)

plot_attention(matrix, tokens)
```

Layer and head indices start at 0 in Python, so 0–11 are valid here.

What you should observe: a square matrix of real attention weights. The exact values vary by layer, head and input sentence. We have not claimed any particular pattern for BERT without running it.

## 8. Phase 5 — Make the graph interactive

Use Plotly to inspect any cell by hovering over it.

```python
import plotly.express as px

def interactive_heatmap(matrix, tokens):
    # Position numbers distinguish repeated tokens.
    labels = [f"{i}: {t}" for i, t in enumerate(tokens)]
    return px.imshow(
        matrix,
        x=labels,
        y=labels,
        labels={"x": "Key token", "y": "Query token",
                "color": "Attention"},
        color_continuous_scale="Blues",
        zmin=0,
        zmax=1,
        aspect="auto",
        text_auto=".2f" if len(tokens) <= 12 else False
    )

interactive_heatmap(matrix, tokens).show()
```

### Inspect one token

```python
query_index = 9  # Change this to another valid token position.

print("Query:", tokens[query_index])

fig = px.bar(
    x=[f"{i}: {t}" for i, t in enumerate(tokens)],
    y=matrix[query_index],
    labels={"x": "Key token", "y": "Attention weight"}
)
fig.show()
```

### Compare layers and heads

```python
for layer, head in [(0, 0), (5, 0), (11, 0), (11, 7)]:
    matrix = attentions[layer][0, head].cpu().numpy()
    fig = interactive_heatmap(matrix, tokens)
    fig.update_layout(title=f"Layer {layer + 1} · Head {head + 1}")
    fig.show()
```

Don't assume that the last layer is always better or that a high weight proves a causal explanation for the model's behavior.

## 9. Phase 6 — Explore causal attention

BERT uses bidirectional self-attention. A decoder-only language model such as GPT instead uses a causal mask to prevent a token from attending to future positions during generation.

![Causal mask illustration](images/causal-mask.png)

Blue cells are allowed. Gray cells are blocked. Notice that a token can attend to itself and earlier tokens.

Go back to the NumPy example in Phase 2 and run:

```python
toy_tokens = ["I", "love", "AI"]
mask = np.tril(np.ones((3, 3), dtype=bool))

causal_output, causal_weights = scaled_dot_product_attention(
    Q, K, V, mask=mask
)

plot_attention(causal_weights, toy_tokens)
assert np.allclose(causal_weights[np.triu_indices(3, k=1)], 0)
```

This is a small demonstration of masking, not a complete GPT implementation. The mask must be applied before softmax.

## 10. Phase 7 — Turn it into a resume-worthy app (optional)

First finish and understand the notebook. Then wrap the functions in Streamlit.

Suggested interface:

- Text input for a sentence.
- Layer and head selectors.
- Interactive heatmap with a fixed 0–1 scale for comparisons.
- Query-token selector and bar chart.
- Export attention weights as CSV.
- Optional comparison of two sentences with their own tokens.

Create an `app.py` file in VS Code. Copy the imports and the model loading, `extract_attention`, and `interactive_heatmap` functions from the notebook. Add the following interface below them:

```python
import streamlit as st
import pandas as pd

st.title("Attention Mechanism Visualizer")

sentence = st.text_area("Enter a sentence", "I love artificial intelligence.")
if not sentence.strip():
    st.info("Enter a sentence to inspect its attention.")
    st.stop()

tokens, attentions = extract_attention(sentence)

layer = st.selectbox("Layer", range(len(attentions)), format_func=lambda i: i + 1)
head = st.selectbox("Head", range(attentions[layer].shape[1]), format_func=lambda i: i + 1)
matrix = attentions[layer][0, head].cpu().numpy()

st.plotly_chart(interactive_heatmap(matrix, tokens))
labels = [f"{i}: {t}" for i, t in enumerate(tokens)]

query = st.selectbox("Query token", range(len(tokens)), format_func=lambda i: labels[i])
st.plotly_chart(px.bar(x=labels, y=matrix[query],
                      labels={"x": "Key token", "y": "Attention weight"}))

csv = pd.DataFrame(matrix, index=labels, columns=labels).to_csv(index_label="query")
st.download_button("Export attention CSV", csv, "attention.csv", "text/csv")
```

For a smoother app, move the model/tokenizer loading into a function decorated with `@st.cache_resource` so reruns reuse the model. Keep inference results cached separately only if needed.

Install dependencies in the environment you use to run this app:

```bash
python -m pip install numpy matplotlib torch "transformers>=4.48,<5" "plotly>=5.5" streamlit pandas
python -m streamlit run app.py
```

### Recommended repository structure

```text
attention-mechanism-visualizer/
├── README.md
├── attention_visualizer.ipynb
├── app.py                  # Optional web app
├── requirements.txt
├── images/
└── tests/
    └── test_attention.py   # Add numerical correctness tests
```

The supplied README bundle contains the guide and explanatory images. You create the notebook, app and tests while following the phases.

## 11. Test it like an AI engineer

A working chart is not enough; make sure its data is correct.

| Test | Expected result |
| --- | --- |
| Same score for every key | Uniform weights |
| Each attention row | Sums to approximately 1 |
| Attention matrix | Matches query and key lengths |
| Causal mask | All future positions have weight 0 |
| Change only V in toy example | Weights unchanged; outputs may change |
| Repeated words | Positions remain separately identifiable |

Try the sentences:

- "The robot picked up the box because it was heavy."
- "The bank is next to the river."
- "I deposited money at the bank."

Compare several heads and layers. Record what you actually observe rather than presuming the model resolves the meaning in a particular head.

**Limitations:** Attention weights indicate token-to-token mixing within a particular head and layer. They are not a reliable standalone measure of feature importance or proof of the model's reasoning. The full model also uses residual connections, feed-forward networks and other operations. Attention matrices grow quadratically with sequence length; this app limits input to 128 tokens to keep visualization practical.

## 12. Resources we will use

| Resource | What to learn |
| --- | --- |
| [Attention Is All You Need](https://arxiv.org/abs/1706.03762) | Original Transformer paper; read sections 3.2 and 3.2.1 first |
| [BERT paper](https://arxiv.org/abs/1810.04805) | Understand bidirectional encoder pretraining |
| [BERT documentation](https://huggingface.co/docs/transformers/model_doc/bert) | How to load BERT and retrieve attention tensors |
| [BERT base model](https://huggingface.co/google-bert/bert-base-uncased) | The exact pretrained model we use |
| [BertViz GitHub](https://github.com/jessevig/bertviz) | Existing attention visualization tool for inspiration, not code we need to copy |
| [Plotly heatmaps](https://plotly.com/python/heatmaps/) | Make interactive heatmaps |
| [Streamlit charts](https://docs.streamlit.io/develop/api-reference/charts/st.plotly_chart) | Embed the interactive chart inside a Python app |

Start with the original paper's attention formula, build the toy example, and refer to BertViz after making your own visualizer.

## 13. Completion checklist

- [ ] Understand Q, K, V and the role of softmax.
- [ ] Implement scaled dot-product attention in NumPy.
- [ ] Generate a heatmap and verify row sums.
- [ ] Load BERT and inspect real attention tensors.
- [ ] Compare multiple attention heads and layers.
- [ ] Implement causal masking in the toy model.
- [ ] Add an interactive dashboard and CSV export (optional).
- [ ] Add tests, screenshots and a short demo to GitHub.

### Resume description (after completing these features)

> Built an interactive Transformer attention visualizer using PyTorch, Hugging Face and Plotly, implementing scaled dot-product attention from scratch and inspecting token-level attention across BERT's layers and heads.

The main skill this project demonstrates is **understanding and inspecting Transformer internals**, not simply calling an LLM API.

---

All explanatory graphics in this guide are original. The numerical heatmaps and token-focus graph use the exact NumPy toy matrices shown above, rather than computed BERT results.
