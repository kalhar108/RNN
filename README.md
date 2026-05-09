# Deep Learning Tutorial Series — From Sequences to Graphs

**Author:** Kalhar Mayurbhai Patel
**SJSU ID:** 019140511

---

## 📚 Overview

This repository is a four-notebook tour of modern deep learning, built as self-contained, runnable tutorials. Each notebook is a story — concept first, math second, code third — and every cell can be executed top-to-bottom on Google Colab or any laptop with PyTorch installed. The four notebooks together cover the four pillars of contemporary neural architectures: **sequence models**, **language models**, **vision models**, and **graph models**.

Alongside the notebooks, this repo ships **five-minute video scripts** for each one — cell-wise narration designed for a "say-and-scroll" recording, so anyone can produce a clean walkthrough video in one take.

---

## 📂 Repository Structure

```
.
├── final_rnn_lstm_gru_wavenet_zero_to_hero.ipynb        # Notebook 1 — Sequence models
├── final_nlp_deep_learning_10_years_tutorial.ipynb      # Notebook 2 — NLP timeline
├── final_vision_transformers_tutorial.ipynb             # Notebook 3 — Vision Transformers
├── final_gnn_fundamentals_tutorial.ipynb                # Notebook 4 — Graph Neural Networks
│
├── 01_vision_transformers_video_script.md               # 5-min cell-wise script
├── 02_rnn_lstm_gru_wavenet_video_script.md              # 5-min cell-wise script
├── 03_nlp_deep_learning_10_years_video_script.md        # 5-min cell-wise script
├── 04_gnn_fundamentals_video_script.md                  # 5-min cell-wise script
│
└── README.md                                            # this file
```

---

## 📖 The Four Notebooks

### 1. Sequence Models: Zero to Hero — RNN / LSTM / GRU / WaveNet
**File:** `final_rnn_lstm_gru_wavenet_zero_to_hero.ipynb` · **70 cells**

A character-level language modeling task is the constant — what changes is the architecture. The notebook trains five different sequence models on the same corpus and compares them apples to apples:

- **Part 1:** Sequence data, sliding windows, shared training infrastructure
- **Part 2:** Vanilla RNN — and why it fails (vanishing gradients)
- **Part 3:** LSTM — gates and cell state to the rescue
- **Part 4:** GRU — same idea, fewer parameters
- **Part 5:** Deep stacked LSTM, dropout, temperature sampling
- **Part 6:** WaveNet — causal dilated convolutions instead of recurrence
- **Part 7:** Grand comparison — loss curves, parameter counts, generated text

**Why it matters:** sequence models are the conceptual bridge from old-school RNNs to modern Transformers. You can't really understand attention until you've felt the pain of a vanishing gradient.

---

### 2. 10 Years of Deep Learning in NLP
**File:** `final_nlp_deep_learning_10_years_tutorial.ipynb` · **43 cells**

A guided tour through the most important ideas in NLP from 2013 to 2023, with from-scratch implementations of each milestone:

- **Chapter 1:** Tokenization (char / word / subword) and word embeddings (word2vec-style, the king − man + woman analogy)
- **Chapter 2:** RNNs, LSTMs, GRUs, seq2seq, and the original Bahdanau attention
- **Chapter 3:** Self-attention, multi-head attention, positional encodings, and the full Transformer
- **Chapter 4:** Large Language Models — GPT (causal), BERT (bidirectional), XLNet, T5
- **Chapter 5:** Hallucination, RLHF, ChatGPT, GPT-4, and the alignment problem

**Why it matters:** every modern AI system rides on this stack. Knowing the history makes the design choices in current models legible.

---

### 3. Vision Transformers & The Frontier of Computer Vision
**File:** `final_vision_transformers_tutorial.ipynb` · **29 cells**

How Transformers — built for text — took over computer vision after 2020:

- **Chapter 1:** Self-attention from scratch (scaled dot product, multi-head)
- **Chapter 2:** Vision Transformer (ViT) — patch embeddings, encoder blocks, the full model
- **Chapter 3:** CLIP — vision-language contrastive pretraining, zero-shot classification
- **Chapter 4:** DINOv2 — self-supervised features, no labels required
- **Chapter 5:** SAM (Segment Anything) — universal segmentation
- **Chapter 6:** Hybrid architectures — ConvNeXt, Swin Transformer
- **Chapter 7:** Practical model selection, pretrained comparison, quick-start snippets

**Why it matters:** modern computer vision is no longer "CNN by default." Knowing when to reach for ViT, CLIP, DINOv2, or SAM is a real production skill.

---

### 4. Graph Neural Networks: Fundamentals
**File:** `final_gnn_fundamentals_tutorial.ipynb` · **38 cells** · *Part 1 of a 3-part series*

The fourth domain — graphs. Built bottom-up:

- **Chapter 1:** What graphs are, where they appear (social, molecular, knowledge)
- **Chapter 2:** Representations — adjacency matrix, edge list, adjacency list, node features
- **Chapter 3:** Why standard ML fails on graphs (variable size, no canonical ordering)
- **Chapter 4:** Message passing — the universal GNN primitive, with receptive-field visuals
- **Chapter 5:** Graph Convolutional Networks (GCN) implemented from scratch in NumPy
- **Chapter 6:** Same GCN re-implemented in PyTorch with autograd
- **Chapter 7:** Node classification on Zachary's Karate Club — the canonical real-data demo

**Why it matters:** graphs are everywhere outside text and pixels — recommendations, drug discovery, fraud, knowledge graphs — and message passing is the architectural primitive behind almost all of it.

---

## 🎬 Video Scripts

Each notebook ships with a companion `.md` script designed for recording a **5-minute say-and-scroll walkthrough**:

- Time budget per cell (most cells get 4–12 seconds)
- A one- or two-sentence narration line per cell, written in spoken English
- Pacing notes — which sections to slow down on, which to scroll through fast
- An intro and outro that bookend the recording with the author's name and SJSU ID

The scripts are intentionally not auto-generated descriptions — they're chosen to land *the one idea per cell that matters*, so a viewer ends the video with mental models, not facts.

---

## 🛠 How to Run

All notebooks are designed for **Google Colab**:

1. Upload the `.ipynb` file to Colab.
2. Run all cells top to bottom — they are sequenced and self-contained.
3. CPU-only runtimes work for everything except the heaviest training in Notebook 1 (use a T4 GPU there).

For local execution:

```bash
pip install torch torchvision transformers tiktoken \
            torch-geometric networkx \
            numpy matplotlib seaborn plotly scikit-learn
jupyter lab
```

Python 3.10+ recommended.

---

## 🎓 Learning Path Suggestion

If you're going through these for the first time, the recommended order is:

1. **Sequence Models (Notebook 1)** — builds the intuition for *why* attention exists.
2. **NLP 10 Years (Notebook 2)** — adds language and history; lets you see attention click into the Transformer.
3. **Vision Transformers (Notebook 3)** — applies the same architecture to a new domain.
4. **GNN Fundamentals (Notebook 4)** — generalizes "neighborhood aggregation" from sequences and grids to arbitrary graphs.

This progression follows the actual historical and conceptual arc: recurrence → attention → cross-domain transfer → fully general structure.

---

## 📝 What Each Notebook Contains

Every notebook follows the same shape:

- **Markdown chapters** introduce the concept with diagrams, equations, and intuition pumps.
- **From-scratch code cells** implement the core math in NumPy or minimal PyTorch — no black boxes.
- **Visualization cells** plot what the model is doing internally (attention heatmaps, receptive fields, training curves).
- **Comparison cells** put architectures side by side so you see *why* each one wins or loses on a given trade-off.
- **Summary cells** end every chapter with a takeaway box.

The pedagogical goal is the same everywhere: **you should be able to re-derive the equation from the diagram, and re-implement the layer from the equation.** No notebook hides anything behind a `model.fit()` call.

---

## 📜 Acknowledgments & Credits

These notebooks synthesize ideas from the canonical papers:

- *Attention Is All You Need* (Vaswani et al., 2017)
- *An Image Is Worth 16×16 Words* (Dosovitskiy et al., 2020)
- *Learning Transferable Visual Models from Natural Language Supervision* — CLIP (Radford et al., 2021)
- *DINOv2: Learning Robust Visual Features without Supervision* (Oquab et al., 2023)
- *Segment Anything* (Kirillov et al., 2023)
- *Long Short-Term Memory* (Hochreiter & Schmidhuber, 1997)
- *WaveNet: A Generative Model for Raw Audio* (van den Oord et al., 2016)
- *Semi-Supervised Classification with Graph Convolutional Networks* (Kipf & Welling, 2017)
- *Distributed Representations of Words and Phrases* — word2vec (Mikolov et al., 2013)

All implementations are educational re-implementations and are not optimized for production use.

---

## 📬 Contact

**Kalhar Mayurbhai Patel**
SJSU ID: 019140511
San José State University

---

*Built as part of a deep learning tutorial series. Every notebook is meant to be both a learning artifact and a teaching artifact — runnable end-to-end, scriptable into a 5-minute video, and structured so a beginner finishes each one with a working mental model and working code.*
