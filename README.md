# Practical 5: Understanding Transformer Architecture and NLP

## Project Overview

This practical project explores the working of Transformer models and
their use in Natural Language Processing (NLP). It begins with
pretrained Transformer pipelines and tokenization, then moves towards
implementing attention mechanisms from scratch, understanding encoder
and decoder architectures, and testing text-generation and
sentiment-analysis models.

The practical work is completed in a Jupyter Notebook using Python,
PyTorch, Hugging Face Transformers, NumPy and other supporting
libraries. The notebook includes code experiments, printed outputs,
tables and visualizations to understand how different parts of a
Transformer work.

## Objectives

-   Understand the introduction, development and impact of Transformer
    models.
-   Explore tokenization, padding and pretrained model pipelines.
-   Implement scaled dot-product self-attention using NumPy.
-   Understand multi-head attention, positional encoding and layer
    normalization.
-   Study Transformer encoder and decoder architectures.
-   Compare bidirectional attention with masked (causal) attention.
-   Explore cross-attention, autoregressive generation and decoding
    strategies.
-   Evaluate a pretrained sentiment-analysis model on IMDB reviews.
-   Observe practical limitations such as context length, computational
    cost and hallucination.
-   Build a small text-processing application using pretrained models.

## Practical Tasks

### Task 1: Introduction, History, Pipelines and Tokenizer

-   Run a pretrained sentiment-analysis pipeline on sample sentences.
-   Review important developments in Transformer history.
-   Discuss the impact and disadvantages of Transformer models.
-   Inspect tokens, input IDs and attention masks.
-   Understand batching and padding.
-   Examine the configuration and size of a pretrained model.

### Task 2: Self-Attention and Scaled Dot-Product Attention

-   Understand Query, Key and Value vectors.
-   Implement scaled dot-product attention using NumPy.
-   Inspect attention scores, weights and output shapes.
-   Experiment with the scaling factor.
-   Compare self-attention with Luong attention.
-   Demonstrate why attention needs positional information.
-   Compare the NumPy implementation with a real DistilBERT attention
    layer.

### Task 3: Multi-Head Attention, Positional Encoding and Layer Normalization

-   Explore multi-head attention and attention heads in a pretrained
    model.
-   Compare the outputs of different attention heads.
-   Implement sinusoidal positional encoding.
-   Observe how position changes token representations.
-   Inspect learned positional embeddings in DistilBERT.
-   Implement layer normalization and compare it with batch
    normalization.

### Task 4: Transformer Encoder and Masked Self-Attention

-   Inspect the structure of a pretrained Transformer encoder.
-   Examine model modules and parameter distribution.
-   Use a fill-mask pipeline.
-   Visualize bidirectional attention.
-   Implement masked (causal) self-attention from scratch.
-   Inspect causal attention in GPT-2.
-   Compare padding masks and causal masks.

### Task 5: Cross-Attention, Decoder Architecture and Inference

-   Understand encoder-only, decoder-only and encoder-decoder model
    families.
-   Explore cross-attention in an encoder-decoder model.
-   Run English-to-French translation and text summarization with
    T5-small.
-   Visualize cross-attention weights.
-   Implement a manual greedy decoding loop and compare it with
    `generate()`.
-   Compare greedy search, beam search and sampling strategies.
-   Measure the effect of the key-value (KV) cache on generation time.

### Task 6: Mini Application, Evaluation and Disadvantages in Practice

-   Evaluate a pretrained sentiment model on 200 IMDB test reviews.
-   Calculate evaluation metrics and inspect a confusion matrix.
-   Compare sentiment results at different input truncation lengths.
-   Measure inference time for different sequence lengths.
-   Perform a basic factual-response check using GPT-2.
-   Build a small text toolkit named `text_toolkit()` for sentiment
    analysis, summarization and English-to-French translation.
-   Record observations and learning reflections.

## Technologies and Libraries Used

  -----------------------------------------------------------------------
  Technology / Library                Purpose
  ----------------------------------- -----------------------------------
  Python                              Main programming language

  Jupyter Notebook                    Writing and running practical code

  NumPy                               Numerical operations and attention
                                      implementation

  Pandas                              Working with tabular data and
                                      results

  PyTorch                             Loading and running Transformer
                                      models

  Hugging Face Transformers           Pretrained models, tokenizers and
                                      text-generation pipelines

  Hugging Face Datasets               Loading the IMDB dataset

  Matplotlib                          Creating plots and visualizations

  Seaborn                             Creating attention heatmaps and
                                      charts
  -----------------------------------------------------------------------

## Pretrained Models

The notebook uses the following pretrained models:

  ---------------------------------------------------------------------------------------------------
  Model                   Model ID                                            Main use
  ----------------------- --------------------------------------------------- -----------------------
  DistilBERT sentiment    `distilbert-base-uncased-finetuned-sst-2-english`   Sentiment analysis
  model                                                                       

  DistilBERT base         `distilbert-base-uncased`                           Encoder, tokenization
                                                                              and fill-mask
                                                                              experiments

  GPT-2                   `gpt2`                                              Autoregressive text
                                                                              generation and causal
                                                                              attention

  T5-small                `t5-small`                                          Translation,
                                                                              summarization and
                                                                              cross-attention
  ---------------------------------------------------------------------------------------------------

These models are downloaded from the Hugging Face model hub when they
are first loaded. An internet connection may therefore be required
during the first run.

## Dataset

For the evaluation section, the notebook loads the test split of the
**Stanford NLP IMDB movie-review dataset** using the Hugging Face
`datasets` library.

-   Dataset: `stanfordnlp/imdb`
-   Split: `test`
-   Sample size used: 200 reviews
-   Sampling: shuffled with seed `42`

The sentiment model is pretrained on SST-2, while the evaluation uses
IMDB reviews. This provides an opportunity to observe how a model
performs on a dataset that differs from its fine-tuning data.

## Project Structure

``` text
Practical-5/
│
├── dl_pr5.ipynb
├── README.md
│
└── plots/
    ├── attention and positional encoding visualizations
    ├── encoder and decoder attention heatmaps
    ├── model evaluation plots
    └── other figures saved during notebook execution
```

The notebook creates the `plots` directory automatically. The exact
image files depend on which notebook cells have been executed.

## Installation and Setup

### 1. Clone the repository

``` bash
git clone <your-repository-url>
cd <repository-folder>
```

### 2. Create a virtual environment (recommended)

``` bash
python -m venv .venv
```

Activate it on Windows:

``` bash
.venv\Scripts\activate
```

### 3. Install the required libraries

``` bash
python -m pip install numpy pandas matplotlib seaborn torch transformers datasets
```

### 4. Start Jupyter Notebook

``` bash
python -m pip install notebook
jupyter notebook
```

Open `dl_pr5.ipynb` and run the cells in order.

> **Note:** PyTorch installation can depend on your operating system and
> whether you want CPU or GPU support. If the standard installation does
> not work on your system, follow the official PyTorch installation
> instructions.

## How to Run the Project

1.  Install the required libraries.
2.  Open the notebook in Jupyter Notebook or VS Code.
3.  Run the setup and import cell first.
4.  Execute the remaining cells sequentially, from Task 1 to Task 6.
5.  Allow time for the pretrained models and dataset to download.
6.  Review the printed outputs, evaluation tables and generated plots.

Running the notebook from top to bottom is recommended because later
sections use models, tokenizers and variables initialized in earlier
cells.

## Mini Application: `text_toolkit()`

The final task contains a function named `text_toolkit()` that combines
multiple NLP operations into one small utility.

Its intended operations include:

-   **Sentiment analysis:** predicts whether the input text is positive
    or negative and returns a confidence score.
-   **Summarization:** generates a short summary for longer input.
-   **Translation:** translates the input into French.
-   **Input handling:** handles empty input and limits very long text to
    a configurable maximum character count.

The function uses the pretrained models already loaded in the notebook.
It is a demonstration of combining different Transformer capabilities,
not a separately deployed web application.

## Important Observations and Limitations

-   The sentiment model used in the notebook was fine-tuned on SST-2.
    Results on IMDB reviews may differ because the datasets have
    different characteristics.
-   Truncation can remove information from long reviews because the
    model can only process a limited number of tokens.
-   Self-attention has a computational cost that increases with sequence
    length. Actual timing also depends on hardware and implementation.
-   GPT-2 generates likely continuations of text; fluent output does not
    guarantee factual correctness.
-   The hallucination check in this notebook is a basic keyword-based
    experiment, not a complete factuality evaluation.
-   T5-small is a relatively small model, so translation and
    summarization quality may be limited.
-   Generation speed and model-loading time depend on the system,
    available memory and hardware.

## Learning Outcomes

After completing this practical, the main concepts explored include:

-   How text is converted into tokens and numerical IDs.
-   How Query, Key and Value vectors are used in self-attention.
-   Why attention scores are scaled and normalized.
-   How multiple attention heads and positional information work.
-   How encoder, decoder and encoder-decoder models differ.
-   Why causal masks are required for autoregressive generation.
-   How cross-attention connects encoder and decoder information.
-   How decoding strategies affect generated text.
-   How pretrained models can be evaluated and combined into a small NLP
    utility.
-   Why model outputs need to be evaluated for accuracy, context
    limitations and factual reliability.

## Conclusion

This practical provides a step-by-step exploration of Transformer
architecture, starting with pretrained NLP pipelines and moving towards
the internal attention mechanisms and model architectures. Implementing
attention with NumPy and comparing it with pretrained models helps
connect the theoretical concepts with their practical behaviour.

The final evaluation and `text_toolkit()` function demonstrate how
pretrained Transformer models can be used for sentiment analysis,
summarization and translation, while also highlighting limitations such
as context length, computational cost and unreliable factual generation.

------------------------------------------------------------------------

**Project Type:** Deep Learning / Natural Language Processing\
**Practical:** 5\
**Main File:** `dl_pr5.ipynb`
