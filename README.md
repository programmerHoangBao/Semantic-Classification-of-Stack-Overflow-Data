# Semantic-Classification-of-Stack-Overflow-Data

# Table of Contents

- [Semantic-Classification-of-Stack-Overflow-Data](#semantic-classification-of-stack-overflow-data)
- [Table of Contents](#table-of-contents)
  - [1. Overview](#1-overview)
  - [2. Dataset](#2-dataset)
    - [2.1. Dataset Overview](#21-dataset-overview)
    - [2.2. Dataset Structure](#22-dataset-structure)
    - [2.3. Target Labels](#23-target-labels)
    - [2.4. Tag Distribution](#24-tag-distribution)
    - [2.5. Tag Distribution Across Dataset Splits](#25-tag-distribution-across-dataset-splits)
  - [3. Model Architecture](#3-model-architecture)
    - [3.1. CodeBERT Encoder](#31-codebert-encoder)
    - [3.2. Bidirectional LSTM](#32-bidirectional-lstm)
- [\\overrightarrow{h\_t}](#overrightarrowh_t)
- [\\overleftarrow{h\_t}](#overleftarrowh_t)
    - [3.3. Multi-Head Self-Attention](#33-multi-head-self-attention)
- [\\text{Attention}(Q,K,V)](#textattentionqkv)
    - [3.4. Residual Connection and Layer Normalization](#34-residual-connection-and-layer-normalization)
    - [3.5. Feed-Forward Network](#35-feed-forward-network)
- [FFN(x)](#ffnx)
- [H\_{FFN}](#h_ffn)
    - [3.6. Pooling](#36-pooling)
    - [3.7. Multi-Head Classification](#37-multi-head-classification)
- [p\_k = \\sigma(z\_k)](#p_k--sigmaz_k)
  - [4. Training Methods](#4-training-methods)
    - [4.1. Loss Function](#41-loss-function)
- [\\mathcal{L}](#mathcall)
    - [4.2. Optimization and Training Procedure](#42-optimization-and-training-procedure)
- [\\hat{y}\_k^{binary}](#haty_kbinary)
    - [4.3. Training Configuration](#43-training-configuration)
    - [4.4. Evaluation Metrics](#44-evaluation-metrics)
  - [5. Experimental Results](#5-experimental-results)
    - [5.1. Performance on the Test Set](#51-performance-on-the-test-set)
    - [5.2. Comparison with Traditional Machine Learning Methods](#52-comparison-with-traditional-machine-learning-methods)
  - [6. Installation Guide](#6-installation-guide)
    - [6.1 Requirements](#61-requirements)
    - [6.2 Step-by-step guide](#62-step-by-step-guide)

## 1. Overview

- The model we are building is a deep learning architecture designed for the problem of multi-label classification on source code text or programming-related text.
- The architecture is constructed as a combination of:
  CodeBERT → Bi-LSTM → Multi-Head Self-Attention → Feed-Forward Network → Multi-Head Classification
- In this setup, CodeBERT is used as a pre-trained language model to generate contextual representations for the input sequence. Then, the Bidirectional LSTM (Bi-LSTM) learns sequential dependencies in both directions. Multi-Head Self-Attention further identifies important positions within the sequence. Finally, the extracted features are passed through multiple independent classification heads to simultaneously predict multiple labels.
- This model is suitable for tasks where a single data sample can belong to multiple classes at the same time. For example, a programming question may be assigned labels such as: 'python', 'java', 'c++',...
- Therefore, instead of selecting only one class, the model outputs independent probabilities for each label.

## 2. Dataset

### 2.1. Dataset Overview

The dataset is constructed from **Stack Overflow question-answer data** and is used for **multi-label semantic classification**. Each sample represents a question together with its accepted answer and associated Stack Overflow tags. The data is taken from the source [Post on StackOverflow Dataset](https://www.kaggle.com/datasets/nhbuniversity/post-on-stackoverflow).

The dataset contains **100,000 samples**, divided into three subsets:

| Dataset    | Number of Samples | Percentage |
| ---------- | ----------------: | ---------: |
| Training   |            80,000 |        80% |
| Validation |            10,000 |        10% |
| Testing    |            10,000 |        10% |
| **Total**  |       **100,000** |   **100%** |

The dataset is designed to predict one or more programming-related tags from the textual content of a question and its answer.

---

### 2.2. Dataset Structure

Each sample contains the following attributes:

| Column        | Data Type | Description                                      |
| ------------- | --------- | ------------------------------------------------ |
| `question_id` | `int64`   | Unique identifier of the Stack Overflow question |
| `answer_id`   | `int64`   | Unique identifier of the corresponding answer    |
| `title`       | `str`     | Title of the Stack Overflow question             |
| `question`    | `str`     | Main textual content of the question             |
| `answer`      | `str`     | Content of the corresponding answer              |
| `tags`        | `object`  | List of one or more programming-related tags     |
| `q_score`     | `float64` | Score of the question                            |
| `a_score`     | `float64` | Score of the answer                              |
| `q_license`   | `str`     | License associated with the question             |
| `a_license`   | `str`     | License associated with the answer               |

All **100,000 samples contain non-null values** for every column.

---

### 2.3. Target Labels

The `tags` column is the **target variable** for the semantic classification task.

Unlike a single-label classification problem, a Stack Overflow question can have multiple tags. Therefore, the task is formulated as a **multi-label classification problem**.

The dataset contains **10 unique tags**:

```text
android
c#
c++
html
ios
java
javascript
jquery
php
python
```

Each sample contains between **1 and 4 tags** in the training set.

For example:

```text
Question:
How can I read a CSV file using Python and pandas?

Tags:
["python", "pandas"]
```

Therefore, a single question may belong to multiple categories simultaneously.

---

### 2.4. Tag Distribution

The training set contains a total of **86,747 tag occurrences** across 80,000 samples.

| Tag          |  Frequency | Percentage |
| ------------ | ---------: | ---------: |
| `c#`         |     21,183 |     24.42% |
| `java`       |     14,210 |     16.38% |
| `c++`        |     10,367 |     11.95% |
| `python`     |      9,532 |     10.99% |
| `javascript` |      8,517 |      9.82% |
| `php`        |      7,841 |      9.04% |
| `jquery`     |      5,960 |      6.87% |
| `html`       |      4,498 |      5.19% |
| `android`    |      3,667 |      4.23% |
| `ios`        |        972 |      1.12% |
| **Total**    | **86,747** |   **100%** |

The average number of tags per sample in the training set is approximately:

```text
1.08 tags/sample
```

The minimum and maximum numbers of tags per sample are:

```text
Minimum: 1 tag
Maximum: 4 tags
```

---

### 2.5. Tag Distribution Across Dataset Splits

The same 10 target labels are present in all three dataset splits.

| Tag          |  Train | Validation |  Test |
| ------------ | -----: | ---------: | ----: |
| `c#`         | 21,183 |      2,651 | 2,595 |
| `java`       | 14,210 |      1,807 | 1,768 |
| `c++`        | 10,367 |      1,247 | 1,282 |
| `python`     |  9,532 |      1,250 | 1,254 |
| `javascript` |  8,517 |      1,092 | 1,110 |
| `php`        |  7,841 |        934 |   993 |
| `jquery`     |  5,960 |        744 |   753 |
| `html`       |  4,498 |        573 |   563 |
| `android`    |  3,667 |        462 |   436 |
| `ios`        |    972 |        105 |   128 |

The number of unique labels is consistent across all splits:

```text
Training   : 10 unique tags
Validation : 10 unique tags
Testing    : 10 unique tags
```

This ensures that every target class available during training is also represented in the validation and test sets.

---

## 3. Model Architecture

The proposed model, referred to as **BBLA-MultiLabel**, is a deep neural architecture designed for multi-label classification of source code. The architecture combines the contextual representation capability of **CodeBERT**, the sequential modeling capability of a **Bidirectional Long Short-Term Memory (Bi-LSTM)** network, and the global dependency modeling capability of **Multi-Head Self-Attention**. The resulting contextual representation is subsequently processed by a residual feed-forward block and passed to multiple independent classification heads.

The overall architecture is illustrated in Figure 1. Given an input source-code sequence, CodeBERT first transforms the tokenized code into contextual embeddings. These embeddings are then processed by a two-layer Bi-LSTM to capture sequential dependencies in both forward and backward directions. Multi-Head Self-Attention is subsequently applied to model interactions between different positions in the sequence. Residual connections and Layer Normalization are employed to improve the stability of the deep representation-learning process. Finally, the resulting sequence representation is pooled and passed through ten independent classification heads, corresponding to the ten target labels.

The complete information flow can be summarized as:

![Model-Architecture](/model-architecture.png)

### 3.1. CodeBERT Encoder

The first component of the proposed architecture is **CodeBERT**, a pretrained Transformer-based model specifically designed for programming languages and natural language. In this study, the `microsoft/codebert-base` model is employed as the code representation encoder.

For an input sequence consisting of \(L\) tokens,

$$
X = [x_1,x_2,\ldots,x_L],
$$

CodeBERT produces a contextual representation for each token:

$$
H = \text{CodeBERT}(X),
$$

where

$$
H \in \mathbb{R}^{L \times 768}.
$$

For a batch of \(B\) samples, the resulting tensor has the shape

$$
H \in \mathbb{R}^{B \times L \times 768}.
$$

Unlike conventional word or token embeddings, the representation generated by CodeBERT is contextual. Therefore, the representation of a token can incorporate information from other tokens in the source-code sequence.

In the proposed architecture, all parameters of CodeBERT are frozen during training. Specifically,

$$
\nabla_{\theta_{CodeBERT}}\mathcal{L}=0,
$$

meaning that the pretrained encoder does not receive gradient updates. This design reduces the number of trainable parameters and significantly decreases GPU memory consumption and training cost. More importantly, the pretrained CodeBERT representation is preserved while the subsequent Bi-LSTM, attention, and classification layers are optimized for the target multi-label classification task.

The output of CodeBERT is used as the input sequence representation for the Bi-LSTM module.

### 3.2. Bidirectional LSTM

Although CodeBERT provides contextual token representations, the proposed architecture further employs a **Bidirectional Long Short-Term Memory (Bi-LSTM)** network to explicitly model sequential dependencies in the source code.

The Bi-LSTM consists of two LSTM layers, with each layer containing a forward and a backward recurrent network. For each time step \(t\), the forward LSTM processes the sequence from left to right:

$$
\overrightarrow{h_t}
=
\text{LSTM}_{forward}(h_{t-1}, H_t),
$$

while the backward LSTM processes the sequence from right to left:

$$
\overleftarrow{h_t}
=
\text{LSTM}_{backward}(h_{t+1}, H_t).
$$

The two hidden representations are concatenated:

$$
h_t =
[
\overrightarrow{h_t};
\overleftarrow{h_t}
].
$$

In this implementation, the hidden size of each direction is 512. Consequently, the output dimensionality at each sequence position becomes

$$
512 + 512 = 1024.
$$

Therefore, given the CodeBERT output

$$
[B,L,768],
$$

the Bi-LSTM produces

$$
H_{LSTM}\in\mathbb{R}^{B\times L\times1024}.
$$

The bidirectional structure enables the model to capture information from both preceding and subsequent tokens. This is particularly relevant for source-code sequences, where the semantic role of a token may depend on both its preceding and following context.

The Bi-LSTM contains two stacked recurrent layers. Dropout is applied between recurrent layers to reduce overfitting.

### 3.3. Multi-Head Self-Attention

Following the Bi-LSTM, a **Multi-Head Self-Attention** mechanism is introduced to capture long-range dependencies among different positions in the source-code sequence.

The Bi-LSTM processes the sequence sequentially, whereas self-attention allows each position to directly interact with all other non-padding positions. Given the Bi-LSTM representation \(H\_{LSTM}\), queries, keys, and values are derived from the same representation:

$$
Q = K = V = H_{LSTM}.
$$

For a single attention head, the attention operation can be expressed as:

$$
\text{Attention}(Q,K,V)
=
\text{softmax}
\left(
\frac{QK^T}{\sqrt{d_k}}
\right)V.
$$

The proposed architecture uses **8 attention heads**. The 1024-dimensional representation is distributed across the attention heads, allowing different heads to learn different types of dependencies.

The outputs from all attention heads are combined to produce:

$$
H_{Attn}\in\mathbb{R}^{B\times L\times1024}.
$$

An attention mask is also employed to prevent padding tokens from participating in the attention computation. Given the original attention mask \(M\), padding positions are converted into a key-padding mask:

$$
M_{pad} = \neg M.
$$

Consequently, the self-attention mechanism focuses on valid source-code tokens rather than padded positions.

The use of self-attention after the Bi-LSTM provides a complementary mechanism for representation learning. While the Bi-LSTM emphasizes sequential dependencies, self-attention enables direct interactions between distant positions, allowing the model to capture global relationships within the source-code sequence.

### 3.4. Residual Connection and Layer Normalization

To improve the stability of representation learning, the proposed architecture incorporates a **residual connection followed by Layer Normalization** around the self-attention module.

The attention output is added to the original Bi-LSTM representation:

$$
H' =
\text{LayerNorm}
(H_{LSTM}+H_{Attn}).
$$

This residual connection allows the original representation to be directly propagated to subsequent layers. It also reduces the risk that the attention mechanism will degrade useful information already captured by the Bi-LSTM.

Layer Normalization is then applied to normalize the hidden representation across its feature dimension. Compared with Batch Normalization, Layer Normalization is particularly suitable for sequence-based architectures because the normalization is performed independently for each sequence position.

The resulting representation maintains the same dimensionality:

$$
H'\in\mathbb{R}^{B\times L\times1024}.
$$

This design follows the general principle used in Transformer-based architectures, where residual connections and normalization are employed to improve optimization and training stability.

### 3.5. Feed-Forward Network

After the attention and normalization block, a position-wise **Feed-Forward Network (FFN)** is applied to further transform the learned representation.

The FFN consists of two linear transformations with a ReLU activation and dropout:

$$
FFN(x)
=
W_2\,
\text{Dropout}
\left(
\text{ReLU}(W_1x+b_1)
\right)
+b_2.
$$

In the proposed implementation, the input dimensionality is 1024. The first linear layer expands the representation to 2048 dimensions:

$$
1024 \rightarrow 2048.
$$

The second linear layer projects the representation back to 1024 dimensions:

$$
2048 \rightarrow 1024.
$$

Therefore,

$$
FFN:
\mathbb{R}^{1024}
\rightarrow
\mathbb{R}^{2048}
\rightarrow
\mathbb{R}^{1024}.
$$

The expansion to a higher-dimensional intermediate representation provides additional capacity for learning nonlinear transformations of the contextual features.

A second residual connection and Layer Normalization are then applied:

$$
H_{FFN}
=
\text{LayerNorm}
\left(
H' + FFN(H')
\right).
$$

The final sequence representation therefore remains:

$$
H_{FFN}\in\mathbb{R}^{B\times L\times1024}.
$$

This structure allows the model to perform additional nonlinear feature transformation while preserving the original contextual information through the residual connection.

### 3.6. Pooling

After contextual feature extraction, the sequence representation must be converted into a fixed-dimensional vector before being passed to the classification layers.

In the current implementation, the model performs **last-token pooling**:

$$
z = H_{FFN}[:,L-1,:].
$$

Thus, the sequence representation

$$
[B,L,1024]
$$

is reduced to

$$
[B,1024].
$$

The resulting vector \(z\) serves as the global representation used for multi-label prediction.

It is important to note that the implementation uses the final position of the padded sequence rather than explicitly selecting the last non-padding token. Therefore, the effectiveness of this pooling strategy depends on the input construction and padding configuration. If sequences are padded to a fixed maximum length, the final position may correspond to a padding token for shorter sequences. In such a setting, masked pooling, mean pooling, or explicitly selecting the final valid token could provide a more robust alternative.

Nevertheless, the current implementation intentionally uses the representation at the final sequence position as the input to the classification heads.

### 3.7. Multi-Head Classification

The final component of the architecture consists of **ten independent classification heads**, corresponding to the ten target labels in the multi-label classification task.

Unlike multi-class classification, where exactly one class is selected, multi-label classification allows a single source-code sample to be associated with multiple labels simultaneously. Therefore, each label is modeled as an independent binary classification problem.

For each label \(k\), the corresponding classification head receives the pooled representation \(z\in\mathbb{R}^{1024}\) and performs the following transformations:

$$
1024
\rightarrow
256
\rightarrow
128
\rightarrow
1.
$$

The first fully connected layer projects the 1024-dimensional representation to 256 dimensions, followed by a ReLU activation, Batch Normalization, and dropout. A second fully connected layer reduces the representation from 256 to 128 dimensions, followed by another ReLU activation and dropout. Finally, a linear layer produces a single logit for the corresponding label.

A sigmoid activation converts this logit into a probability:

$$
p_k = \sigma(z_k)
=
\frac{1}{1+e^{-z_k}}.
$$

The output of the complete classification module is therefore:

$$
P =
[p_1,p_2,\ldots,p_{10}]
\in [0,1]^{10}.
$$

Each probability \(p_k\) represents the model's estimated probability that the corresponding label is applicable to the input source code.

Because the ten classification heads operate independently, multiple labels can simultaneously obtain high probabilities. A decision threshold can subsequently be applied to convert probabilities into binary predictions:

$$
\hat{y}_k =
\begin{cases}
1 & p_k \geq \tau_k,\\
0 & p_k < \tau_k,
\end{cases}
$$

where \(\tau_k\) denotes the classification threshold for label \(k\). When a common threshold is used, \(\tau_k=\tau\) for all labels.

The independent classification-head design is particularly appropriate for the multi-label nature of the task because it does not impose a mutually exclusive constraint between labels. For example, a source-code sample can simultaneously be classified as belonging to multiple programming-language or technology categories.

Thus, the proposed architecture exploits complementary properties of different neural components. CodeBERT provides pretrained contextual representations of source code, Bi-LSTM captures bidirectional sequential dependencies, Multi-Head Self-Attention models global interactions between tokens, while residual connections, normalization, and the feed-forward network improve feature transformation and optimization. Finally, the ten independent classification heads transform the shared representation into label-specific predictions for the multi-label classification task.

## 4. Training Methods

The BBLA-MultiLabel model is trained using a supervised multi-label classification framework. The training process consists of optimizing the model parameters using Binary Cross-Entropy loss and the AdamW optimization algorithm. Since the task allows each source-code sample to be associated with multiple labels simultaneously, each target label is treated as an independent binary classification task.

### 4.1. Loss Function

Binary Cross-Entropy (BCE) loss is employed as the objective function for training the proposed multi-label classification model. Let \(K\) denote the number of target labels, \(y_k\in\{0,1\}\) denote the ground-truth value of label \(k\), and \(\hat{y}\_k\in[0,1]\) denote the predicted probability generated by the corresponding classification head.

For a single sample, the BCE loss is defined as:

$$
\mathcal{L}
=
-\frac{1}{K}
\sum_{k=1}^{K}
\left[
y_k\log(\hat{y}_k)
+
(1-y_k)\log(1-\hat{y}_k)
\right].
$$

In this study, the model predicts ten target labels, resulting in \(K=10\). Each classification head independently produces a probability for its corresponding label through a sigmoid activation function. The overall loss is calculated by averaging the binary cross-entropy losses across all labels.

The use of BCE is appropriate for the proposed task because the labels are not mutually exclusive. Therefore, multiple classification heads can simultaneously produce positive predictions for the same source-code sample.

### 4.2. Optimization and Training Procedure

The model is optimized using the **AdamW** optimizer. The learning rate is set to \(1\times10^{-4}\), while the weight decay coefficient is set to \(1\times10^{-5}\).

During training, the pretrained CodeBERT encoder is frozen, and its parameters are not updated. Consequently, the optimization process focuses on the trainable components, including the Bi-LSTM, Multi-Head Self-Attention, Feed-Forward Network, normalization layers, and classification heads.

For each mini-batch, the training procedure follows four main steps. First, the input token sequences and attention masks are passed through the model to obtain the predicted probabilities. Second, the BCE loss is calculated between the predicted probabilities and the ground-truth labels. Third, backpropagation is performed to calculate the gradients of the trainable parameters. Finally, the parameters are updated using AdamW.

To improve optimization stability, gradient clipping is applied before the parameter update. The maximum gradient norm is set to 1.0:

$$
\|\nabla_{\theta}\mathcal{L}\|_{\max}=1.0.
$$

This constraint limits excessively large gradient updates and is particularly useful for architectures containing recurrent components such as the Bi-LSTM.

The model is trained for a maximum of **10 epochs**. After each epoch, the model is evaluated on the validation set. A fixed prediction threshold of **0.5** is applied to convert the output probabilities into binary label predictions:

$$
\hat{y}_k^{binary}
=
\begin{cases}
1, & \hat{y}_k > 0.5,\\
0, & \hat{y}_k \leq 0.5.
\end{cases}
$$

The validation performance is then used to determine whether the current model should be retained as the best checkpoint. In particular, **Macro-F1** is used as the primary model-selection criterion. Whenever the validation Macro-F1 exceeds the best score observed so far, the corresponding model parameters are saved.

The overall training procedure can therefore be summarized as:

$$
\text{Input Code}
\rightarrow
\text{BBLA-MultiLabel}
\rightarrow
\text{Predicted Probabilities}
\rightarrow
\text{BCE Loss}
\rightarrow
\text{Backpropagation}
\rightarrow
\text{Gradient Clipping}
\rightarrow
\text{AdamW Update}.
$$

### 4.3. Training Configuration

The main training hyperparameters used in the experiments are summarized in Table 1.

| Parameter                 |                      Value |
| ------------------------- | -------------------------: |
| Optimizer                 |                      AdamW |
| Learning Rate             |                       1e-4 |
| Weight Decay              |                       1e-5 |
| Loss Function             | Binary Cross-Entropy (BCE) |
| Gradient Clipping         |                        1.0 |
| Number of Epochs          |                         10 |
| Prediction Threshold      |                        0.5 |
| CodeBERT                  |                     Frozen |
| Number of Labels          |                         10 |
| Model Selection Criterion |        Validation Macro-F1 |

### 4.4. Evaluation Metrics

The performance of the proposed model is evaluated using the following multi-label classification metrics:

- **Exact Match Ratio**
- **Subset Accuracy**
- **Macro-Precision**
- **Macro-Recall**
- **Macro-F1**
- **Micro-Precision**
- **Micro-Recall**
- **Micro-F1**

In addition to predictive performance, **total inference time** and **average inference time per sample** are also recorded to assess the computational efficiency of the proposed model.

## 5. Experimental Results

### 5.1. Performance on the Test Set

The proposed BBLA-MultiLabel model was evaluated on the held-out test set to assess its generalization performance. The model achieved an **Exact Match Ratio of 0.8616**, indicating that 86.16% of the test samples were assigned the complete set of labels correctly. The same value was obtained for Subset Accuracy because both metrics are implemented as an exact match between the predicted and ground-truth label vectors in the current evaluation procedure.

The model achieved a **Macro-Precision of 0.9292**, **Macro-Recall of 0.8778**, and **Macro-F1 of 0.9017**. The corresponding micro-averaged results were **Micro-Precision of 0.9343**, **Micro-Recall of 0.8935**, and **Micro-F1 of 0.9134**.

These results demonstrate that the proposed architecture provides a strong balance between precision and recall across the ten target labels. In particular, the Macro-F1 score of 0.9017 indicates that the model maintains strong classification performance when all labels are given equal importance, while the Micro-F1 score of 0.9134 indicates strong overall performance across all label instances.

The test loss was **0.0505**. During inference, the model required **31.39 seconds** to process the complete test set, corresponding to an average inference time of approximately **3.14 ms per sample**.

The complete test-set results are presented in Table 2.

| Metric                             | BBLA-MultiLabel |
| ---------------------------------- | --------------: |
| Exact Match Ratio                  |          0.8616 |
| Subset Accuracy                    |          0.8616 |
| Macro-Precision                    |          0.9292 |
| Macro-Recall                       |          0.8778 |
| Macro-F1                           |      **0.9017** |
| Micro-Precision                    |          0.9343 |
| Micro-Recall                       |          0.8935 |
| Micro-F1                           |      **0.9134** |
| Test Loss                          |          0.0505 |
| Total Inference Time (s)           |           31.39 |
| Average Inference Time (ms/sample) |            3.14 |

### 5.2. Comparison with Traditional Machine Learning Methods

To further evaluate the effectiveness of the proposed deep learning architecture, three traditional machine learning algorithms were used as baseline methods: **Logistic Regression**, **Multinomial Naive Bayes**, and **Linear Support Vector Machine (SVM)**.

The baseline models were evaluated using Micro-F1 and Macro-F1 scores. The results are summarized in Table 3.

| Model                   | Training Time (s) |   Micro-F1 |   Macro-F1 |
| ----------------------- | ----------------: | ---------: | ---------: |
| Logistic Regression     |            104.41 |     0.8608 |     0.8519 |
| Multinomial Naive Bayes |             51.87 |     0.7890 |     0.7655 |
| Linear SVM              |             74.52 |     0.8705 |     0.8559 |
| **BBLA-MultiLabel**     |       **4122.80** | **0.9134** | **0.9017** |

The proposed BBLA-MultiLabel model outperforms all three traditional machine learning baselines on both Micro-F1 and Macro-F1. Compared with Logistic Regression, the proposed model improves Micro-F1 from 0.8608 to 0.9134 and Macro-F1 from 0.8519 to 0.9017. Similarly, compared with Linear SVM, the proposed architecture improves Micro-F1 from 0.8705 to 0.9134 and Macro-F1 from 0.8559 to 0.9017.

The largest performance difference is observed when comparing BBLA-MultiLabel with Multinomial Naive Bayes. The proposed model achieves a Micro-F1 of 0.9134 compared with 0.7890 for Multinomial Naive Bayes, while Macro-F1 increases from 0.7655 to 0.9017.

The improvements in both Macro-F1 and Micro-F1 suggest that the proposed architecture is not only effective for frequently occurring labels but also provides better overall performance across the complete label set. This result supports the effectiveness of combining pretrained CodeBERT representations with Bi-LSTM and Multi-Head Self-Attention for source-code multi-label classification.

However, the performance improvement comes at a substantially higher training cost. The proposed model requires approximately **4,122.80 seconds** of training time, compared with 104.41 seconds for Logistic Regression, 51.87 seconds for Multinomial Naive Bayes, and 74.52 seconds for Linear SVM. This difference is expected given the considerably more complex neural architecture and the computational cost associated with processing contextual source-code representations.

Therefore, the experimental results indicate a clear trade-off between **predictive performance and computational cost**. Traditional machine learning methods provide substantially shorter training times, whereas the proposed BBLA-MultiLabel model achieves significantly higher multi-label classification performance.

## 6. Installation Guide

### 6.1 Requirements

Hardware requirements:

| CPU           | EC/TC                 | RAM   | GPU                           | VRAM | OS           |
| ------------- | --------------------- | ----- | ----------------------------- | ---- | ------------ |
| AMD EPYC 9B45 | 24 cores / 48 threads | 175GB | NVIDIA RTX PRO 6000 Blackwell | 96GB | Linux x86_64 |

- Python version: 3.11.5

### 6.2 Step-by-step guide

- Steps to run on local device:
  - Step 1: Clone project.
  - Step 2: The dataset should be placed in the data directory.
  - Step 3: Open the terminal in the project directory and install the required libraries using the command `pip install -r requirements.txt`
  - Step 4: Run the project using the command `py main.py` to perform model training and evaluation.
