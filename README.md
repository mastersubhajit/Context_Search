# NLP Assignment 1: That's What I LIKE (Context Search)

A comprehensive implementation and comparison of word embedding models including Skip-gram, GloVe, and their variants using PyTorch and NLTK.

## Overview

This project implements and evaluates three different word embedding approaches:
- **Skip-gram with Positive Sampling**
- **Skip-gram with Negative Sampling** 
- **GloVe (Global Vectors for Word Representation)**
- **Pre-trained GloVe (Gensim)**

The models are trained on the Reuters corpus and evaluated using word analogy tasks and similarity benchmarks.

## Requirements

```
numpy==2.4.1
torch==2.9.1
matplotlib==3.10.8
nltk
gensim
pandas
scipy
datasets
```

## Installation

```bash
pip install numpy torch matplotlib nltk gensim pandas scipy datasets
```

## Dataset

- **Training Data**: Reuters corpus (NLTK) - Limited to 1000 sentences for computational efficiency
- **Evaluation Data**: 
  - Word analogies from [Mikolov's word-test dataset](https://www.fit.vutbr.cz/~imikolov/rnnlm/word-test.v1.txt)
  - WordSim-353 similarity dataset from [alfonseca.org](http://alfonseca.org/eng/research/wordsim353.html)

## Model Architecture

### Skip-gram Models
- **Embedding Dimension**: 2
- **Window Size**: 2
- **Vocabulary Size**: 4,165 words
- **Optimizer**: Adam (lr=0.001)

### GloVe Model
- **Embedding Dimension**: 2
- **Co-occurrence Matrix**: Built with window size 2
- **Weighting Function**: f(x) = (x/x_max)^α where x_max=100, α=0.75

## Usage

1. **Run the complete notebook**:
   ```bash
   jupyter notebook A1.ipynb
   ```

2. **Key sections**:
   - Data loading and preprocessing
   - Co-occurrence matrix construction
   - Model training (10 epochs each)
   - Evaluation on word analogies
   - Similarity correlation analysis

## Results

### Training Performance

| Model            | Window Size | Training Loss | Training Time (sec) |
|------------------|-------------|---------------|---------------------|
| Skip-gram (POS)  |      2      |     8.68      |        2.6          |
| Skip-gram (NEG)  |      2      |     8.56      |        1.23         |
| GloVe            |      2      |     0.8       |        1.23         |
| GloVe (Gensim)   |      -      |      -        |         -           |

### Evaluation Results

#### Semantic Accuracy (Capital-Countries Task)
- **Skip-gram (NEG)**: 30.63%
- **Skip-gram (POS)**: 30.43%
- **GloVe**: 31.42%
- **GloVe (Gensim)**: 93.8%

#### Syntactic Accuracy (Past-Tense Task)
- **Skip-gram (NEG)**: 0.00%
- **Skip-gram (POS)**: 11.99%
- **GloVe**: 13.14%
- **GloVe (Gensim)**: 55.44%

#### Spearman Correlation (WordSim-353)
- **Skip-gram (NEG)**: 0.0634
- **Skip-gram (POS)**: 0.0664
- **GloVe**: 0.0170
- **GloVe (Gensim)**: 0.53

## Key Features

- **Co-occurrence Matrix Construction**: Efficient skip-gram based co-occurrence counting
- **Weighting Function**: GloVe-style weighting for rare word pairs
- **Batch Processing**: Random batch generation for training
- **Comprehensive Evaluation**: Word analogies, similarity tasks, and correlation analysis
- **Model Persistence**: Pickle-based model saving and loading

## File Structure

```
NLP/
├── A1.ipynb                    # Main notebook
├── README.md                   # This file
├── word-test.v1.txt           # Word analogy dataset
├── wordsim353/
│   └── combined.csv           # Similarity dataset
└── model/
    ├── model_gensim.pkl       # Saved Gensim model
    ├── embed_skipgram_positive.pkl
    ├── embed_skipgram_negative.pkl
    └── embed_glove.pkl
```

## Implementation Details

### Data Preprocessing
- Converts all text to lowercase
- Creates word-to-index mappings
- Handles unknown words with `<UNK>` token

### Training Process
- **Batch Size**: 2 (for demonstration)
- **Epochs**: 10
- **Loss Functions**: 
  - Cross-entropy for Skip-gram
  - Weighted squared error for GloVe

### Evaluation Methods
- **Word Analogies**: a:b :: c:? format evaluation
- **Cosine Similarity**: For finding similar words
- **Spearman Correlation**: Against human similarity judgments

## Key Functions

- `random_batch()`: Generates training batches
- `get_embed()`: Extracts word embeddings
- `cosine_similarity()`: Computes similarity between vectors
- `find_next_10_cosine_words_for_word()`: Finds most similar words

## Observations

1. **GloVe (Gensim)** significantly outperforms custom implementations due to:
   - Larger training corpus
   - Higher dimensional embeddings
   - Optimized training procedures

2. **Custom models** show limited performance due to:
   - Small corpus size (1000 sentences)
   - Low embedding dimensions (2D)
   - Limited training epochs

3. **GloVe** shows fastest convergence among custom models
4. **Skip-gram variants** perform similarly on semantic tasks

## Future Improvements

- Increase corpus size and embedding dimensions
- Implement negative sampling for Skip-gram
- Add subword information (FastText approach)
- Experiment with different window sizes
- Implement hierarchical softmax

## References

- Mikolov, T., et al. "Efficient Estimation of Word Representations in Vector Space" (2013)
- Pennington, J., et al. "GloVe: Global Vectors for Word Representation" (2014)
- Reuters Corpus (NLTK)
- WordSim-353 Dataset