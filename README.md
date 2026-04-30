# FILLER

Feature Imputation via Latent Location Exploration and Retrieval

## Overview

In real-world machine learning applications, incomplete observations create a fundamental challenge. Researchers have come up with several ideas to address this crucial challenge. However, there is a trade-off between their performance and heaviness. Models that perform well have been observed to be too heavy to run on a local machine, and on the other hand, lightweight models often fail to perform well. This study proposes a feature imputation method, called FILLER, that deliberately searches the latent space produced by a generative model and fills the missing values with appropriate entries. The generative network is trained on fully observed data to generate samples from the latent space, and FILLER uses this trained model to impute the missing values present in the corrupted test samples. This work also presents a mathematical proof of correctness on the convergence of the iterative search. Finally, FILLER has been evaluated on several datasets under random and structured missingness patterns with varying levels of imputation complexities. In order to justify the efficacy of this training setup, FILLER has been compared against existing state-of-the-art solution strategies. Moreover, downstream analyses, classification, and clustering have also established the quality of imputation in terms of standard metrics.

## Installation

To create and activate the conda environment:
```bash
conda env create -vyf environment.yml
conda activate Imputation
```

To run imputation:
```python
from imputation import Imputer


imputer = Imputer(
    decoder, embeddings, batch_size=BATCH_SIZE,
    num_iters=NUM_ITERS, num_points=NUM_POINTS, seed=SEED,
)
X_imputed = tf.concat([imputer.impute(x) for x in X_missing], axis=0)
```
