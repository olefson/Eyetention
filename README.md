# Fine-Tuning Pre-Trained Language Models with Gaze Supervision

In this paper, we propose to integrate a gaze module into pre-trained language models at the fine-tuning stage to improve their capabilities to learn representations that are grounded in human language processing. This is done by extending the conventional purely text-based fine-tuning objective with an auxiliary loss to exploit cognitive signals. The gaze module is only included during training, retaining compatibility with existing PLM-based pipelines. We evaluate the proposed approach using two distinct PLMs on the GLUE benchmark and observe that the proposed model improves performance compared to both standard fine-tuning and traditional text augmentation baselines.

## Gaze-Supervised BERT Experiment

This repository contains all the files and scripts needed to reproduce the Gaze-Supervised BERT experiments on SuperGLUE tasks.

## Directory Structure
```
├── result/                       # Directory to store experiment results
├── bert_feature_norm_celer.pickle
├── Experiment Results.xlsx       # Consolidated results of the experiments
├── Eyettention_pretrain_CELER.py # Pre-trained synthetic gaze model
├── Gazesup_bert_model.py         # Implementation of the Gaze-Supervised BERT
├── LICENSE.txt                   # Licensing information
├── Project Paper.docx            # Final paper summarizing the findings
├── Project Proposal.docx         # Original project proposal
├── ProjectLog.md                 # Chronological log of project developments
├── README.md                     # This file
├── requirements.txt              # Python dependencies
├── roberta_feature_norm_celer.pickle
├── run_glue_gazesup_bert_low_resource.sh
├── run_glue_LMbert_baseline_low_resource.sh
├── train_glue_LM_baseline.py     # Training script for baseline BERT
├── train_superglue_bert_low_resource.py
├── train_superglue_gazesup_bert_low_resource.py
├── trainers.py                   # Utility functions for training
├── utils.py                      # Miscellaneous helper functions
├── workspace.ipynb               # Interactive notebook for experimenting
```

## Dependencies
Install the required packages using the provided `requirements.txt`:

```bash
pip install -r requirements.txt
```

## Experiment Setup

### Version Check
Ensure that the correct versions of the required libraries are installed:

- Python: 3.9.20
- torch: 2.5.1+cu118
- transformers: 4.27.0
- datasets: 3.1.0
- evaluate: 0.4.3
- seaborn: 0.13.2

### Dataset Preparation
The dataset includes four SuperGLUE tasks:
- `boolq`
- `rte`
- `wic`
- `cb`

Ensure that the dataset is correctly structured before running the experiments.

## Running the Experiments

### Training BERT Baseline
To train the baseline BERT model on a SuperGLUE task:

```bash
bash run_glue_LMbert_baseline_low_resource.sh
```

### Training Gaze-Supervised BERT
To train the Gaze-Supervised BERT model:

```bash
bash run_glue_gazesup_bert_low_resource.sh
```

### Customizing Hyperparameters
The main training scripts support customization through the following parameters in `workspace.ipynb`:

#### Changing the SuperGLUE Task
Update the `TASK_NAME` parameter in the script to your desired task. Example:
```python
TASK_NAME = "wic"  # Options: boolq, rte, wic, cb
```

#### Adjusting the Learning Rate
Set the learning rate through the `LR` variable. Example:
```python
LR = 2e-5
```

#### Modifying Training Sample Sizes
Update the `MAX_TRAIN_SAMPLES_LIST` parameter to specify the training sizes. Example:
```python
MAX_TRAIN_SAMPLES_LIST = [200, 500, 1000]
```

#### Adding Data Seeds
Set multiple seeds for experimentation:
```python
DATA_SEED_LIST = [111, 222, 333, 444, 555]
```

#### Adjusting Augmentation Weights
For Gaze-Supervised experiments, modify the augmentation weight:
```python
AUG_WEIGHT_LIST = [1, 0.5, 0.1, 0.01, 0.001]
```

### Running and Logging
To execute and log the results of each experiment, use the following block in `workspace.ipynb`:

```python
command = [
    "python", "train_superglue_gazesup_bert_low_resource.py",
    "--model_name_or_path", MODEL_NAME,
    "--task_name", TASK_NAME,
    "--output_dir", output_dir,
    "--num_train_epochs", "20",
    "--learning_rate", str(LR),
    "--per_device_train_batch_size", "32",
    "--max_seq_length", "128",
    "--evaluation_strategy", "epoch",
    "--save_strategy", "epoch",
    "--metric_for_best_model", "accuracy",
    "--max_train_samples", str(max_train_samples),
    "--overwrite_output_dir",
    "--do_eval",
    "--do_train",
]

```

## Notes
- Ensure GPU is available for faster training.
- Modify hyperparameters as needed for your specific use case.

For further questions, consult the `workspace.ipynb` or reach out to the repository maintainer.
