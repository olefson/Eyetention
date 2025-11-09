# A Comparative Analysis of Gaze-Supervised and Standard BERT Models for Low-Resource NLP Tasks

**Author:** Jason M Olefson

This repository contains the implementation and experimental results for a comparative study evaluating Gaze-Supervised BERT (BERT GAZE) against standard BERT models on low-resource natural language processing tasks from the SuperGLUE benchmark.

## Abstract

This study evaluates the integration of gaze supervision into pre-trained language models (BERT GAZE) for low-resource NLP tasks, comparing its performance to baseline BERT across four SuperGLUE benchmarks: Recognizing Textual Entailment (RTE), CommitmentBank (CB), Boolean Questions (BoolQ), and Words in Context (WiC). Experiments were conducted using F1 scores, accuracy, and loss values as metrics across different training instance sizes (K = {200, 500, 1000}). The results reveal mixed outcomes: BERT GAZE demonstrates significant improvements over baseline BERT on the CB task, highlighting the potential of gaze-informed signals for tasks requiring nuanced contextual relationships. However, BERT GAZE underperforms baseline BERT on RTE, BoolQ, and WiC tasks, indicating limitations in adapting gaze supervision to tasks requiring diverse reasoning patterns or lexical semantic disambiguation.

## Methodology

This work builds upon and extends the methodology from "Fine-Tuning Pre-Trained Language Models with Gaze Supervision" (Deng et al., 2024). The approach integrates synthetic gaze signals via a scanpath module during the fine-tuning stage of BERT models.

### Key Components

1. **Baseline Setup**: Standard fine-tuning of BERT-base models with task-specific dense layers
2. **Gaze-Augmented Fine-Tuning**: Incorporation of a scanpath module (modeled as a GRU) that:
   - Incorporates synthetic human-like gaze signals generated via a scanpath generation model (Eyettention)
   - Rearranges token embeddings based on fixation sequences to add complementary cognitive signals
   - Is deactivated after training, ensuring compatibility with existing pipelines and no additional computational cost during inference

3. **Training Objective**: Combined loss function:
   ```
   L = L_standard + λL_scanpath
   ```
   where `L_standard` is the standard task loss and `L_scanpath` is the gaze-informed auxiliary loss weighted by parameter λ.

## Directory Structure
```
├── result/                       # Directory to store experiment results
├── bert_feature_norm_celer.pickle
├── roberta_feature_norm_celer.pickle
├── Experiment Results.xlsx       # Consolidated results of the experiments
├── A Comparative Analysis of Gaze-Superised and Standard BERT Models for Low-Resource NLP Tasks.pdf  # Research paper
├── Eyettention_pretrain_CELER.py # Pre-trained synthetic gaze model (Eyettention)
├── Gazesup_bert_model.py         # Implementation of the Gaze-Supervised BERT model
├── LICENSE.txt                   # Licensing information
├── Project Paper.docx            # Final paper summarizing the findings
├── ProjectLog.md                 # Chronological log of project developments
├── README.md                     # This file
├── requirements.txt              # Python dependencies
├── run_glue_gazesup_bert_low_resource.sh  # Shell script for training Gaze-Supervised BERT
├── run_glue_LMbert_baseline_low_resource.sh  # Shell script for training baseline BERT
├── train_glue_LM_baseline.py     # Training script for baseline BERT
├── train_superglue_bert_low_resource.py  # Training script for standard BERT on SuperGLUE
├── train_superglue_gazesup_bert_low_resource.py  # Training script for Gaze-Supervised BERT on SuperGLUE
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
The experiments evaluate performance on four SuperGLUE benchmark tasks, which feature more complex linguistic tasks than GLUE:

1. **Recognizing Textual Entailment (RTE)**: Determines if a premise entails a hypothesis
2. **CommitmentBank (CB)**: Classifies the commitment level of a hypothesis given a premise
3. **Boolean Questions (BoolQ)**: Answers yes/no questions based on a provided passage
4. **Words in Context (WiC)**: Determines if a word has the same meaning in two different contexts

**Low-Resource Setting**: The study focuses on low-resource scenarios, limiting training instances to subsets of size K = {200, 500, 1000} for each task. The original SuperGLUE validation splits are used as test sets, with an additional 1,000 samples from training splits reserved for development.

**Model**: All experiments use `BERT-base-uncased` (Devlin et al., 2019) as the foundational model.

**Metrics**: 
- F1 score for CB task
- Accuracy for RTE, BoolQ, and WiC tasks
- All experiments are run with 5 different random seeds, with means and standard errors reported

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

## Results Summary

The experimental results (see Table 1 in the paper) show mixed outcomes:

- **CommitmentBank (CB)**: BERT GAZE outperforms baseline BERT, achieving an F1 score of 0.60 compared to the baseline's 0.51 at K=200. This suggests that gaze-informed signals are beneficial for tasks requiring nuanced contextual understanding and logical entailment.

- **RTE, BoolQ, and WiC**: BERT GAZE consistently underperforms baseline BERT across these tasks:
  - **RTE**: Maximum accuracy of 65.24% (BERT GAZE) vs 70.76% (baseline)
  - **BoolQ**: Best performance of 63.6% (BERT GAZE) vs 73.06% (baseline)
  - **WiC**: Best performance of 69.1% (BERT GAZE) vs 70.85% (baseline)

These results indicate that gaze-augmented fine-tuning struggles to outperform standard fine-tuning on tasks requiring diverse reasoning patterns or lexical semantic disambiguation, suggesting a need for further refinements in adapting gaze-informed signals for nuanced linguistic analysis.

## Citation

If you use this code or reference this work, please cite:

```
Olefson, J. M. (2024). A Comparative Analysis of Gaze-Supervised and Standard BERT Models for Low-Resource NLP Tasks.
```

## References

- Deng, S., Prasse, P., Reich, D., Scheffer, T., & Jäger, L. (2024). Fine-Tuning Pre-Trained Language Models with Gaze Supervision. In *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics*.
- Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. In *Proceedings of NAACL-HLT*.

## Notes
- Ensure GPU is available for faster training
- Modify hyperparameters as needed for your specific use case
- The scanpath module is only active during training and is removed during inference

For further questions, consult the `workspace.ipynb` or refer to the research paper included in this repository.
