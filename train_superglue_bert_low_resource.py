# coding=utf-8
# Copyright 2021 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
""" Finetuning a 🤗 Transformers model for sequence classification on GLUE."""
import argparse
import logging
import os
import sys
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Union

import numpy as np
import torch
from datasets import load_dataset
from transformers import (
    AutoConfig,
    AutoTokenizer,
    BertForSequenceClassification,
    EvalPrediction,
    HfArgumentParser,
    Trainer,
    TrainingArguments,
    default_data_collator,
    set_seed,
)

import evaluate


# Set logging
logger = logging.getLogger(__name__)

# Task keys mapping
task_to_keys = {
    "cb": ("premise", "hypothesis"),
    "rte": ("premise", "hypothesis"),
    "boolq": ("question", "passage"),
    "wic": ("sentence1", "sentence2"),
    "multi_rc": ("passage", "question"),
}


@dataclass
class DataTrainingArguments:
    """Arguments for data preprocessing and training."""
    task_name: Optional[str] = field(
        default=None,
        metadata={"help": "The name of the task to train on: " + ", ".join(task_to_keys.keys())},
    )
    max_seq_length: int = field(
        default=128,
        metadata={"help": "Max input sequence length after tokenization."},
    )
    overwrite_cache: bool = field(
        default=False, metadata={"help": "Overwrite cached preprocessed datasets."}
    )
    max_train_samples: Optional[int] = field(
        default=None,
        metadata={"help": "Max number of training examples for debugging or quick training."},
    )
    max_eval_samples: Optional[int] = field(
        default=None,
        metadata={"help": "Max number of evaluation examples for debugging or quick evaluation."},
    )


@dataclass
class ModelArguments:
    """Arguments for model setup."""
    model_name_or_path: str = field(
        metadata={"help": "Path to pretrained model or model identifier from huggingface.co/models."}
    )


def preprocess_function(examples, tokenizer, sentence1_key, sentence2_key, max_seq_length):
    """Preprocessing function to tokenize inputs."""
    if sentence2_key:
        texts = (examples[sentence1_key], examples[sentence2_key])
    else:
        texts = (examples[sentence1_key],)
    return tokenizer(
        *texts,
        padding="max_length",
        max_length=max_seq_length,
        truncation=True,
    )


def compute_metrics(p: EvalPrediction, task_name: str):
    """Compute metrics for evaluation."""
    preds = np.argmax(p.predictions, axis=1)  # Get predicted class indices
    references = p.label_ids  # True labels

    if task_name == "cb":
        # CB uses accuracy and macro F1
        accuracy_metric = evaluate.load("accuracy")
        f1_metric = evaluate.load("f1")

        accuracy = accuracy_metric.compute(predictions=preds, references=references)
        macro_f1 = f1_metric.compute(predictions=preds, references=references, average="macro")

        return {"accuracy": accuracy["accuracy"], "macro_f1": macro_f1["f1"]}
    else:
        # Default metric for other tasks
        metric = evaluate.load("accuracy")
        return metric.compute(predictions=preds, references=references)




def main():
    # Parse arguments
    parser = HfArgumentParser((ModelArguments, DataTrainingArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    # Setup logging
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    logger.setLevel(logging.INFO)
    logger.info(f"Training/evaluation parameters {training_args}")

    # Set seed for reproducibility
    set_seed(training_args.seed)

    # Load dataset
    raw_datasets = load_dataset("super_glue", data_args.task_name)

    # Define task-specific settings
    sentence1_key, sentence2_key = task_to_keys[data_args.task_name]
    num_labels = len(raw_datasets["train"].features["label"].names)

    # Load pretrained model and tokenizer
    config = AutoConfig.from_pretrained(model_args.model_name_or_path, num_labels=num_labels)
    tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path)
    model = BertForSequenceClassification.from_pretrained(model_args.model_name_or_path, config=config)

    # Preprocess datasets
    raw_datasets = raw_datasets.map(
        lambda examples: preprocess_function(examples, tokenizer, sentence1_key, sentence2_key, data_args.max_seq_length),
        batched=True,
        load_from_cache_file=not data_args.overwrite_cache,
    )

    # Prepare datasets
    train_dataset = raw_datasets["train"]
    eval_dataset = raw_datasets["validation"]

    # Initialize trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        compute_metrics=lambda p: compute_metrics(p, data_args.task_name),
        data_collator=default_data_collator,
    )

    # Training
    if training_args.do_train:
        trainer.train()

    # Evaluation
    if training_args.do_eval:
        metrics = trainer.evaluate()
        logger.info(f"Metrics: {metrics}")
        trainer.log_metrics("eval", metrics)
        trainer.save_metrics("eval", metrics)


if __name__ == "__main__":
    main()
