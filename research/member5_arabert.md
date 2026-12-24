# AraBERT literature contribution

AraBERT is an Arabic pretrained language model based on BERT's bidirectional encoder. Unlike lexical TF-IDF, contextual token representations can depend on surrounding words. Fine-tuning a sequence classification head jointly with the encoder may help identify relationships between question and citation; this is a hypothesis, not an established result for IslamicEval. Religious language, negation, domain shift and truncation may limit transfer.

Antoun, Baly and Hajj (2020), *AraBERT: Transformer-based Model for Arabic Language Understanding*, https://aclanthology.org/2020.osact-1.2/ . This work motivates Arabic-specific pretraining; its benchmark results are not directly comparable to our citation task.

Checkpoint documentation: https://huggingface.co/aubmindlab/bert-base-arabertv02 . Use the checkpoint-specific preprocessing rather than applying Farasa segmentation intended for other variants.

Devlin et al. (2019), *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*, https://aclanthology.org/N19-1423/ . BERT motivates the encoder and paired sequence classification setup.

Compare with AraT5v2 (https://huggingface.co/UBC-NLP/AraT5v2-base-1024), which scores textual label sequences using an encoder-decoder. Our comparison includes differences in pretraining, tokenization and preprocessing; it is not a controlled architecture-only ablation. References are provided for study; no new literature search was performed.
