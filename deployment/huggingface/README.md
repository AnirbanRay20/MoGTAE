# Hugging Face Deployment (Planned — Not Yet Published)

> **Status:** Planned future release. **No Hugging Face repository or trained `MoGTAE-v2` weights exist yet.** Do not invent or publish a placeholder URL.

## Target Repository Structure (Post-Integration)

```text
MoGTAE-v2/
├── README.md                    # Filled model card (from MODEL_CARD_TEMPLATE.md)
├── config.json                  # Exact architecture & hyperparameter config
├── model.safetensors            # Trained MoGTAE-v2 weights (SafeTensors format)
├── preprocessing_config.json    # Canonical feature definitions & z-score stats
├── inference.py                 # Standalone unsupervised anomaly scoring entrypoint
├── requirements.txt             # Minimal inference dependencies
└── examples/                    # Small synthetic toy graph example (no restricted data)
```

Note: The seven baseline models are **not** planned for upload to Hugging Face unless separately authorised.

See:
- [`MODEL_CARD_TEMPLATE.md`](MODEL_CARD_TEMPLATE.md)
- [`INTEGRATION_CHECKLIST.md`](INTEGRATION_CHECKLIST.md)
