# Hugging Face Release Integration Checklist

Complete every item before uploading **MoGTAE-v2** to Hugging Face Hub:

- [ ] Actual MoGTAE-v2 source implementation committed to `src/mogtae/`
- [ ] All benchmark evaluations completed on canonical datasets with zero label leakage
- [ ] Verified metrics consolidated into `results/master/MASTER_RESULTS.csv`
- [ ] Full-node coverage (100%) and zero non-finite scores confirmed
- [ ] Weights converted to `model.safetensors` (no unsafe pickle artefacts)
- [ ] `config.json` and `preprocessing_config.json` exported with exact z-score stats
- [ ] Standalone `inference.py` tested on a clean virtual environment with toy example graph
- [ ] Model card (`MODEL_CARD_TEMPLATE.md`) filled with verified metrics, hardware, and limitations
- [ ] Team licensing decision confirmed for weights and code
- [ ] Security scan confirmed zero credentials, tokens, or personal paths
- [ ] Explicit team approval obtained before remote upload
