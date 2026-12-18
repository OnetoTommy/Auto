# EchoNet-QC Engineering Notes

- V1.1 scope only: noise augmentation, fixed noisy sets, V1.1 evaluation, registry and Kaggle evaluation.
- Do not add the defect schema, parser, app changes, domain LM/hotwords, calibration, synthesis or training runs.
- Preserve the 29-class CTC vocabulary and the existing model output layer.
- Use fixed seeds and write noisy test sets to disk once.
- Resolve all data paths through `src.env.load_profile()` / `--env`; never hard-code `/kaggle/...` in `src/`.
- Manifest files accept the legacy first four columns and may include optional metadata columns.
