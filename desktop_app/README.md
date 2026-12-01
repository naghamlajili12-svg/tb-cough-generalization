# CoughTB Research — Desktop application

A Windows desktop interface for the cough-audio tuberculosis generalization research project.

## Development run

Install the desktop dependencies in the project's Python environment:

```bash
pip install -r desktop_app/requirements.txt
python desktop_app/main.py
```

## Build a Windows executable

On Windows, after the scientific inference pipeline and model artifacts are integrated:

```bash
pyinstaller --noconfirm --windowed --name CoughTBResearch desktop_app/main.py
```

The executable will be created under `dist/CoughTBResearch/`.

## Current status

Version 0.1 provides the desktop shell, navigation, WAV file selection and basic WAV metadata inspection, plus display of the existing Zambia pilot metrics. The inference action is intentionally disabled until a validated, exported model and its preprocessing pipeline are integrated. It does not provide a TB diagnosis.
