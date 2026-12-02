# Emotion-Aware Chatbot

An AI-powered chatbot that detects the emotional tone of user messages and generates context-aware conversational responses.

The project combines a fine-tuned **RoBERTa emotion classification model** with **Google Gemini 2.5 Flash** to provide responses that take the user's detected emotion and recent conversation context into account.

## Project Overview

Traditional chatbots primarily focus on the content of a user's message. This project adds an emotion detection component to identify the emotional tone of messages and use that information to guide response generation.

The system has two main AI components:

- **RoBERTa:** Classifies the user's message into emotion categories.
- **Gemini 2.5 Flash:** Generates conversational responses using the detected emotion and conversation context.

The application is built using Streamlit.

## Key Features

- Emotion detection using a fine-tuned RoBERTa model.
- Classification based on the GoEmotions dataset.
- Mapping of 28 original emotion labels into 8 application-level categories.
- Context-aware response generation using Gemini 2.5 Flash.
- Session-based conversation and emotion tracking.
- Basic safety checks and fallback responses.
- Streamlit-based interactive interface.
- Emotion statistics during the conversation.

## System Architecture

```text
User Message
     |
     v
Safety Checks
     |
     v
RoBERTa Emotion Classifier
     |
     v
Emotion Category Mapping
     |
     v
Conversation / Emotion Context
     |
     v
Gemini 2.5 Flash
     |
     v
Generated Chatbot Response
```

## Dataset

The project uses **GoEmotions**, a dataset containing approximately 58,000 Reddit comments annotated with 27 emotion categories and Neutral.

The training pipeline uses:

- 6,000 training samples.
- 1,000 validation samples.
- 28 original emotion labels.

The application groups these labels into 8 simplified categories for display and response generation.

## Model Training

### Initial Experiment: BERT

The initial experiment used a BERT sequence classification model. During development, a mismatch was identified between the BERT model and the RoBERTa tokenizer.

### Improved Experiment: RoBERTa

The training pipeline was revised to use RoBERTa consistently for both tokenization and sequence classification.

Training configuration:

| Parameter | Value |
|---|---|
| Base model | `roberta-base` |
| Training samples | 6,000 |
| Validation samples | 1,000 |
| Number of epochs | 3 |
| Per-device batch size | 4 |
| Gradient accumulation | 4 |
| Effective batch size | 16 |
| Learning rate | `2e-5` |
| Loss function | `BCEWithLogitsLoss` |
| Classification type | Multi-label |

### Training Results

| Epoch | Training Loss | Validation Loss |
|---|---:|---:|
| 1 | 0.559622 | 0.137042 |
| 2 | 0.477883 | 0.121040 |
| 3 | 0.431285 | 0.117356 |

The validation loss decreased across all three epochs. The third epoch had the lowest recorded validation loss.

## Evaluation

The project includes:

- Confusion matrix.
- Training and validation loss curve.
- Per-class F1-score visualization.

The preliminary evaluation showed different performance across emotion categories. For example:

| Emotion | F1-score |
|---|---:|
| Neutral | 0.74 |
| Joy | 0.73 |
| Love | 0.39 |
| Fear | 0.00 |
| Disgust | 0.00 |

**Evaluation limitation:** GoEmotions is a multi-label dataset, but the preliminary evaluation selected only the first true label for each sample. Therefore, these metrics should not be interpreted as complete multi-label evaluation results.

## Technology Stack

- Python
- PyTorch
- Hugging Face Transformers
- RoBERTa
- GoEmotions dataset
- Google Gemini API
- Streamlit
- Jupyter Notebook

## Project Structure

```text
emotion-aware-chatbot/
│
├── app.py
├── emotion_model_training.ipynb
├── phase2_complete.ipynb
├── chatbot.ipynb
├── emotion_model_v2/
├── brand_new_tokenizer/
├── confusion_matrix.png
├── f1_per_class.png
├── loss_curve.png
├── requirements.txt
├── .gitignore
└── .streamlit/
    └── secrets.toml
```

Local secrets and virtual environments should not be committed to GitHub.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/DhruvTyagi6969/emotion-aware-chatbot.git
cd emotion-aware-chatbot
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install streamlit torch transformers google-generativeai
```

If a populated `requirements.txt` is provided, install from it instead:

```bash
pip install -r requirements.txt
```

### 4. Configure the Gemini API key

Create `.streamlit/secrets.toml`:

```toml
GEMINI_API_KEY = "your_gemini_api_key"
```

Never commit this file or publish your API key.

### 5. Run the application

```bash
python -m streamlit run app.py
```

Open the local URL displayed in the terminal, usually:

`http://localhost:8501`

## Limitations

- The initial evaluation simplifies multi-label ground truth into single-label evaluation.
- Some emotion categories have weaker preliminary F1-scores.
- The safety checks are basic and should not be treated as a comprehensive safety or crisis detection system.
- Emotion classification can be affected by ambiguity, context and overlapping emotions.
- The model's predictions should not be considered a psychological or clinical assessment.

## Future Improvements

- Implement proper multi-label evaluation.
- Improve performance on underrepresented emotion classes.
- Explore class-weighted loss and data augmentation.
- Improve emotion confidence calibration.
- Strengthen safety and harmful-content detection.
- Expand conversation memory and contextual understanding.
- Improve deployment and model monitoring.

## Project Goal

The goal is to explore how emotion classification and generative AI can be combined to build a chatbot that responds with greater awareness of the emotional tone of a conversation.
