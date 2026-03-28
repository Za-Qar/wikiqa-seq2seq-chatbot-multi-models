# WikiQA Chatbot (Seq2Seq Model Comparison)

Multi-model generative QA chatbot built on the **WikiQA** corpus, comparing Seq2Seq architectures **with and without attention**.

## What Was Built
- Data processing + exploratory analysis pipeline (in `final-code.ipynb`)
- Training/evaluation workflow for 4 model variants
- Streamlit interface (`chat.py`) to query all models side-by-side
- Pretrained checkpoints included in `trained_models/`

## Models Compared
- `Vanilla_Seq2Seq`
- `Luong_General` (attention)
- `Bahdanau_Attn` (attention)
- `Contextual_Decoder` (no attention, contextual decoder)

## Evaluation Snapshot
Average BLEU on the reported test evaluation:

| Model | Avg BLEU |
|---|---:|
| Vanilla_Seq2Seq | 0.0029 |
| Luong_General | **0.0068** |
| Bahdanau_Attn | 0.0034 |
| Contextual_Decoder | 0.0027 |

Key observation: attention-based `Luong_General` gave the strongest score in this setup.

## Visual Evidence

| Top tokens | Sentence lengths |
|---|---|
| ![Top tokens](assets/fig_top_tokens.png) | ![Sentence lengths](assets/fig_sentence_length_distribution.png) |

| Class distribution | BLEU comparison |
|---|---|
| ![Class distribution](assets/fig_class_distribution.png) | ![Model BLEU comparison](assets/fig_model_bleu_comparison.png) |

![Training loss comparison](assets/fig_training_loss_comparison.png)

![Streamlit multi-model UI](assets/fig_streamlit_multi_model_ui.png)

## Run the App
From this folder:

```bash
python -m streamlit run chat.py
```

## Notebook (Training + Analysis)
Open:

```bash
jupyter notebook final-code.ipynb
```

## Dependencies
The project uses PyTorch + NLP + web UI libs.

```bash
pip install torch numpy nltk pandas streamlit
```

(You can also start with `pip install -r requirements.txt` and then add missing packages if needed.)

## Project Files
- `chat.py` - Streamlit multi-model chatbot interface
- `final-code.ipynb` - preprocessing, training, evaluation notebook
- `trained_models/` - saved checkpoints + vocabulary
- `Group B -- End of module assignment - report.docx` - technical report
- `Group B -- End of module assignment - video.mp4` - presentation/demo video

## Note
This is an academic NLP project focused on comparative model behavior, not production QA quality.
