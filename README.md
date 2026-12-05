<div align="center">

# 🧠 Are You Depressed? AI Knows!

**Answer 13 everyday questions, get a depression-risk estimate and gentle self-care tips in English and Hindi.**

### 🚀 [**Open the live app**](https://are-you-depressed.streamlit.app/)

<sub>Free hosting puts the app to sleep when nobody uses it. If you see a "Zzzz" page, click the button and it is back in about a minute.</sub>

</div>

> [!IMPORTANT]
> This is a learning project built on survey data, **not a diagnosis**. If you are struggling, please talk to someone.
> 📞 **Tele-MANAS (Govt. of India): 14416 or 1-800-891-4416**, free, 24x7, in many Indian languages.

---

## 🧪 What the app does

**🧠 Depression Check**
- You answer questions on age, student or working, pressure, satisfaction, CGPA, sleep, diet, money stress, work hours, education, family history and past suicidal thoughts.
- The model gives a probability. Above 40% the result is shown as higher risk.
- Gemini writes a few personal self-care suggestions for that level.
- The helpline shows up whenever the risk is high or past suicidal thoughts are marked.

**💬 AI Chatbot**
- A warm, Hinglish chat friend for a quick talk, with optional chat history.

If Gemini is down, the prediction and helpline still show. Only the tips are skipped.

## 🧠 The model

- **Data:** a survey of 2,556 students and working professionals (`depression_survey.csv`), 17.8% of whom report depression.
- **Steps:** students' academic pressure and professionals' work pressure become one column (same for satisfaction), 27 degrees are grouped into 4 levels, and sleep and diet are coded in order.
- **Model:** standard scaling + AdaBoost in one scikit-learn pipeline, so the app can pass plain values.
- **Test set** (512 people, 91 with depression):

| Metric | Score |
|---|---|
| Accuracy | 0.973 |
| Cohen's kappa | 0.907 |
| Depression cases caught | 85 of 91 (recall 0.934) |

> [!NOTE]
> Scores this high usually mean clean, likely synthetic, survey data. Real answers are noisier, which is one more reason this is not a diagnosis.

The full exploration and the comparison of 10 models is in the [Depression Prediction case study](https://github.com/aviralmeharishi/Machine-Learning/tree/main/Depression%20Prediction).

## 📁 Files

| File | What it is |
|---|---|
| `my_deploy.py` | The Streamlit app |
| `train_model.py` | Rebuilds the model and prints its scores |
| `final_model.pkl` | The trained pipeline (scaler + AdaBoost) |
| `depression_survey.csv` | The survey data |

## ▶️ Run it yourself

```bash
pip install -r requirements.txt
python train_model.py        # optional, rebuilds final_model.pkl
streamlit run my_deploy.py
```

---

<div align="center">

Built by **[Aviral Meharishi](https://github.com/aviralmeharishi)** · [LinkedIn](https://www.linkedin.com/in/aviralmeharishi)

</div>
