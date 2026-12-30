import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)

MODEL_PATH = Path(__file__).with_name("home.pkl")
with MODEL_PATH.open("rb") as f:
    model = pickle.load(f)

# Codes match LabelEncoder in the notebook (alphabetical order)
CHOICES = {
    "Gender": ("Gender", [(1, "Male"), (0, "Female")]),
    "Married": ("Married", [(1, "Yes"), (0, "No")]),
    "Dependents": ("Dependents", [(0, "0"), (1, "1"), (2, "2"), (3, "3+")]),
    "Education": ("Education", [(0, "Graduate"), (1, "Not graduate")]),
    "Self_Employed": ("Self-employed", [(0, "No"), (1, "Yes")]),
    "Credit_History": ("Credit history", [(1, "Meets guidelines"), (0, "Does not meet")]),
    "Property_Area": ("Property area", [(2, "Urban"), (1, "Semiurban"), (0, "Rural")]),
}
NUMBERS = {  # name: (label, default, minimum)
    "ApplicantIncome": ("Your monthly income", 5000, 0),
    "CoapplicantIncome": ("Co-applicant monthly income", 0, 0),
    "LoanAmount": ("Loan amount (in thousands)", 128, 1),
    "Loan_Amount_Term": ("Loan term (months)", 360, 1),
}
# Same column order as training
FEATURES = ["Gender", "Married", "Dependents", "Education", "Self_Employed",
            "ApplicantIncome", "CoapplicantIncome", "LoanAmount",
            "Loan_Amount_Term", "Credit_History", "Property_Area"]

PAGE = """<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Home loan check</title>
<link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@500;800&family=Public+Sans:wght@400;600&display=swap" rel="stylesheet">
<style>
:root{--ink:#14213d;--blue:#2447d8;--bg:#e9eefb;--paper:#fff;--ok:#08754a;--no:#b42335}
*{box-sizing:border-box}
body{margin:0;font-family:'Public Sans',sans-serif;color:var(--ink);background:var(--bg)}
header{background:var(--blue);color:#fff;padding:48px 20px 110px}
.wrap{max-width:860px;margin:auto}
h1{font:800 clamp(2.2rem,7vw,3.8rem)/1 'Bricolage Grotesque',sans-serif;margin:0 0 12px}
main{padding:0 20px 48px;margin-top:-70px}
.sheet{background:var(--paper);border-radius:6px;padding:clamp(20px,5vw,44px);box-shadow:0 20px 40px #14213d26}
fieldset{border:0;padding:0;margin:0 0 30px;display:grid;gap:18px;grid-template-columns:repeat(auto-fit,minmax(220px,1fr))}
legend{font:500 1.35rem 'Bricolage Grotesque',sans-serif;margin-bottom:14px}
label{display:grid;gap:6px;font-weight:600;font-size:.9rem}
input,select{font:inherit;padding:11px 2px;border:0;border-bottom:2px solid #b9c3e0;background:var(--paper);color:var(--ink);width:100%}
input:focus,select:focus{outline:0;border-color:var(--blue);background:#f3f6ff}
button{font:800 1.1rem 'Bricolage Grotesque',sans-serif;background:var(--ink);color:#fff;border:0;border-radius:4px;padding:16px 30px;cursor:pointer}
button:hover{background:var(--blue)}
button:focus-visible{outline:3px solid var(--blue);outline-offset:3px}
.result{display:flex;flex-wrap:wrap;align-items:center;gap:20px;margin-bottom:32px}
.stamp{font:800 2rem 'Bricolage Grotesque',sans-serif;border:6px double;border-radius:8px;padding:8px 22px;transform:rotate(-5deg);animation:stamp .35s ease-out}
.ok{color:var(--ok)}.no{color:var(--no)}
@keyframes stamp{from{transform:scale(1.8) rotate(-5deg);opacity:0}}
@media(prefers-reduced-motion:reduce){.stamp{animation:none}}
</style></head><body>
<header><div class="wrap"><h1>Will your home loan be approved?</h1>
<p>Fill in the application to see what the SVM model predicts.</p></div></header>
<main><div class="wrap sheet">
{% if error %}<p class="no" role="alert">{{ error }}</p>{% endif %}
{% if result is not none %}
<div class="result" role="status">
  <div class="stamp {{ 'ok' if result else 'no' }}">{{ 'Approved' if result else 'Not approved' }}</div>
  <span>This is a model prediction, not a lender's decision.</span>
</div>
{% endif %}
<form method="post">
{% macro select(name) %}<label>{{ choices[name][0] }}<select name="{{ name }}">
{% for value, text in choices[name][1] %}<option value="{{ value }}" {% if form.get(name) == value|string %}selected{% endif %}>{{ text }}</option>{% endfor %}
</select></label>{% endmacro %}
<fieldset><legend>About you</legend>
{% for n in ['Gender','Married','Dependents','Education','Self_Employed'] %}{{ select(n) }}{% endfor %}
</fieldset>
<fieldset><legend>Income and loan</legend>
{% for name, (label, default, low) in numbers.items() %}
<label>{{ label }}<input type="number" step="any" min="{{ low }}" name="{{ name }}" value="{{ form.get(name, default) }}" required></label>
{% endfor %}
</fieldset>
<fieldset><legend>Credit and property</legend>
{{ select('Credit_History') }}{{ select('Property_Area') }}
</fieldset>
<button type="submit">Check my loan</button>
</form>
</div></main></body></html>"""


@app.route("/", methods=["GET", "POST"])
def home():
    result, error = None, None
    if request.method == "POST":
        try:
            row = {name: float(request.form[name]) for name in FEATURES}
            result = int(model.predict(pd.DataFrame([row], columns=FEATURES))[0])
        except (KeyError, ValueError):
            error = "Please fill in every field with a valid number."
    return render_template_string(PAGE, result=result, error=error, form=request.form,
                                  choices=CHOICES, numbers=NUMBERS)


if __name__ == "__main__":
    app.run(debug=False)
