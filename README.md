# Credit Approval Prediction App

A Python and Streamlit demo built with the [UCI Credit Approval dataset](https://archive.ics.uci.edu/dataset/27/credit+approval).

- **Input:** Fill in 15 anonymized features (`A1`–`A15`). No names, documents, or real applicant details are needed.
- **Output:** Click **Predict** to see the ensemble's predicted class, shown as the dataset's original label: `+` or `-`.
- **Run:** Clone the repository and use the quick start below to launch the app locally.

![Streamlit form and prediction result for a synthetic example](docs/credit-approval-demo.png)

*Screenshot from a local run with synthetic inputs. This is a portfolio demo, not a tool for lending decisions.*

## Quick start

From the repository root, create a virtual environment with **Python 3.12**:

```bash
python -m venv .venv
source .venv/bin/activate
# On Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install streamlit==1.68.0 numpy==1.26.4 pandas==2.2.3 scipy==1.13.1 scikit-learn==1.4.2
python -m streamlit run app_credit_approval.py
```

Open the local URL shown in the terminal, then click **Predict** to try the default values. The tested setup uses scikit-learn 1.4.2, the version used to save the bundled model.

## How it works

The app preprocesses the inputs, runs a neural network, k-nearest neighbors, and a support vector machine, then returns the class by majority vote. See [the Streamlit app](app_credit_approval.py) and [the project notebook](credit_approval_streamlit.ipynb) for details.
