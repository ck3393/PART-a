# Run Part A in VS Code

1. Extract the ZIP. In VS Code, use **File → Open Folder** and select the extracted **Part A** folder.
2. Use Python 3.11 or newer and the VS Code Python and Jupyter extensions. In the VS Code terminal, install the packages with `python -m pip install -r requirements.txt` (or `py -m pip install -r requirements.txt` on Windows if you use the Python launcher). Select that Python environment as the notebook kernel.
3. Open **PartA.ipynb** and choose **Run All**.

The notebook uses the included cleaned snapshot by default. To rebuild from the original Kaggle dataset, place the full `archive.zip` next to the notebook and choose **Run All** again. That ZIP must contain the 11 source CSVs.

The included `linkedln dataset.csv` is the original cleaned snapshot. If you add the raw archive, the notebook regenerates that CSV. Both modes save three charts in `eda_v1`.
