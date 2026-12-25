# nowcasting_gdp
Macroeconometrics and Machine Learning project. Real-time nowcasts of US GDP growth: do nonlinearity and memory help?

The project design is in `MacroeconometricsMLProject.pdf`.


## Set up for each contributor
```
git clone https://github.com/LiSeMaRc/nowcasting_gdp.git
cd nowcasting_gdp
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
copy .env.example .env
```
Then edit `.env`: `WORKSPACE_DATA_DIR` points to your own data folder (`data/` in the repository if left out),
and `FRED_API_KEY` is your FRED key.


## Notebooks
| Notebook | Content |
|---|---|
| `data_desc_stats.ipynb` | download, real-time snapshots, preprocessing, descriptive statistics |
| `dynamic_factor_model.ipynb` | dynamic factor model |
| `random_forest.ipynb` | random forest |
| `neural_network.ipynb` | LSTM |
| `comparison.ipynb` | comparison of the models and benchmarks |


## Code map (`scripts/`)
| Module | Content |
|---|---|
| `config.py` | data paths (from `.env`), seed, plotly theme `project` |
| `utils.py` | `save_fig` (PNG), `save_latex_table` (booktabs) |
| `data.py` | to fill: download, calendar, snapshots, preprocessing |
| `models.py` | to fill: AR(1), DFM, random forest, LSTM |
| `evaluation.py` | to fill: metrics, tests, validation |
| `comparison.py` | to fill: tables and figures across models |
