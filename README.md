# VERSA

## Python Environment Setup
```bash
conda create -n versa python=3.11.0
conda activate versa
pip install -e .
```

## How to Access Data

### 1. Bepro Data (Private)
Access to the Bepro dataset is private and requires an official API key and access token. Once obtained, you can download the data using:

```bash
python data/download_raw_data.py --provider bepro 
```

### 2. StatsBomb Data (Public)
StatsBomb data is available from two different public sources. Please note the different access methods:
* FIFA World Cup & La Liga (Open Data): Running the script below will automatically download and structure this dataset.
* J1 League: You must manually download this dataset from the [Hudl StatsBom Website](https://www.hudl.com/blog/j1-league-free-data-statsbomb) and upload the files to the `data/raw/statsbomb/JLEAGUE1` folder.

```bash
python data/download_raw_data.py --provider statsbomb 
```

### 3. Wyscout Data (Public)
The Wyscout dataset is publicly available. You can download it using:

```bash
python data/download_raw_data.py --provider wyscout
```

## Data Preprocessing
You can preprocess the raw data into different representations.

* **Providers:** `bepro`, `statsbomb`, `wyscout`
* **Representations:** `spadl`, `atomic`, `versa`

```bash
# Example
python preprocess_data.py --provider bepro --representation spadl --save_path ./data/processed/bepro/spadl --n_jobs -1
python preprocess_data.py --provider bepro --representation atomic --save_path ./data/processed/bepro/atomic --n_jobs -1
python preprocess_data.py --provider bepro --representation versa --save_path ./data/processed/bepro/versa --n_jobs -1
```

## Model Training
Training scripts for each data representation are located in the [train_sh](https://github.com/UoS-CIDA-Lab/soccer-metric-lab/tree/geonhee_KBS/train_sh) directory.

```bash
# SPADL Example
python train.py \
--trial 0 \
--data_path data/processed/bepro data/processed/statsbomb data/processed/wyscout \
--representation spadl \
--nb_prev_actions 3 \
--model catboost \
--task 10_actions \
--format std \
--params_file params/spadl_vaep.json

# Atomic SPADL Example
python train.py \
--trial 0 \
--data_path data/processed/bepro data/processed/statsbomb data/processed/wyscout \
--representation atomic \
--nb_prev_actions 20 \
--model transformer \
--task 10_actions \
--format std \
--params_file params/atomic_vaep.json

# VERSA Example
python train.py \
--trial 0 \
--data_path data/processed/bepro data/processed/statsbomb data/processed/wyscout \
--representation versa \
--nb_prev_actions 20 \
--model transformer \
--task 10_actions \
--format full \
--params_file params/versa_vaep.json
```

## VERSA MAP Traning
To compute the heatmap for the VERSA-MAP, run the following script:

```bash
python calculate_heatmap.py
```

After the calculation is complete, run the [`6-compute-vaep-map.ipynb`](https://github.com/UoS-CIDA-Lab/soccer-metric-lab/blob/geonhee_KBS/src/VERSA/6-compute-vaep-map.ipynb) to check and visualize the VERSA-MAP results.

## Running Jupyter Notebooks

You can find the analysis notebooks in the [`src`](https://www.google.com/search?q=%5Bhttps://github.com/UoS-CIDA-Lab/soccer-metric-lab/tree/geonhee_KBS/src%5D(https://github.com/UoS-CIDA-Lab/soccer-metric-lab/tree/geonhee_KBS/src)) directory. Please execute the appropriate Jupyter notebook corresponding to the representation (SPADL, ATOMIC-SPADL, or VERSA).

* **`1-calculate_vaep.ipynb`**: Calculates VAEP values based on the trained VAEP models (located in the [`stores`](https://www.google.com/search?q=%5Bhttps://github.com/UoS-CIDA-Lab/soccer-metric-lab/tree/geonhee_KBS/stores%5D(https://github.com/UoS-CIDA-Lab/soccer-metric-lab/tree/geonhee_KBS/stores)) directory).
* **`2-experiment_consistency.ipynb`**: Evaluates the data consistency between the common datasets (La Liga, World Cup) collected from both StatsBomb and Wyscout.
* **`3-experiment_vaep_correlation.ipynb`**: Evaluates the consistency of the computed VAEP values across the common datasets (La Liga, World Cup) from StatsBomb and Wyscout.
* **`4-analysis_error_case.ipynb`**: Analyzes specific error cases detected using the VERSA representation.
* **`5-compute-heatmap.ipynb`**: Provides examples for heatmap calculations required to generate the VERSA-MAP. (Note: For full dataset execution, please run `python calculate_heatmap.py` instead).
* **`6-compute-vaep-values-heatmap.ipynb`**: Computes and finalizes the VERSA-MAP after the initial heatmaps have been generated.