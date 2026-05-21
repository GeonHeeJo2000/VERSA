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
Training scripts for each data representation are located in the [train_sh](https://github.com/UoS-CIDA-Lab/soccer-metric-lab/tree/geonhee_CIKM/train_sh) directory.

| Argument            | Type       | Required | Description             | Example Values (Full)                                                                        |
| ------------------- | ---------- | -------- | ----------------------- | -------------------------------------------------------------------------------------------- |
| `--trial`           | int        | ✅        | 실험 구분을 위한 trial 번호      | `0`, `1`, `2`                                                                        |
| `--data_path`       | str (list) | ✅        | 사용할 데이터셋 경로   | `data/processed/bepro data/processed/statsbomb data/processed/wyscout`           |
| `--representation`  | str        | ✅        | 데이터 표현 방식               | `spadl`, `atomic`, `versa`                                                             |
| `--format`          | str        | ✅        | 데이터 포맷 유형               | `std`, `full`                                                                          |
| `--task`            | str        | ✅        | 수행할 task 유형             | `vaep`, `correct`                                                                        |
| `--model`           | str        | ✅        | 사용할 모델 종류               | `XGBoost`, `CatBoost`, `TabPFN`, `TabNet`, `TabTransformer`, `FT-transformer`, `LSTM`, `GRU`, `Transformer`                              |
| `--nb_prev_actions` | int        | ✅        | 입력으로 사용할 이전 action 개수   | `3`, `10`, `20`                                                                      |
| `--label`           | str        | ❌        | 예측할 label (task에 따라 다름) | `scores`, `concedes`, `events`                                                          |
| `--params_file`     | str        | ✅        | 모델 파라미터 JSON 파일 경로      | `params.json`                                                                          |
| `--debug`           | flag       | ❌        | 디버그 모드 (소량 데이터로 빠르게 실행) | `--debug` (있으면 True, 없으면 False)                                                              |


```bash
# SPADL Example: VAEP (Scores)
python train.py \
--trial 0 \
--data_path data/processed/bepro data/processed/statsbomb data/processed/wyscout \
--representation spadl \
--nb_prev_actions 3 \
--model catboost \
--task 10_actions \
--format std \
--params_file params/spadl_vaep.json

# Atomic SPADL Example: VAEP (Scores)
python train.py \
--trial 0 \
--data_path data/processed/bepro data/processed/statsbomb data/processed/wyscout \
--representation atomic \
--nb_prev_actions 20 \
--model transformer \
--task 10_actions \
--format std \
--params_file params/atomic_vaep.json

# VERSA Example: VAEP (Scores)
python train.py \
--trial 1 \
--data_path data/processed/bepro data/processed/statsbomb data/processed/wyscout \
--representation versa \
--format full \
--task vaep \
--model catboost \
--nb_prev_actions 10 \
--label scores \
--params_file params/versa_vaep.json

# VERSA Example: VAEP (Concedes)
python train.py \
--trial 1 \
--data_path data/processed/bepro data/processed/statsbomb data/processed/wyscout \
--representation versa \
--format full \
--task vaep \
--model catboost \
--nb_prev_actions 10 \
--label scores \
--params_file params/versa_vaep.json

# VERSA Example: VAEP (Event Correction)
python train.py \
--trial 2 \
--data_path data/processed/bepro data/processed/statsbomb data/processed/wyscout \
--representation versa \
--format full \
--task correct \
--model transformer \
--nb_prev_actions 10 \
--label events \
--params_file params.json \
--debug

```


## Running Jupyter Notebooks

You can find the analysis src/notebooks directory. Please execute the appropriate Jupyter notebook corresponding to the representation (SPADL, ATOMIC-SPADL, or VERSA).

* **`1-calculate_vaep.ipynb`**: Calculates VAEP values based on the trained VAEP models (located in the [`stores`](https://www.google.com/search?q=%5Bhttps://github.com/UoS-CIDA-Lab/soccer-metric-lab/tree/geonhee_KBS/stores%5D(https://github.com/UoS-CIDA-Lab/soccer-metric-lab/tree/geonhee_KBS/stores)) directory).
* **`2-experiment_consistency.ipynb`**: Evaluates the data consistency between the common datasets (La Liga, World Cup) collected from both StatsBomb and Wyscout.
* **`3-experiment_vaep_correlation.ipynb`**: Evaluates the consistency of the computed VAEP values across the common datasets (La Liga, World Cup) from StatsBomb and Wyscout.
* **`4-analysis_error_case.ipynb`**: Analyzes specific error cases detected using the VERSA representation.