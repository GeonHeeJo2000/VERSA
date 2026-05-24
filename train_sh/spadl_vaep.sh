python train.py \
--trial 2 \
--data_path data/processed/bepro data/processed/statsbomb data/processed/wyscout \
--representation spadl \
--format std \
--task vaep \
--model lstm \
--nb_prev_actions 10 \
--label scores \
--params_file params.json \
--debug

python train.py \
--trial 3 \
--data_path data/processed_copy/bepro data/processed_copy/statsbomb data/processed_copy/wyscout \
--representation spadl \
--format std \
--task vaep \
--model lstm \
--nb_prev_actions 10 \
--label concedes \
--params_file params.json


python train.py \
--trial 2 \
--data_path data/processed/bepro data/processed/statsbomb data/processed/wyscout \
--representation spadl \
--format std \
--task vaep \
--model tab_transformer \
--nb_prev_actions 3 \
--label scores \
--params_file params.json \
--debug

python train.py \
--trial 3 \
--data_path data/processed/bepro data/processed/statsbomb data/processed/wyscout \
--representation spadl \
--format std \
--task vaep \
--model tabnet \
--nb_prev_actions 3 \
--label concedes \
--params_file params.json \
--debug