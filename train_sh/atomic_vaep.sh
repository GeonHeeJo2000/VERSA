python train.py \
--trial 0 \
--data_path data/processed/bepro data/processed/statsbomb data/processed/wyscout \
--representation atomic \
--format std \
--task vaep \
--model lstm \
--nb_prev_actions 10 \
--label scores \
--params_file params.json

python train.py \
--trial 1 \
--data_path data/processed_copy/bepro data/processed_copy/statsbomb data/processed_copy/wyscout \
--representation atomic \
--format std \
--task vaep \
--model lstm \
--nb_prev_actions 10 \
--label concedes \
--params_file params.json

python train.py \
--trial 2 \
--data_path data/processed/bepro data/processed/statsbomb data/processed/wyscout \
--representation atomic \
--format std \
--task vaep \
--model lstm \
--nb_prev_actions 10 \
--label scores \
--params_file params.json

python train.py \
--trial 3 \
--data_path data/processed/bepro data/processed/statsbomb data/processed/wyscout \
--representation atomic \
--format std \
--task vaep \
--model lstm \
--nb_prev_actions 10 \
--label concedes \
--params_file params.json