python train.py \
--trial 0 \
--data_path data/processed/bepro data/processed/statsbomb data/processed/wyscout \
--representation atomic \
--format std \
--task vaep \
--model tab_transformer \
--nb_prev_actions 3 \
--label scores \
--params_file params.json

python train.py \
--trial 1 \
--data_path data/processed/bepro data/processed/statsbomb data/processed/wyscout \
--representation atomic \
--format std \
--task vaep \
--model tab_transformer \
--nb_prev_actions 3 \
--label concedes \
--params_file params.json

python train.py \
--trial 0 \
--data_path data/processed/bepro data/processed/statsbomb data/processed/wyscout \
--representation atomic \
--format std \
--task vaep \
--model tab_transformer \
--nb_prev_actions 3 \
--label scores \
--params_file params.json

python train.py \
--trial 1 \
--data_path data/processed/bepro data/processed/statsbomb data/processed/wyscout \
--representation atomic \
--format std \
--task vaep \
--model tab_transformer \
--nb_prev_actions 3 \
--label concedes \
--params_file params.json