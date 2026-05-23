python train.py \
--trial 0 \
--data_path data/processed/bepro data/processed/statsbomb data/processed/wyscout \
--representation versa \
--format std \
--task vaep \
--model tab_transformer \
--nb_prev_actions 3 \
--label scores \
--params_file params.json

python train.py \
--trial 1 \
--data_path data/processed/bepro data/processed/statsbomb data/processed/wyscout \
--representation versa \
--format std \
--task vaep \
--model tab_transformer \
--nb_prev_actions 3 \
--label concedes \
--params_file params.json

python train.py \
--trial 2 \
--data_path data/processed/bepro data/processed/statsbomb data/processed/wyscout \
--representation versa \
--format full \
--task vaep \
--model tab_transformer \
--nb_prev_actions 3 \
--label scores \
--params_file params.json


python train.py \
--trial 3 \
--data_path data/processed/bepro data/processed/statsbomb data/processed/wyscout \
--representation versa \
--format full \
--task vaep \
--model tab_transformer \
--nb_prev_actions 3 \
--label concedes \
--params_file params.json


python train.py \
--trial 0 \
--data_path data/processed/bepro data/processed/statsbomb data/processed/wyscout \
--representation versa \
--format full \
--task vaep \
--model transformer \
--nb_prev_actions 10 \
--label scores \
--params_file params.json \
--debug

python train.py \
--trial 1 \
--data_path data/processed/bepro data/processed/statsbomb data/processed/wyscout \
--representation versa \
--format full \
--task vaep \
--model transformer \
--nb_prev_actions 10 \
--label concedes \
--params_file params.json \
--debug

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
