python train.py \
--trial 0 \
--data_path data/processed/bepro data/processed/statsbomb data/processed/wyscout \
--representation versa \
--nb_prev_actions 3 \
--model catboost \
--task 10_actions \
--format std \
--params_file params/versa_vaep.json

python train.py \
--trial 1 \
--data_path data/processed/bepro data/processed/statsbomb data/processed/wyscout \
--representation versa \
--nb_prev_actions 3 \
--model catboost \
--task 10_actions \
--format full \
--params_file params/versa_vaep.json

python train.py \
--trial 2 \
--data_path data/processed/bepro data/processed/statsbomb data/processed/wyscout \
--representation versa \
--nb_prev_actions 3 \
--model catboost \
--task 10_actions \
--format simp \
--params_file params/versa_vaep.json

python train.py \
--trial 3 \
--data_path data/processed/bepro data/processed/statsbomb data/processed/wyscout \
--representation versa \
--nb_prev_actions 20 \
--model lstm \
--task 10_actions \
--format full \
--params_file params/versa_vaep.json

python train.py \
--trial 4 \
--data_path data/processed/bepro data/processed/statsbomb data/processed/wyscout \
--representation versa \
--nb_prev_actions 20 \
--model gru \
--task 10_actions \
--format full \
--params_file params/versa_vaep.json

python train.py \
--trial 5 \
--data_path data/processed/bepro data/processed/statsbomb data/processed/wyscout \
--representation versa \
--nb_prev_actions 20 \
--model transformer \
--task 10_actions \
--format full \
--params_file params/versa_vaep.json