python train.py \
--trial 0 \
--data_path data/processed/bepro data/processed/statsbomb data/processed/wyscout \
--representation atomic \
--nb_prev_actions 3 \
--model catboost \
--task 10_actions \
--format std \
--params_file params/atomic_vaep.json

python train.py \
--trial 1 \
--data_path data/processed/bepro data/processed/statsbomb data/processed/wyscout \
--representation atomic \
--nb_prev_actions 20 \
--model transformer \
--task 10_actions \
--format std \
--params_file params/atomic_vaep.json

