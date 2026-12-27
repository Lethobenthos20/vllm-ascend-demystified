# 纯P  128K
python3 aisbench_test.py --input_len 131072 --output_len 1 --data_num 64 --concurrency 16 --request_rate 0 --dataset_type prefix_cache --repeat_rate 0.9

# 纯D  128K
python3 aisbench_test.py --input_len 131072 --output_len 1024 --data_num 64 --concurrency 16 --request_rate 0 --dataset_type prefix_cache --repeat_rate 1.0

# 纯P  16K
python3 aisbench_test.py --input_len 16384 --output_len 1 --data_num 64 --concurrency 16 --request_rate 0 --dataset_type prefix_cache --repeat_rate 0.9

# 纯D  16K
python3 aisbench_test.py --input_len 16384 --output_len 1024 --data_num 64 --concurrency 16 --request_rate 0 --dataset_type prefix_cache --repeat_rate 1.0