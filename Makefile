.PHONY: install test data prepare train eval demo all clean

install:
	pip install -r requirements.txt && pip install -e .

test:
	python -m pytest tests/ -q

data:
	python scripts/create_synthetic_demo_data.py --n 60 --size 512

prepare:
	python scripts/prepare_data.py --output_dir data/ --patch_size 256

train:
	python scripts/train.py --config train_config.yaml \
		--data_h5 data/processed/patches/dataset.h5 --epochs 2 --no_wandb

eval:
	python scripts/evaluate.py --checkpoint outputs/checkpoints/best.pt \
		--test_h5 data/processed/patches/dataset.h5

demo:
	python demo/app.py

all: data prepare train eval

clean:
	rm -rf data/processed/_stage outputs/figures/*.png outputs/results/*.csv \
		outputs/results/*.json __pycache__ */__pycache__ */*/__pycache__
