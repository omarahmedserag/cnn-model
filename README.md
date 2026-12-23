# CNN and Reinforcement Learning Experiments

This repository contains educational Python and notebook examples for convolutional neural networks (CNNs), supervised behaviour cloning, and deep reinforcement learning. The project includes small PyTorch and TensorFlow demonstrations as well as Stable-Baselines3 agents for LunarLander and ViZDoom environments.

## Project structure

```text
cnn-model/
├── examples/
│   ├── mnist_tensorflow.py       # TensorFlow/Keras CNN trained on MNIST
│   └── simple_policy_gradient.py # Small PyTorch policy-gradient demonstration
├── src/
│   ├── learning_from_demonstrations/
│   │   ├── supervised_policy.py  # CNN that learns from recorded screenshots
│   │   └── vizdoom_demonstration.py
│   └── reinforcement_learning/
│       └── vizdoom_agent.py      # DQN, A2C, and PPO agent runner
├── notebooks/
│   ├── framework_check.ipynb     # PyTorch and TensorFlow environment check
│   └── mnist_cnn.ipynb           # MNIST CNN experiment in Colab
├── models/lunar_lander/          # Example pretrained LunarLander policies
├── requirements.txt
└── README.md
```

## Main components

### TensorFlow MNIST CNN

`examples/mnist_tensorflow.py` trains a convolutional neural network on the MNIST handwritten-digit dataset. It reports GPU availability and prints a model summary before training.

### PyTorch policy-gradient example

`examples/simple_policy_gradient.py` demonstrates a small neural network choosing one of four actions for a fixed state. It uses a reward-based policy objective and is intended as a minimal teaching example.

### Supervised behaviour cloning

`src/learning_from_demonstrations/supervised_policy.py` converts individual game screenshots into sequences and trains a PyTorch CNN to predict actions. It expects demonstration frames under `vizdoom-1img/` and creates stacked frames under `vizdoom-4img/`.

`src/learning_from_demonstrations/vizdoom_demonstration.py` can collect demonstration actions with the keyboard or evaluate a trained supervised policy.

### Deep reinforcement learning

`src/reinforcement_learning/vizdoom_agent.py` provides a shared runner for DQN, A2C, and PPO agents. LunarLander is configured by default; ViZDoom can be selected by changing `environment_id`.

## Setup

Python 3.10 or a compatible Python 3 environment is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

ViZDoom and some Gymnasium environments may require additional system packages. On Debian/Ubuntu, for example:

```bash
sudo apt-get update
sudo apt-get install -y python3-opencv libgl1
```

Box2D support is also required for LunarLander:

```bash
python -m pip install "gymnasium[box2d]"
python -m pip install swig
```

## Usage

Run all commands from the repository root.

### TensorFlow MNIST example

```bash
python examples/mnist_tensorflow.py
```

### PyTorch policy-gradient example

```bash
python examples/simple_policy_gradient.py
```

### LunarLander reinforcement learning

Train an agent and save its policy:

```bash
python src/reinforcement_learning/vizdoom_agent.py train PPO
```

Test a saved policy with an explicit seed:

```bash
python src/reinforcement_learning/vizdoom_agent.py test PPO 152
```

Supported algorithms are `DQN`, `A2C`, and `PPO`. Example policies are stored in `models/lunar_lander/`.

### ViZDoom behaviour cloning

Collect demonstration data with arrow-key controls:

```bash
python src/learning_from_demonstrations/vizdoom_demonstration.py train human
```

Train the supervised policy:

```bash
python src/learning_from_demonstrations/supervised_policy.py
```

Test the supervised policy:

```bash
python src/learning_from_demonstrations/vizdoom_demonstration.py test human
```

The demonstration workflow uses these data directories:

```text
vizdoom-1img/  # individual screenshots collected from the game
vizdoom-4img/  # generated four-frame action sequences
```

Both directories must use class subfolders named after the action IDs. The training script creates `vizdoom-4img/` from `vizdoom-1img/` when that target directory does not already exist.

## Notebooks

Open `notebooks/mnist_cnn.ipynb` or `notebooks/framework_check.ipynb` in Jupyter Lab or Google Colab. The notebooks are preserved in JSON format and can be opened directly from GitHub.

## Generated files

Training can create files outside the source directories, including:

- `logs/` — Stable-Baselines3 environment and training logs
- `models/lunar_lander/` — saved LunarLander policy files
- `VizDoom-SPT.pth` — trained supervised behaviour-cloning model
- `vizdoom-1img/` and `vizdoom-4img/` — demonstration image datasets

These paths keep generated data separate from the educational source code.

## Known limitations

- ViZDoom setup is platform-dependent and may require a graphical desktop or display server.
- Demonstration collection depends on keyboard timing and image filename formats.
- Some example scripts use fixed epochs, seeds, paths, or episode counts for teaching purposes.
- Pretrained policies are examples and may not generalize to environments or dependency versions other than those used during training.
