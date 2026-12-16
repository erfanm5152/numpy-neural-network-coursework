# Neural Network in NumPy

A Computational Intelligence lab that classifies 28×28 handwritten digits. The notebook reads the binary IDX images and labels, flattens each image to 784 inputs, and learns weights using a forward pass and manual backpropagation in NumPy. The largest experiment uses two hidden layers of 16 units each and 10 output activations. The predicted digit is the index of the largest activation.

![Network architecture from image pixels to the ten output activations](docs/network-architecture.png)

## Problem and solution

Learn a ten-class digit classifier from image and label files using array operations. Each training image becomes one input vector and each label selects the target output. The forward pass calculates activations layer by layer. Backpropagation propagates the output error through the layers so each weight can be updated. The batch experiments organize the same kind of computation into matrices, reducing the need to loop over images in Python.

Use the diagram to follow one prediction from pixels through the hidden layers. Use the cost and accuracy below to distinguish optimization on the training set from performance on its held-out test set.

## Experiments and recorded results

The notebook starts with smaller training subsets, then compares per-example and matrix-based batch computation before running the final configuration on 60,000 images. The saved final run used batches of 50 for five epochs.

| Split | Correct | Accuracy in the saved run |
| --- | ---: | ---: |
| Training | 54,475 / 60,000 | 90.79% |
| Held-out test | 9,049 / 10,000 | 90.49% |

![Original notebook plot showing cost over the five full-training epochs](docs/training-cost.png)

The accuracy and plot come from the notebook's saved outputs. Because the weights are initialized randomly, a rerun may produce different values.

## Dataset

The notebook uses [MNIST](https://www.tensorflow.org/datasets/catalog/mnist) for ten-class handwritten digit recognition. Its saved results use the original 60,000 training images and 10,000 test images. Use the four original IDX files with the names in the instructions below. If your download comes as compressed IDX archives, unpack them before running the notebook.

## Reproduce the notebook

1. Install the packages with `python -m pip install -r requirements.txt` and open [the coursework notebook](notebooks/idx-neural-network.ipynb) in JupyterLab.
2. Place the uncompressed IDX files in the notebook's working directory. The notebook expects `train-images.idx3-ubyte`, `train-labels.idx1-ubyte`, `t10k-images.idx3-ubyte` and `t10k-labels.idx1-ubyte`.
3. Run the cells in order. The final section plots the full-data training cost and evaluates the held-out set.
