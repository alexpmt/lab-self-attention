import numpy as np


def softmax(x):
    exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)


def scaled_dot_product_attention(Q, K, V):
    dk = K.shape[1]

    # 1. Produto escalar
    scores = np.dot(Q, K.T)

    # 2. Scaling
    scaled_scores = scores / np.sqrt(dk)

    # 3. Softmax por linha
    attention_weights = softmax(scaled_scores)

    # 4. Multiplicação pelo V
    output = np.dot(attention_weights, V)

    return output