import numpy as np

# === FUNÇÕES AUXILIARES ===

def softmax(x):
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)

def relu(x):
    return np.maximum(0, x)

def layer_norm(x, eps=1e-6):
    media = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    return (x - media) / np.sqrt(var + eps)


# === SCALED DOT-PRODUCT ATTENTION ===

def scaled_dot_product_attention(Q, K, V):
    d_k = K.shape[-1]
    scores = Q @ K.transpose(0, 2, 1)
    scores = scores / np.sqrt(d_k)
    weights = softmax(scores)
    output = weights @ V
    return output


# === SELF-ATTENTION (com projeções WQ, WK, WV) ===

def self_attention(X, Wq, Wk, Wv):
    Q = X @ Wq
    K = X @ Wk
    V = X @ Wv
    return scaled_dot_product_attention(Q, K, V)


# === FEED-FORWARD NETWORK ===

def feed_forward(x, W1, b1, W2, b2):
    # primeira camada
    hidden = relu(x @ W1 + b1)
    # segunda camada
    output = hidden @ W2 + b2
    return output


# === BLOCO DO ENCODER ===

def encoder_block(X, Wq, Wk, Wv, W1, b1, W2, b2):
    # sub-camada 1
    att = self_attention(X, Wq, Wk, Wv)
    X_norm1 = layer_norm(X + att)

    # sub-camada 2
    ffn_out = feed_forward(X_norm1, W1, b1, W2, b2)
    X_out = layer_norm(X_norm1 + ffn_out)

    return X_out


# === ENCODER COMPLETO ===

def encoder(X, n_layers=6, d_model=512, d_ff=2048):
    # inicializa os pesos de cada camada
    pesos = []
    for i in range(n_layers):
        np.random.seed(i * 42)  # seed diferente por camada pra reproduzir
        Wq = np.random.randn(d_model, d_model) * 0.01
        Wk = np.random.randn(d_model, d_model) * 0.01
        Wv = np.random.randn(d_model, d_model) * 0.01
        W1 = np.random.randn(d_model, d_ff) * 0.01
        b1 = np.zeros((1, d_ff))
        W2 = np.random.randn(d_ff, d_model) * 0.01
        b2 = np.zeros((1, d_model))
        pesos.append((Wq, Wk, Wv, W1, b1, W2, b2))

    out = X
    for i in range(n_layers):
        Wq, Wk, Wv, W1, b1, W2, b2 = pesos[i]
        out = encoder_block(out, Wq, Wk, Wv, W1, b1, W2, b2)
        print(f"Camada {i+1} -> shape: {out.shape}")

    return out


# === MAIN ===

if __name__ == "__main__":
    batch = 2
    tokens = 10
    d_model = 512

    X = np.random.randn(batch, tokens, d_model)

    print(f"Entrada: {X.shape}")
    print("-" * 40)

    Z = encoder(X)

    print("-" * 40)
    print(f"Saída final (Z): {Z.shape}")

    assert Z.shape == X.shape, "ERRO: dimensões não batem!"
    print("Validação OK: entrada e saída com mesmas dimensões (Batch, Tokens, 512)")
