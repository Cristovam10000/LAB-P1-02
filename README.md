# Transformer Encoder - Laboratório P1-02

Implementação do Encoder do Transformer usando apenas NumPy.

## Como rodar

1. Instale o NumPy (caso não tenha):
```
pip install numpy
```

2. Execute o arquivo principal:
```
python encoder.py
```

A saída mostra o shape do tensor passando pelas 6 camadas do encoder, validando que a dimensão se mantém em `(Batch, Tokens, 512)`.

## Estrutura do código

- `softmax()` - Função softmax implementada manualmente com `np.exp`
- `relu()` - Função de ativação ReLU
- `layer_norm()` - Normalização de camada (último eixo)
- `scaled_dot_product_attention()` - Atenção com scaling por √d_k
- `self_attention()` - Projeções Q, K, V e chamada da atenção
- `feed_forward()` - Rede feed-forward com expansão para d_ff e contração para d_model
- `encoder_block()` - Um bloco completo (attention + residual + norm + FFN + residual + norm)
- `encoder()` - Stack de 6 blocos encoder

## Nota de crédito

Claude (Anthropic) foi consultado para tirar dúvidas sobre sintaxe do NumPy durante o desenvolvimento.
