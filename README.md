# Laboratório 3: Implementando o Decoder (Transformer)

[cite_start]Este repositório contém a implementação prática dos blocos matemáticos centrais de um *Decoder* dentro da arquitetura Transformer, conforme as diretrizes do *Instituto de Ensino Superior (icev)*[cite: 1, 2, 25, 26].

##  Objetivos de Aprendizagem
[cite_start]O foco deste laboratório é transitar da extração de contexto (visto no Encoder) para a *geração de texto fluente*[cite: 4, 5].
1. [cite_start]Dominar a álgebra linear por trás do *Causal Masking* (Look-Ahead Mask)[cite: 8].
2. [cite_start]Implementar a *Cross-Attention*, integrando as redes neurais do Encoder e Decoder[cite: 9].
3. [cite_start]Simular um loop de *geração auto-regressiva*[cite: 10].

---

##  Tarefas Implementadas

### 1. Máscara Causal (Look-Ahead Mask)
[cite_start]Para evitar que o modelo "olhe para o futuro" durante o treinamento paralelo em GPUs, injetamos uma máscara matricial $M$ antes do cálculo do Softmax[cite: 12, 13].
* [cite_start]*Função:* create_causal_mask(seq_len)[cite: 16].
* [cite_start]*Lógica:* Retorna uma matriz onde a parte triangular superior contém $-\infty$, garantindo que as probabilidades de palavras futuras sejam estritamente $0.0$ após o Softmax[cite: 17, 19].
* [cite_start]*Equação:* $Attention(Q,K,V)=softmax(\frac{QK^{T}}{\sqrt{d_{k}}}+M)V$[cite: 14].

### 2. Ponte Encoder-Decoder (Cross-Attention)
[cite_start]Diferente do Self-Attention, aqui as representações cruzam fronteiras[cite: 27].
* [cite_start]A *Query (Q)* deriva do estado atual da geração no Decoder (decoder_state)[cite: 28, 33].
* [cite_start]As *Keys (K)* e *Values (V)* derivam da "memória" lida pelo Encoder (encoder_output)[cite: 28, 34].
* [cite_start]*Nota:* Nesta etapa não se usa máscara causal, pois o modelo deve ler a frase original completa[cite: 35].

### 3. Loop de Inferência Auto-Regressivo
[cite_start]O modelo trabalha como um laço de repetição condicionado na produção anterior[cite: 37].
* [cite_start]*Geração:* A cada passo, o modelo emite uma distribuição de probabilidades para o próximo token[cite: 38].
* [cite_start]*Seleção:* Utilizamos argmax para selecionar o token mais provável[cite: 43].
* [cite_start]*Condição de Parada:* O loop é interrompido imediatamente ao gerar o token fictício <EOS> (End Of Sentence)[cite: 45].

---

##  Como Executar
1. Certifique-se de ter o *Python 3.x* e a biblioteca *PyTorch* instalados.
2. Execute o script principal:
   ```bash
   python laboratorio_3_decoder.py
