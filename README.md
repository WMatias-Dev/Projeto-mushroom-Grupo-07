# Projeto Mushroom

Projeto desenvolvido para o P3 de Inteligência Artificial da UFMA.

Integrantes:

- William Lopes Matias
- Wallace Carlos Carvalho Barbosa
- Marlos Glauber Ramos Ribeiro

O projeto usa o conjunto de dados Mushroom para classificar cogumelos como comestíveis ou venenosos. O fluxo do script faz análise exploratória, tratamento de dados categóricos, treinamento de um modelo SVM e avaliação final em um conjunto de teste separado.

## Objetivo

O objetivo é prever se um cogumelo é comestível ou venenoso com base em características como formato, cor, odor, tamanho e habitat.

## O que o projeto faz

- Carrega o dataset `agaricus-lepiota.data`
- Exibe as primeiras linhas e informações básicas do conjunto de dados
- Mostra a distribuição das classes e do atributo odor
- Conta valores ausentes representados por `?`
- Separa treino e teste com estratificação
- Aplica pré-processamento com imputação e one-hot encoding
- Treina um modelo `SVC` com busca de hiperparâmetros via `GridSearchCV`
- Avalia o melhor modelo com acurácia, matriz de confusão e relatório de classificação

## Requisitos

- Python 3.10 ou superior
- Bibliotecas:
  - pandas
  - matplotlib
  - scikit-learn

## Como preparar o ambiente

Instale as dependências com:

```bash
pip install pandas matplotlib scikit-learn
```

## Dataset

O script espera o arquivo `agaricus-lepiota.data` na mesma pasta do arquivo principal. Se o dataset ainda não estiver no projeto, baixe a base Mushroom e salve o arquivo com esse nome no diretório do script.

## Como executar

Execute o arquivo principal a partir da pasta do projeto:

```bash
python "projeto mushroom.py"
```

Durante a execução, o script vai imprimir os resultados no terminal e abrir gráficos com a distribuição das classes e dos odores.

## Estrutura do projeto

```text
Projeto_Mushroom/
├── README.md
└── projeto mushroom.py
└── agaricus-lepiota.data
```

## Observações

- O pré-processamento está dentro de um pipeline para evitar vazamento de dados entre treino e teste.
- O modelo final é escolhido com validação cruzada e depois testado apenas no conjunto de teste.
- Se quiser, você pode adaptar o script para salvar os gráficos ou exportar os resultados em arquivos CSV.