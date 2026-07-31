# Breast Ultrasound Segmentation

## 1. Instalação e Dependências

Para rodar este projeto, certifique-se de instalar as dependências necessárias listadas no `requirements.txt`.
Recomendamos o uso do **Conda** ou um ambiente virtual (venv):

```bash
# Se utilizar conda:
# conda create -n segmentacao python=3.10
# conda activate segmentacao

pip install -r requirements.txt
```

## 2. Origem dos Dados
**Dataset**: [Breast Ultrasound Images Dataset](https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset)

Baixe o dataset através do link acima e extraia o conteúdo do `.zip` na raiz da pasta `Dataset`. Isso deve manter a estrutura original em `Dataset/Dataset_BUSI_with_GT/`.

## 3. Fluxo de Execução e Formatação

Para simplificar o uso do dataset, os dados são reestruturados e qualquer imagem com múltiplas anotações tem suas máscaras combinadas (bitwise OR). 

Para rodar essa estruturação inicial, execute o notebook principal de formatação:
- **Notebook de Formatação**: `1 - Format.ipynb`

### Estrutura dos Dados (Pós-formatação)
Após a execução do notebook, os dados perdem a separação inicial de classes e são organizados de forma sequencial (de `1.png` a `n.png`). As pastas de saída são:
- `Dataset/images/`: Imagens de ultrassom originais.
- `Dataset/masks/`: Suas respectivas máscaras (labels) combinadas, contendo o exato mesmo nome numérico.

*(Nota: a separação e divisões de treino, validação e teste ocorrem automaticamente de forma dinâmica no DataLoader durante o treinamento).*

## 4. Pipeline de Treinamento

Toda a lógica de modelagem, arquitetura e treinamento está consolidada em:
- **Notebook de Treinamento**: `2 - Model.ipynb`

### Principais Funcionalidades do Pipeline:
- **Visualização Clara**: O pipeline gera exemplos das imagens brutas, de suas máscaras isoladas e da máscara sobreposta à imagem de entrada, facilitando o entendimento visual antes do treino.
- **Métricas Focadas**: Utilizamos a **IoU (Intersection over Union)** como principal métrica. O conceito é detalhado diretamente no notebook (usando recursos visuais/matemáticos).
- **Variáveis Globais Ajustáveis**: Todas as configurações vitais (`EPOCHS`, `LR`, `BATCH_SIZE`, etc.) residem no começo do código, com breves comentários, para sintonia fina rápida.
- **Múltiplas Redes Disponíveis**: A seleção da arquitetura (entre **UNet, UNet++, SegResNet, ResUnet, VNet**) é feita alterando uma única variável global (`NETWORK`), suportada por uma classe de despacho (factory).
- **Acompanhamento (TQDM)**: O loop de treinamento apresenta barras de progresso informativas em cada época indicando as perdas e o avanço.
