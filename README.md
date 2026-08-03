# Breast Ultrasound Segmentation

## 1. Instalação e Dependências

Basta ter o **Python 3** instalado normalmente no sistema. Para conferir, abra o terminal e digite:

```bash
python3 --version    # Linux/Mac
python --version     # Windows
```

Se a versão aparecer, o `pip` já veio junto (confirme com `pip --version` ou `pip3 --version`). Com isso, instale as dependências direto:

```bash
pip install -r requirements.txt
```

> [!NOTE]
> Na primeira execução o `segmentation-models-pytorch` baixa os pesos pré-treinados do encoder (ImageNet), então é preciso conexão com a internet nesse momento.

## 2. Origem dos Dados
**Dataset**: [Breast Ultrasound Images Dataset](https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset)

Baixe o dataset através do link acima e extraia o conteúdo do `.zip` na raiz da pasta `Dataset`. Isso deve manter a estrutura original em `Dataset/Dataset_BUSI_with_GT/`.

## 3. Fluxo de Execução e Formatação

Para simplificar o uso do dataset original, os dados são reestruturados e qualquer imagem com múltiplas anotações tem suas máscaras combinadas (bitwise OR). 

> [!IMPORTANT]
> **Classe "normal" excluída por padrão.** As 133 imagens da classe "normal" possuem máscaras completamente vazias (sem lesão). Incluí-las inflaria artificialmente as métricas de segmentação (IoU, Dice). Para incluí-las, basta esvaziar a lista `EXCLUDE_CLASSES` no notebook de formatação.

Para rodar essa estruturação inicial, execute o notebook principal de formatação que se encontra DENTRO da pasta `Dataset/`:
- **Notebook de Formatação**: `Dataset/1 - Format.ipynb`

> [!TIP]
> **E se eu quiser usar outro dataset?**
> A ideia principal é que o pipeline de treinamento em diante leia apenas as pastas `Dataset/images/` e `Dataset/masks/`. 
> Basta você adicionar o seu dataset na pasta, e adaptar o `1 - Format.ipynb` para iterar sobre ele, tendo como único objetivo salvar suas imagens na pasta `images/` e suas máscaras na pasta `masks/` mantendo a relação dos nomes. O resto do pipeline funcionará perfeitamente.

### Estrutura dos Dados (Pós-formatação)
Após a execução do notebook, os dados perdem a separação inicial de classes e são organizados de forma sequencial (de `1.png` a `n.png`). As pastas de saída são:
- `Dataset/images/`: Imagens de ultrassom originais.
- `Dataset/masks/`: Suas respectivas máscaras (labels) combinadas, contendo o exato mesmo nome numérico.

Com a configuração padrão (BUSI sem a classe "normal"), o resultado são **647 pares** imagem/máscara. Imagens sem máscara correspondente são ignoradas, garantindo que os dois diretórios fiquem sempre alinhados.

> [!WARNING]
> As pastas `images/` e `masks/` são **recriadas do zero** a cada execução do `1 - Format.ipynb`. Isso evita que sobras de uma formatação anterior (por exemplo, imagens "normal" de uma execução sem exclusão) contaminem silenciosamente o treinamento.

*(Nota: as divisões de treino, validação e teste são geradas automaticamente pela validação cruzada durante o treinamento).*

## 4. Pipeline de Treinamento

Toda a lógica de modelagem, arquitetura e treinamento está consolidada em:
- **Notebook de Treinamento**: `2 - Model.ipynb`

### Principais Funcionalidades do Pipeline:
- **Validação Cruzada (K-Fold)**: O dataset inteiro é dividido em `K_CV` folds e o treinamento é repetido K vezes, cada uma com um fold diferente reservado para teste. O resultado final é a **média ± desvio padrão entre os folds**, e não o número de uma única divisão sortuda.
- **Reprodutibilidade**: Seeds fixas (PyTorch, NumPy, CUDA) garantem resultados reproduzíveis entre execuções.
- **Data Augmentation**: Flips horizontais/verticais, rotação e translação aplicados de forma consistente entre imagem e máscara durante o treino.
- **Múltiplas Métricas**: IoU, Dice (F1), Precision e Recall são computados para treino, validação e teste.
- **Múltiplas Funções de Perda**: Assim como a rede, a loss é escolhida por uma única variável global (`LOSS`), com despacho por classe (factory). Estão disponíveis `bce`, `dice`, `jaccard`, `focal`, `tversky`, `lovasz` e `mcc` — e qualquer soma delas usando `+` (o padrão é `'bce+dice'`).
- **LR Scheduler**: `ReduceLROnPlateau` reduz a taxa de aprendizado automaticamente quando a loss de validação estagna.
- **Best Model Checkpoint**: Em cada fold, o modelo com melhor IoU de validação é salvo automaticamente e restaurado ao final do treino daquele fold.
- **Múltiplas Redes Disponíveis**: A seleção da arquitetura (entre **UNet, UNet++, SegResNet, ResUnet, VNet**) é feita alterando uma única variável global (`NETWORK`), suportada por uma classe de despacho (factory).
- **Configuração à Prova de Erro**: Um valor inválido em `NETWORK` ou `LOSS` interrompe a execução na hora com uma mensagem listando as opções válidas, em vez de quebrar lá na frente.
- **Visualização Clara**: O pipeline gera exemplos das imagens brutas, de suas máscaras isoladas e da máscara sobreposta à imagem de entrada. Na avaliação, exibe as 4 melhores e 4 piores predições.
- **Comparação Visual do Erro**: Em toda predição, o *ground truth* é pintado de **azul** e a predição do modelo de **vermelho** por cima (com legenda). Assim as divergências ficam explícitas: azul exposto = região da lesão que o modelo perdeu (falso negativo), vermelho fora do azul = região inventada pelo modelo (falso positivo), e roxo = acerto.
- **Variáveis Globais Ajustáveis**: Todas as configurações vitais (`EPOCHS`, `LR`, `BATCH_SIZE`, `K_CV`, `SEED`, etc.) residem no começo do código para sintonia fina rápida.
- **Acompanhamento (TQDM)**: O loop de treinamento apresenta barras de progresso informativas em cada época indicando as perdas e o avanço.
- **GPU/CPU Automático**: O pipeline tenta primeiro a GPU (CUDA). Se a máquina não tiver GPU disponível, ele cai automaticamente para a CPU — o treinamento roda igual, apenas bem mais lento.

### Como a Validação Cruzada Funciona Aqui
1. O dataset é embaralhado (com `SEED` fixa) e cortado em `K_CV` folds de tamanho parecido.
2. Em cada rodada, **um** fold é reservado como teste e o restante vai para o treino. Desse restante, `VAL_SIZE` é separado como validação.
3. A validação (nunca o fold de teste) é quem guia o `ReduceLROnPlateau` e a escolha do melhor checkpoint — por isso não há vazamento de informação para a métrica final.
4. Ao final das K rodadas, **toda imagem do dataset foi predita exatamente uma vez** por um modelo que nunca a viu (predições *out-of-fold*).

> [!IMPORTANT]
> Validação cruzada custa `K_CV` treinamentos completos. Com o padrão (`K_CV = 5`, `EPOCHS = 60`, UNet em 256×256) são cerca de **1 hora em uma GPU modesta** — e várias horas se rodar na CPU. Para um teste rápido, baixe `K_CV` para 2 e `EPOCHS` para 5.

### Funções de Perda Disponíveis (`LOSS`)
| Valor | O que faz | Quando usar |
|---|---|---|
| `bce` | Entropia cruzada binária pixel a pixel | Base estável, mas sofre com desbalanceamento |
| `dice` | Otimiza a sobreposição (Dice) | Lesões pequenas em relação à imagem |
| `jaccard` | Otimiza o IoU diretamente | Igual à Dice, penalizando mais o erro |
| `focal` | BCE com peso menor nos pixels fáceis | Quando o erro se concentra nas bordas |
| `tversky` | Dice com pesos separados para FP e FN (`alpha=0.3, beta=0.7`) | Quando perder lesão é pior que marcar demais (sobe o recall) |
| `lovasz` | Relaxação convexa do IoU | Ajuste fino no final do treino |
| `mcc` | Coeficiente de correlação de Matthews | Equilíbrio entre as quatro células da matriz de confusão |

Qualquer combinação é feita somando com `+`, sem limite de termos: `'bce+dice'` (padrão), `'focal+tversky'`, `'bce+dice+focal'`.

### Resolução das Imagens (`IMAGE_SIZE`)
- `IMAGE_SIZE = (256, 256)` (padrão): todas as imagens e máscaras são redimensionadas para essa resolução, permitindo treinar em lotes (`BATCH_SIZE`).
- `IMAGE_SIZE = None`: cada imagem é usada na **resolução original do dataset**, sem nenhum redimensionamento. Como as redes exigem dimensões múltiplas de 32, aplica-se apenas um preenchimento (borda preta) à direita e embaixo — os pixels originais permanecem intactos. Nesse modo as imagens têm tamanhos diferentes entre si, então o batch é forçado para 1 automaticamente e o treino fica mais lento.

### Saídas Geradas
Cada execução completa cria uma pasta numerada em `Models/`:
- `Models/model_N/model.pt`: pesos do fold com melhor IoU (o número do fold fica registrado em `best_fold`).
- `Models/model_N/info.json`: configuração da execução (rede, `K_CV`, épocas, LR, batch, resolução), a média e o desvio padrão de cada métrica entre os folds, e o detalhamento fold a fold.
- `Models/model_N/history.png`: as curvas de treino e validação lado a lado — Loss e IoU como média ± desvio entre os folds, mais o Val IoU de cada fold individualmente, para conferir a convergência e identificar um fold destoante.
- `Models/model_N/predictions/`: overlay ground truth (azul) × predição (vermelho) de **todas** as imagens do dataset, com o fold de origem e o IoU no próprio nome do arquivo.

> [!NOTE]
> Uma execução ocupa cerca de 120 MB em disco (os pesos do modelo respondem por quase tudo). A pasta `Models/` está no `.gitignore`.
