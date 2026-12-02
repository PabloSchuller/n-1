# Atendimentos parecidos com KNN

Trabalho individual de Aprendizado de Máquina (N1, N2 ou substitutiva, entrega em 7 de dezembro de 2026).

Quando chega a mensagem de um cliente, o **KNN (k vizinhos mais próximos)** encontra as mensagens mais parecidas que
já foram atendidas. Com esses vizinhos ele:

1. **sugere uma resposta** ao atendente, mostrando como os casos parecidos foram respondidos;
2. **prevê a intenção** do contato (27 intenções, por exemplo `get_invoice`, `track_order`, `get_refund`) pelo voto dos
   vizinhos.

A entrega é o notebook [`tickets_similares_knn.ipynb`](tickets_similares_knn.ipynb). Ele reúne a explicação do
algoritmo (com um exemplo calculado à mão e conferido com o scikit-learn), o código, os resultados, as considerações
finais e as referências.

## Resultado

| Modelo | Acurácia | F1 macro |
|---|---|---|
| Sempre a intenção mais frequente | 4,1% | 0,3% |
| Intenção sorteada na proporção do treino | 3,5% | 3,4% |
| **KNN: TF-IDF, cosseno, k = 9, voto ponderado pela distância** | **98,6%** | **98,5%** |

- *k* e o tipo de voto foram escolhidos por validação cruzada estratificada de 5 partes, só no treino. O teste
  (20%, 4.927 mensagens) foi usado uma vez.
- Um **limiar de similaridade de 0,68** faz o modelo não sugerir nada quando não há atendimento parecido. Ele mantém
  95% das mensagens do teste e bloqueia 80% de um conjunto de mensagens fora do escopo.
- O dataset é sintético e em inglês, então o resultado é otimista. O notebook mostra os limites na prática: sinônimos
  derrubam a similaridade, e a negação ("I do NOT want to cancel") gera um erro confiante.

## Dados

*Bitext Customer Support LLM Chatbot Training Dataset* (Bitext, 2023), licença CDLA-Sharing-1.0:
<https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset>.
Não faz parte do `sklearn.datasets`. O notebook baixa o CSV (19 MB) para `data/` na primeira execução; a pasta não
é versionada.

## Como executar

Requer Python 3.12.

```bash
python3.12 -m venv .venv          # ou: uv venv --python 3.12 .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/jupyter notebook tickets_similares_knn.ipynb
```

Para reexecutar tudo sem abrir o navegador (cerca de 1 minuto, a maior parte na validação cruzada):

```bash
.venv/bin/jupyter nbconvert --to notebook --execute --inplace tickets_similares_knn.ipynb
```

## Uso fora do Python

A seção 11 do notebook exporta o modelo para [`modelo/similar_tickets_knn.json`](modelo/similar_tickets_knn.json)
(2 MB). O arquivo traz o vocabulário com o idf de cada palavra, os parâmetros (*k*, voto, limiar) e uma base de 100
exemplos por intenção, com a resposta de cada um. Com essa base menor a acurácia no teste é 95,0%.

[`ts/similar-tickets.ts`](ts/similar-tickets.ts) refaz a busca em TypeScript, sem dependências:

```ts
import { SimilarTicketFinder } from "./ts/similar-tickets.ts";

const finder = new SimilarTicketFinder(model);
const suggestion = finder.suggest("I need to download my invoice");
// { intent: "get_invoice", probability: 1, neighbors: [{ text, intent, response, similarity }, …] }

finder.suggest("what is the weather like tomorrow"); // null: nada parecido na base, não sugerir
```

O teste confere que o TypeScript chega às mesmas similaridades, aos mesmos vizinhos e à mesma intenção que o
scikit-learn em 1.000 mensagens (975 do teste e 25 fora do escopo). Em 16 delas há empate na posição *k*: mensagens
sem nenhuma palavra conhecida, ou exemplos da base que só diferem na pontuação. Nesses casos a escolha do vizinho é
arbitrária também no scikit-learn, e o teste compara só as similaridades. Requer Node.js 23.6 ou mais recente, que
executa TypeScript direto:

```bash
npm test
```

Para levar isso a um serviço de tickets de suporte, veja o [`HANDOFF.md`](HANDOFF.md).

## Estrutura

```
tickets_similares_knn.ipynb          entrega: texto, código e resultados
modelo/similar_tickets_knn.json      modelo exportado (gerado pelo notebook)
modelo/parity_samples.json           vizinhos e previsões do scikit-learn para o teste de paridade
ts/similar-tickets.ts                busca de atendimentos parecidos em TypeScript
ts/similar-tickets.test.ts           teste de paridade com o scikit-learn
HANDOFF.md                           como reaproveitar num serviço de tickets de suporte
```
