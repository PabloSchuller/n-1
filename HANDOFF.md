# Handoff: atendimentos parecidos num serviço de tickets de suporte

Este documento explica como levar o KNN deste trabalho para um serviço de atendimento ao cliente baseado em tickets:
o cliente abre um contato (chat, WhatsApp, e-mail), um atendente responde e encerra o ticket com um assunto. O
trabalho acadêmico usa um dataset público em inglês; nada aqui foi testado com dados reais. Os nomes de tabelas e
campos são um modelo genérico, para adaptar ao sistema de destino.

## Em uma frase

Ao abrir um ticket, mostrar ao atendente **os 5 atendimentos já encerrados mais parecidos**, com o assunto e a
resposta de cada um. Sugerir também o assunto do ticket por votação. Quando nada for parecido o suficiente, não
sugerir nada.

## O que já está pronto para reaproveitar

| Peça | Onde | Estado |
|---|---|---|
| Algoritmo e escolha de parâmetros | `tickets_similares_knn.ipynb`, seções 5 e 8 | Validado no dataset público |
| Busca em TypeScript, sem dependências | `ts/similar-tickets.ts` | Paridade com o scikit-learn em 1.000 mensagens |
| Formato do modelo exportado | `modelo/similar_tickets_knn.json` | Serve de contrato; o conteúdo é de demonstração |
| Método para calibrar o limiar | Notebook, seção 8 | Precisa ser refeito com dados reais |

O que **não** se reaproveita: o modelo exportado. O vocabulário e a base são em inglês e de outro domínio. É preciso
montar a base com tickets reais.

## Por que KNN aqui

- **Complementa a triagem automática.** Um classificador (regras, Naive Bayes ou um modelo de linguagem) dá só um
  rótulo. O KNN mostra ao atendente **casos reais parecidos e como foram resolvidos**.
- **É explicável:** cada sugestão vem com os tickets que a justificam.
- **Não há treino:** ticket encerrado vira exemplo novo assim que entra na base.
- **É barato:** com 2.700 exemplos, a busca em TypeScript leva menos de 1 ms por mensagem, sem chamada externa.

## Dados de origem

Um serviço de tickets costuma ter, com estes ou outros nomes:

| Necessidade | Campo genérico | Observação |
|---|---|---|
| Separar por cliente do serviço (multiempresa) | `tickets.tenant_id` | **Obrigatório** em sistemas multiempresa: uma base por empresa. Nunca sugerir ticket de outra empresa. |
| Só tickets resolvidos | `tickets.status = 'closed'` | |
| Texto do cliente | `ticket_messages.body` onde `author_role = 'customer'`, ordenado por `sent_at` | Ignorar áudio, imagem e figurinhas, ou usar a transcrição se existir |
| Rótulo (assunto) | `tickets.subject_id`, escolhido ao encerrar | Alternativa mais grossa: `tickets.department` |
| "Como foi resolvido" | `tickets.resolution_note`, ou a primeira mensagem com `author_role = 'agent'` | Verificar com que frequência a nota é preenchida |
| Respostas prontas (opcional) | `canned_responses` | Além do ticket parecido, sugerir a resposta pronta mais usada pelos vizinhos |

Esboço da extração:

```sql
SELECT t.id, t.tenant_id, t.department, t.subject_id, t.resolution_note,
       STRING_AGG(m.body, ' ' ORDER BY m.sent_at) AS customer_text
FROM tickets t
JOIN ticket_messages m ON m.ticket_id = t.id
WHERE t.tenant_id = :tenant AND t.status = 'closed'
  AND m.author_role = 'customer' AND m.type = 'text'
GROUP BY t.id;
```

(No MySQL, `GROUP_CONCAT(m.body ORDER BY m.sent_at SEPARATOR ' ')` no lugar de `STRING_AGG`.)

Recomendação: usar só as **primeiras 1 a 3 mensagens** do cliente. É o que o atendente tem em mãos quando abre o
ticket, e conversas longas misturam assuntos.

## LGPD e anonimização

Mensagens de atendimento têm telefone, CPF/CNPJ, e-mail, endereço, valores e números de documento. Antes de entrar
na base, trocar esses dados por marcadores, como o Bitext faz com `{{Order Number}}`:

- `{{cpf}}`, `{{cnpj}}`, `{{telefone}}`, `{{email}}`, `{{valor}}`, `{{numero_pedido}}`, `{{data}}`

Isso protege os dados e melhora o modelo: "pedido 1234 atrasado" e "pedido 9876 atrasado" ficam iguais. O modelo
exportado contém texto de clientes, então deve ser tratado como dado pessoal: guardado com o mesmo controle de acesso
dos tickets e sem sair do ambiente da empresa.

## Adaptações para português

- **Acentos:** clientes escrevem "nao" e "não". Use `TfidfVectorizer(strip_accents="unicode")` e, no TypeScript, faça
  `text.normalize("NFD").replace(/\p{M}/gu, "")` antes de tokenizar. O teste de paridade precisa cobrir isso.
- **Erros de digitação e abreviações** ("vc", "pfv", "obg") são comuns em chat. N-gramas de caracteres
  (`analyzer="char_wb", ngram_range=(3, 5)`) resolvem boa parte. Num teste rápido no dataset público, fora do
  notebook, eles deram 98,8% contra 98,4% das palavras (k = 15). O tokenizador em TypeScript teria que gerar os mesmos
  n-gramas.
- **Mensagens muito curtas** ("oi", "bom dia", "?") não trazem informação. O limiar já deixa o modelo quieto nesses
  casos; vale também ignorar mensagens com menos de 3 palavras.

## Arquitetura sugerida

1. **Job de construção da base** (agendado, por exemplo toda noite): para cada empresa, extrai os tickets encerrados,
   anonimiza, monta o vocabulário e o idf e grava o JSON no formato de `modelo/similar_tickets_knn.json`. O TF-IDF
   pode ser calculado em TypeScript (o idf é `ln((1 + n) / (1 + df)) + 1`) ou num script Python separado.
2. **Serviço de busca:** carrega o JSON da empresa (com cache em memória), usa o `SimilarTicketFinder` deste
   repositório e devolve os vizinhos.
3. **Endpoint** `GET /tickets/{id}/similar`, consumido por um painel "Atendimentos parecidos" na tela do ticket, com o
   assunto sugerido e o botão "usar esta resposta".
4. **Assunto sugerido:** pré-preencher o assunto ao encerrar o ticket. O atendente só confirma.

Tamanho esperado: o JSON cresce com o número de exemplos e o tamanho das respostas. Com dezenas de milhares de
tickets, podar a base por assunto, como na seção 10 do notebook, antes de passar de alguns MB.

## Fase 2: embeddings no lugar do TF-IDF

A principal limitação observada é que o TF-IDF não entende sinônimos ("reembolso" × "dinheiro de volta"). A troca
natural é usar *embeddings* de um modelo de linguagem.

É **o mesmo algoritmo**: KNN com distância do cosseno, trocando o vetor TF-IDF pelo embedding da mensagem. Num banco
com busca vetorial (por exemplo Postgres com pgvector), a busca vira `ORDER BY embedding <=> :vetor LIMIT k`, e um
índice de vizinhos aproximados (HNSW) resolve o custo quando a base crescer. O voto ponderado e o limiar do notebook
continuam valendo; o limiar precisa ser recalibrado, porque similaridades de embeddings têm outra escala. O custo
passa a ser uma chamada de embedding por ticket.

## Como validar antes de ligar

1. **Avaliação offline**, com o mesmo método do notebook, por empresa: separar os tickets encerrados por data (treino
   nos mais antigos, teste nos mais recentes), medir acurácia e F1 macro do assunto previsto e comparar com o
   baseline "assunto mais frequente".
2. **Calibrar o limiar** com a curva cobertura × acurácia da seção 8, nos dados reais.
3. **Rodar em modo sombra:** calcular as sugestões e gravar, sem mostrar ao atendente. Comparar com o assunto que o
   atendente escolheu.
4. **Medir na operação:** taxa de aceite da resposta sugerida e tempo até a primeira resposta, com e sem a sugestão.

## Riscos

- **Vazamento entre empresas:** em sistemas multiempresa, a base deve ser separada, com teste automatizado garantindo
  isso.
- **Negação e ironia:** o modelo sugere "cancelamento" para "não quero cancelar". A sugestão vai para o atendente
  revisar, nunca direto para o cliente.
- **Rótulos ruins:** se os atendentes escolhem qualquer assunto ao encerrar, o voto herda o erro. Medir a qualidade dos
  rótulos antes (passo 1 acima).
- **Base desatualizada:** assuntos e respostas mudam. Reconstruir a base com frequência e descartar tickets antigos.

## Checklist

- [ ] Mapear as tabelas e os campos reais para o modelo genérico acima
- [ ] Medir quantos tickets encerrados têm assunto e nota de resolução preenchidos
- [ ] Implementar a anonimização, com testes
- [ ] Avaliação offline com dados reais
- [ ] Adaptar o tokenizador para acentos e incluir no teste de paridade
- [ ] Job de construção da base
- [ ] Serviço de busca e endpoint
- [ ] Painel na tela do ticket, atrás de feature flag
- [ ] Modo sombra, depois liberação gradual
- [ ] Avaliar a fase 2 (embeddings)
