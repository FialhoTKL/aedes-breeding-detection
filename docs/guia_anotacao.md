# Guia de anotação

Critérios para anotar os tiles no LabelImg. O objetivo é marcar **potenciais criadouros** do
*Aedes aegypti*, ou seja, objetos expostos que podem acumular água. A anotação não afirma que há
água ou larvas.

Todos os tiles têm 1024×1024 px a **5 cm/px**, então um tile cobre 51,2 m × 51,2 m. Tamanhos
típicos nessa escala:

| Objeto | Tamanho real | Tamanho no tile |
|---|---|---|
| Pneu de carro | 0,55–0,70 m | 11–14 px |
| Tambor de 200 L | ~0,6 m | ~12 px |
| Caixa d'água de 1.000 L | ~1,1–1,5 m | 22–30 px |
| Piscina residencial | 3–10 m | 60–200 px |

## Classes

A ordem é fixa: o ID vem de `data/classes.txt`. No LabelImg aparecem os nomes em inglês.

### 0 `pool`: piscina

**Anotar**
- Piscinas com água, de qualquer cor (azul, verde, turva).
- Piscinas vazias ou com pouca água: a água da chuva acumula no fundo.
- Piscinas cobertas por capa ou lona, desde que o formato da piscina seja reconhecível. Uma lona
  sobre a piscina continua sendo `pool`, não `tarp`.
- Piscinas de plástico ou montáveis, quando estiverem montadas.

**Não anotar**
- Espelhos d'água ornamentais muito pequenos (< 1 m), fontes e lagos naturais.
- Piscinas sob cobertura fixa (telhado), quando não forem visíveis.

**Caixa:** a borda externa da piscina, incluindo a borda de acabamento. A calçada ao redor fica de
fora.

### 1 `tire`: pneu

**Anotar**
- Pneus soltos, deitados ou em pé, inteiros ou cortados (vasos, por exemplo).
- Pilhas de pneus: uma caixa por pneu quando os pneus forem distinguíveis. Quando não forem,
  como em pilhas grandes de borracharia, use uma caixa para a pilha inteira e registre o tile na
  planilha de dúvidas.

**Não anotar**
- Pneus montados em veículos.
- Objetos escuros e circulares sem o furo central visível, quando houver dúvida.

**Caixa:** o contorno externo do pneu.

### 2 `water_tank`: caixa d'água ou tambor aberto

**Anotar**
- Caixas d'água expostas (no chão, sobre laje ou em torre), **com ou sem tampa**. Na resolução de
  5 cm, nem sempre é possível ver se a tampa está bem fechada, e uma tampa mal encaixada já permite
  o acúmulo.
- Tambores, bombonas e barris abertos ou cuja tampa não seja visível.
- Tanques e cisternas abertos de pequeno porte.

**Não anotar**
- Caixas d'água dentro de casas de máquinas ou sob telhado, quando não estiverem visíveis.
- Aquecedores solares de reservatório (o cilindro horizontal acima das placas): são fechados.
- Tambores visivelmente fechados com tampa rosqueada (tampa pequena central), quando houver
  certeza.

**Caixa:** o contorno da caixa ou do tambor visto de cima.

### 3 `tarp`: lona

**Anotar**
- Lonas e plásticos soltos sobre o chão, sobre entulho, materiais ou veículos parados, com dobras
  ou depressões que possam reter água.
- Lonas usadas como cobertura improvisada de telhado ou de puxadinho.

**Não anotar**
- Lonas sobre piscinas (anotar como `pool`).
- Toldos esticados de estrutura fixa, tendas de evento e coberturas de policarbonato.
- Sacos de lixo (anotar como `trash`).

**Caixa:** a área visível da lona.

### 4 `trash`: lixo e recipientes descartados

Classe incluída durante o `batch_01`. Critério provisório, a confirmar.

**Anotar**
- Acúmulos de lixo, sucata ou entulho misturado com recipientes (baldes, garrafas, latas, vasos,
  embalagens) que possam reter água.
- Sacos de lixo e recipientes descartados soltos em quintais, terrenos baldios e calçadas.

**Não anotar**
- Entulho só de material de construção (areia, tijolo, telha empilhada) sem recipientes visíveis.
- Lixeiras e contêineres de coleta fechados.
- Pneus, lonas e tambores, que têm classe própria, mesmo quando estão no meio do lixo.

**Caixa:** o contorno do acúmulo. Quando os montes estiverem separados, use uma caixa para cada monte.

## Regras gerais

- **Caixa justa:** a caixa encosta no objeto visível, sem margem extra.
- **Objeto parcial na borda do tile:** anotar se pelo menos ~30% do objeto aparecer. Como os tiles
  têm 20% de sobreposição, o tile vizinho mostra o objeto inteiro.
- **Objeto parcialmente encoberto** (árvore, telhado): anotar a parte visível se a classe for
  reconhecível.
- **Dúvida:** se você tiver menos de ~50% de certeza da classe, não anote. Registre o nome do tile
  em `data/annotation_doubts.csv` (colunas `tile,comentario`) para revisão conjunta.
- **Tiles sem nenhum objeto:** salve mesmo assim (Ctrl+S). O LabelImg grava um `.txt` vazio, que
  marca o tile como **negativo revisado**. Um tile sem `.txt` conta como **não revisado**.
- **Privacidade (LGPD):** se aparecerem pessoas ou placas legíveis, registre o tile em
  `data/annotation_doubts.csv` com o comentário `lgpd`. Esses tiles são verificados antes da
  publicação.

## Fluxo de trabalho no LabelImg

1. Gerar um lote de tiles (`python -m aedes.annotations sample --name <lote>`). O lote fica em
   `data/tiles/batches/<lote>/images` e os rótulos em `data/tiles/batches/<lote>/labels`.
2. Abrir o LabelImg com o comando impresso pelo `annotations sample`, que já passa a lista de
   classes e a pasta de rótulos.
3. Conferir se o formato no botão lateral está em **YOLO** (não PascalVOC).
4. Ativar **View → Auto Save mode** para salvar ao trocar de imagem.
5. Atalhos: `W` cria caixa, `D` vai para a próxima imagem, `A` volta para a anterior, `Ctrl+S`
   salva e `Del` apaga a caixa selecionada.
6. Ao terminar, rodar `annotations collect` para validar os rótulos e copiá-los para
   `data/tiles/labels/`.

Nunca edite `data/tiles/batches/<lote>/labels/classes.txt` nem mude a ordem das classes no
LabelImg, porque os IDs dependem dessa ordem.
