# Brasa

> **Resumo (pt-BR).** Brasa é um pequeno modelo de linguagem no estilo GPT, escrito e treinado do zero em
> PyTorch: o transformer, o tokenizador BPE, o laço de treino, o buscador (lexical e aprendido), a
> decodificação restrita à base de conhecimento e o motor de inferência que roda no navegador (JavaScript +
> WebAssembly SIMD) foram escritos à mão, sem pesos pré-treinados e sem bibliotecas de modelos. **Há uma
> exceção, só durante o treino:** o modelo publicado aprendeu o ranking dos fatos também com um professor,
> o codificador público `intfloat/multilingual-e5-base`, ajustado nos pares pergunta-fato do próprio
> treino (destilação). O professor só fornece notas enquanto o Brasa treina; ele não é distribuído, nem o
> modelo nem o navegador o usam, seus pesos não são copiados para o Brasa e os pesos do Brasa partem de
> valores aleatórios. O Brasa responde, em português ou inglês, perguntas sobre uma pessoa a partir de uma
> base de conhecimento curada de 532 fatos, e é pequeno o bastante (4 a 12 milhões de parâmetros, 4 a
> 12 MB) para rodar inteiro no navegador do visitante, com as probabilidades, a atenção e os tokens à
> mostra. Não é um assistente geral: fora da base de conhecimento ele deve dizer que não sabe. Este
> repositório contém o código, os testes, um corpus de ensaio **fictício**, o protocolo de avaliação e os
> resultados medidos no corpus real, com o caderno de laboratório de todos os experimentos
> (`docs/research-log.md`). Os números são modestos e estão ditos como são: em perguntas escritas de
> propósito com palavras diferentes das do treino, o modelo acerta exatamente o fato pedido cerca de 7
> vezes em 10 (71,8% na divisão de teste e 73,9% na fatia final, lida uma única vez) e fala do assunto certo em mais de 9 de cada 10 (tabela em
> [Results](#results-on-the-real-corpus)).

Brasa ("ember" in Portuguese) is a small GPT-style language model written and trained from scratch, plus
everything around it that is usually borrowed from a library:

| Piece | Where | Written from scratch |
| --- | --- | --- |
| Decoder-only transformer | `src/brasa/model.py` | RMSNorm, rotary positions, SwiGLU, KV cache, sampling |
| Byte-level BPE tokenizer | `src/brasa/tokenizer.py` | training, encoding, token boundaries |
| Lexical retriever (BM25) | `src/brasa/retrieval.py` | index builder and search, three weighted fields |
| Learned retriever | `src/brasa/encoder.py`, `train.py --retrieval-weight` | the same network read as an encoder, contrastive loss, int8 fact vectors |
| Constrained decoding | `src/brasa/constrain.py` | token trie of the allowed answers, greedy and beam search, the retriever as a prior |
| Data builder and training loop | `src/brasa/data.py`, `train.py` | open-book / closed-book examples, kind-weighted sampling, AdamW loop, resume |
| Language-model pretraining | `src/brasa/pretrain.py`, `scripts/fetch_wiki.py` | next-token prediction on a pinned slice of Wikipedia (from random weights; 480 MB of text per language for the released model) |
| Distillation of the ranking (training time only) | `src/brasa/distill.py`, `encoder.py`, `scripts/teacher.py` | the KL loss over the gold fact and the teacher's top 8 facts, the four-fold cross-fitting and the soft-target format are ours; **the teacher model is not**: it is the public `intfloat/multilingual-e5-base`, which the script fine-tunes, and it is used while training and never shipped |
| Evaluation | `src/brasa/evaluate.py` | eight decoding modes, strict and visitor metrics |
| Export | `src/brasa/export.py` | single-file binary format, int8 quantisation |
| Browser inference engine | `web/engine/`, `web/wasm/` | JavaScript engine, 1.5 kB WebAssembly SIMD kernel, Web Worker |

Runtime dependencies: `torch` and `numpy` for Python, nothing for JavaScript. The model and the engine load
no outside weights and call no outside library. One outside model is used **during training only**, the
distillation teacher (see [Training](#training)); it is not a dependency of the project (`scripts/teacher.py`
imports `sentence-transformers` inside its functions and is run with `uv run --with`), and the exported file
does not contain it or need it.

## What it is, and what it is not

Brasa answers questions about one person from a knowledge base of a few hundred short facts, in
Portuguese or English. A question is matched against the facts by a small retriever (BM25 plus the
model's own ranking), the best facts are put in front of the question, and the model answers token by
token, by default choosing among the curated sentences it was shown instead of writing freely. All of
it runs in the visitor's browser: there is no server and no API call, and the page can show what the
model is doing (token probabilities, attention, residual stream) because the engine exposes it.

It is **not** a general assistant and it is not competitive with one. It has 4 to 12 million parameters
and a 384-token context. It does not reason, calculate, remember earlier turns or follow instructions.
It knows nothing outside its knowledge base and is trained to refuse instead of guessing; that refusal
is a learned behaviour and it fails sometimes (see [Results](#results-on-the-real-corpus)).
The point of the project is the engineering: every layer between raw text and tokens appearing in a
browser is in this repository, small enough to read and tested against a reference.

**From scratch, with one disclosed exception.** Brasa's weights start random and are pretrained and trained
by this repository, and nothing outside it is loaded into the model or needed to run it. The exception is
the learned ranking of the released model: during training it was also taught by a **teacher**, the public
multilingual encoder `intfloat/multilingual-e5-base` (278M parameters), fine-tuned by `scripts/teacher.py`
on the training questions of this project. Its scores over the facts were used as soft targets while
Brasa trained (distillation, see [Training](#training)) and for nothing else. It is not shipped, its
weights are not copied into Brasa, and what Brasa took from it is only that ranking signal. The model card
of the release states this too. The same public encoder, without fine-tuning, is also used as a filter on
the training paraphrases (`scripts/check_extra.py`), where it only flags questions to drop.

## Status

| | |
| --- | --- |
| Code, tests, export, browser engine | done; `uv run pytest` collects 274 tests (277 with `safetensors` installed, which `tests/test_publish_hf.py` needs) and `npm test` in `web/` has 78 engine tests |
| End-to-end rehearsal on a fictional corpus | done; `scripts/smoke.sh`, numbers below (`data/rehearsal` is an invented persona used for tests and the rehearsal) |
| Real knowledge base and questions | done: 532 facts in `data/yan`; `scripts/build_corpus.py --extra-dir` turns them, with the training paraphrases of `data/yan/qa-src/extra/`, into the train/val/test/final corpus `runs/data-full4` (64,061 question records; the first release used the 525 facts and 29,974 records of `runs/data-full2`) |
| Experiments on the real corpus | lab notebook in `docs/research-log.md`; summary in [Results](#results-on-the-real-corpus) |
| Release | `brasa-12m` (12,194,688 parameters; second release in this repository, after the intermediate `x2-12m-kw` that was only on Hugging Face and the site; run `x8-12m-v3-dist-10k`), weights at https://huggingface.co/Yanzino6/brasa-12m; measured numbers in [The released model](#the-released-model) |

## Published weights

The weights of the released `brasa-12m` are at https://huggingface.co/Yanzino6/brasa-12m: `model.safetensors` (float32), the int8 and
float16 files the browser engine loads (`web/`), the tokenizer, the retrieval index and the model card with
the evaluation. The folder is built from a release directory by `scripts/publish_hf.py`
(`uv run --with safetensors --with huggingface_hub python scripts/publish_hf.py`). The script reloads the
safetensors file into a fresh model and compares its logits with the checkpoint, answers two questions end
to end and runs the Python snippet below; `--forbidden FILE` aborts when any string of FILE occurs in the
folder and `--upload --yes` pushes it to the Hub (nothing else touches the network). The model card
discloses the distillation teacher (model, revision, fine-tuning, weight) in its text and in
`model-card.json` (which also holds the teacher's folds and a hash of its scores), and carries a
`knowledge-distillation` tag.

Load the published weights and answer a question with the decoding the site uses (retrieval, open-book
prompt, answers restricted to the retrieved facts and the fixed answers, the retriever's ranking as a prior).
From a checkout of this repository, save the snippet as `ask.py` and run
`uv run --with safetensors --with huggingface_hub python ask.py`; elsewhere,
`pip install "git+https://github.com/yanzino6/brasa" safetensors huggingface_hub` first.

```python
import json

from huggingface_hub import snapshot_download
from safetensors.torch import load_file

from brasa.config import GPTConfig, PromptConfig
from brasa.encoder import DenseRetriever
from brasa.model import GPT
from brasa.retrieval import Bm25Retriever
from brasa.sample import answer
from brasa.tokenizer import BPETokenizer

folder = snapshot_download("Yanzino6/brasa-12m")  # or the path of a local copy of this repository
config = json.load(open(f"{folder}/config.json"))

model = GPT(GPTConfig(**{k: v for k, v in config["model"].items() if k != "params"}))
state = load_file(f"{folder}/model.safetensors")
state["lm_head.weight"] = state["tok_emb.weight"]  # tied embeddings
model.load_state_dict(state)
model.eval()

tok = BPETokenizer.load(f"{folder}/tokenizer.json")
index = Bm25Retriever.load(f"{folder}/retrieval.json")
retriever = DenseRetriever.from_index(model, tok, index)  # BM25 fused with the model's own ranking, as on the site

# Retrieval, open-book prompt, then greedy decoding restricted to the retrieved facts and the fixed answers,
# with the retriever's ranking as a prior (the prior stored in retrieval.json): the site's decoding.
out = answer(model, tok, retriever, "Onde o Yan estuda?", PromptConfig(**config["prompt"]), constrain="retrieved")
print(out["answer"])
for hit in out["hits"]:
    print(f"  [{hit.score:.2f}] {hit.text}")
```

## Architecture

```
                         question typed by the visitor
                                      |
              +-----------------------+------------------------+
              |                                                |
   BM25 over word tokens and                          byte-level BPE
   character trigrams of the facts                    (vocabulary 4096)
   + cosine between the question and the                       |
     facts as THIS model embeds them                           |
              | top 4 facts                                    |
              +-----------------------+------------------------+
                                      v
   <|bos|><|ctx|> fact <|sep|> fact <|sep|> fact <|q|> question <|a|>         (prompt, at most 384 tokens)
                                      |
                                      v
   token embedding  (vocab x d_model, shared with the output head)
                                      |
        +-----------------------------+------------------------------+
        |  x = x + Attention(RMSNorm(x))                             |
        |        queries and keys rotated by position (RoPE),        |   x N layers
        |        causal mask, keys and values cached per layer       |
        |  x = x + SwiGLU(RMSNorm(x))                                |
        |        down( silu(gate(x)) * up(x) ),  hidden = 8/3 d      |
        +-----------------------------+------------------------------+
                                      |
                                   RMSNorm
                                      |
             logits = embedding matrix (transposed) . x      ->  next token  ->  ...  ->  <|eos|>
                                      |
        answer trie: only tokens that continue one of the retrieved facts or a fixed answer are
        allowed, and the retriever's ranking is added to their log-probabilities as a prior
```

The network is used twice per question: once as an encoder (mean of the final hidden states of
`<|bos|><|q|> question <|a|>`, to rank the facts) and once as the language model that answers.

| Preset | Layers | Width | Heads | MLP hidden | Parameters (vocabulary 4096) | Role |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `brasa-4m` | 4 | 256 | 4 | 680 | 4,188,416 | smoke runs, fastest in the browser |
| `brasa-12m` | 6 | 384 | 6 | 1024 | 12,194,688 | the main model |
| `brasa-27m` | 8 | 512 | 8 | 1368 | 27,304,448 | ablation only |

Design choices, all in `src/brasa/model.py` (about 300 lines, nothing imported from `nn.Transformer`):

- **Pre-norm residual blocks with RMSNorm.** No mean subtraction and no bias; the mean of squares is
  computed in float32 even under float16 autocast.
- **Rotary position embeddings.** Queries and keys are rotated by an angle proportional to their
  position, so attention scores depend only on the distance between tokens. There is no position table:
  the parameter count does not depend on the context length.
- **SwiGLU feed-forward** with hidden size 8/3 of the width (GELU is available for ablations).
- **No biases anywhere, tied input and output embeddings.** The tied matrix is stored once.
- **KV cache.** `forward(idx, cache=...)` takes only the new tokens; generation costs one position per
  step. The test suite checks that cached and uncached generation are identical.
- **Inspection path.** `GPT.inspect()` returns the attention of every layer and head and the residual
  norms. It is the reference the browser visualisation is tested against.

## Tokenizer

A byte-level BPE trained from scratch (`src/brasa/tokenizer.py`, no dependencies).

- Text is normalised (Unicode NFC, whitespace runs collapsed to one space), split into chunks (optional
  leading space, then letters, digits or other symbols) and each chunk is merged pair by pair in the
  order learned in training. The base alphabet is the 256 byte values, so any string encodes and decodes
  back exactly: accents, emoji and unseen scripts fall back to shorter tokens.
- Vocabulary layout: `0..255` bytes, then the merges in training order, then seven control tokens
  (`<|pad|> <|bos|> <|eos|> <|ctx|> <|sep|> <|q|> <|a|>`). The requested size is 4096; training stops
  early when no pair occurs twice, so a small corpus gives a smaller vocabulary (3200 on the rehearsal
  corpus).
- **Control tokens cannot be forged.** `encode()` never produces them from text: a visitor who types
  `<|a|>` gets the seven characters, not the token. Only the prompt builder inserts control tokens.
- `tokenize()` returns byte offsets for every token, which the site uses to draw token boundaries.
- It is trained on the facts and on the *training* questions and answers only; held-out questions never
  influence the vocabulary (tested). The released model keeps the tokenizer of its first pretraining
  (`brasa.pretrain --tokenizer`), which was trained on the knowledge base and the training questions of
  the first corpus (525 facts, 11 questions per fact and language) and on 8 MB of each Wikipedia file. The
  facts and paraphrases added later are encoded with the same merges (any string still encodes exactly);
  the length they cost in extra tokens was not measured.

`web/engine/tokenizer.js` is a port; both implementations are compared on 144 fixture cases (accents,
emoji with ZWJ sequences, decomposed Unicode, exotic whitespace, control-token look-alikes).

## Data

A data directory follows this contract (`brasa.data.load_dataset` validates it and reports every
violation):

```
kb/facts.jsonl   {"id", "topic", "subtopic", "kind", "pt", "en", "importance", "caveat"}
kb/topics.json   [{"slug", "type", "title_pt", "title_en", "aliases": [...]}]
qa/*.jsonl       {"id", "lang": "pt"|"en", "q", "a", "facts": ["fact-id", ...],
                  "kind": "single"|"multi"|"chitchat"|"oos"|"meta",
                  "split": "train"|"val"|"test"|"final", "key_spans": ["..."]}
corpus.json      optional: {"name", "fictional", "description"}, copied into runs and model cards
```

The **validation, test and final splits hold questions whose phrasings never appear in training**
(held-out paraphrases of the same facts) and out-of-scope questions never seen. The loader refuses a data
directory in which a held-out question repeats a training question, ignoring case, accents and final
punctuation. "final" is optional: a slice that is evaluated once, for the released model, and never used
to choose between experiments (`scripts/build_corpus.py` puts the 14th question of every fact there).

**Extra training paraphrases.** The original protocol gives 11 distinct training questions per fact and
language, which turned out to be the bottleneck (see [What each idea was worth](#what-each-idea-was-worth)).
`data/yan/qa-src/extra/` holds about 30 more per fact and language, written by LLM writers (one per chunk of
facts) from inputs that contained only the fact, its sibling facts and its 11 original training questions:
**a writer never saw a held-out question**. A second set of LLM reviewers rewrote about one question in
five (specificity, scope, copies of an original, subject, answer leaks, language). Multi-fact items got
24 extra questions per language and small talk 100 per category and language. `scripts/build_corpus.py
--extra-dir data/yan/qa-src/extra` adds them to the training split only and drops a question that is
equal to a held-out question, shares its first three words or at least half of its word set with a
held-out question of the same fact (or small-talk category, or multi-fact item), gives away the answer, or
repeats another one; `scripts/check_extra.py` adds a drop list of questions whose `multilingual-e5-base`
embedding is almost the same as a held-out question of the same fact, and prints counts only, never the
held-out text. For `runs/data-full4`: 33,737 extra questions kept; dropped 28 equal to a held-out
question, 395 too similar to one, 185 answer leaks, 205 on the drop list and 2 duplicates; the median
fact has 41 training paraphrases per language (11 by the original protocol and about 30 extra).

Each question/answer record becomes six training examples in two prompt formats:

```
open-book    <|bos|><|ctx|>fact<|sep|>fact<|sep|>fact<|q|>question<|a|>answer<|eos|>
closed-book  <|bos|><|q|>question<|a|>answer<|eos|>
```

- Variant 0 is the clean closed-book example, variant 1 the clean open-book example with exactly what
  the retriever returns for that question; the other four are randomised (70% open-book).
- **Open-book contexts come from the real retriever**, so the model trains on the distractors it will
  meet in the browser. Augmentations: the gold fact is forced into the context (35%), removed from it
  so that the answer has to come from the weights (15%), a random fact is swapped in (25%), the order
  is shuffled (50%).
- **Question noise** (half of the randomised variants): lower case, missing accents, missing question
  mark, one typo.
- **Out-of-scope questions** are answered with a short refusal in the language of the question; they
  also get retrieved facts in their context, so the model learns that a context does not make a
  question answerable.
- **Kind-weighted sampling.** The first extra paraphrases were single-fact questions only, so they diluted
  the multi-fact and out-of-scope records (3.1% and 7.3% of the records became 1.4% and 3.3%), and
  multi-fact answers and refusals dropped. `--kind-weights multi=2.2,oos=2.2` makes those kinds 2.2 times
  as likely to be drawn, without duplicating any data (`brasa-4m`, research log entry 23).
- **The loss covers the answer span only** by default (`--prompt-loss-weight 0`); any weight between 0
  and 1 can be given to the prompt tokens.
- Batches are length-bucketed with a token budget (24,576 positions per step by default) and are a pure
  function of `(seed, step)`, which is what makes an interrupted run resume exactly.

## Retrieval

**The lexical half.** `src/brasa/retrieval.py` is a BM25 scorer over two kinds of features of every
fact: word tokens and character trigrams. Words carry the meaning; trigrams make the match tolerant to
typos, missing accents and inflection. Every fact is indexed once per language, together with the title
and aliases of its topic and the **training questions that point to it** (document expansion: facts are
statements, questions are questions, and they share few words). Two layouts of the same file format:
`flat` concatenates the three texts into one document; `fields` (`--index fields`, the one the released
model uses) scores the fact, the topic names and the questions as three BM25 fields with their own length
normalisation and document frequencies and adds them with weights 1 / 1 / 2, so that a 40-word fact is
not drowned in the hundreds of words of its training questions. On the first corpus that was worth 11 points
of recall@4.

**The learned half.** Lexical matching stops at about 30% recall@1 on the held-out phrasings of the first
corpus (11 paraphrases per fact; the topic is right 84% of the time; the miss is among sibling facts) and
at about 50% on the second (41 paraphrases per fact). The same transformer is therefore also trained
as an encoder: `brasa.train --retrieval-weight 1` adds, at every step, a contrastive loss on its pooled
final hidden states (a batch of training questions, their gold facts, one same-topic fact each as a hard
negative; InfoNCE, temperature 0.05). One network, one download: the fact vectors are precomputed at
export time (int8, one scale, inside `retrieval.json`) and a question costs one extra forward pass of a
few dozen tokens. The two rankings are added, `bm25 / (best bm25 of the query) + weight * cosine`, with
the weight chosen on validation questions. `brasa.encoder` trains the same thing as a stand-alone dual
encoder, which is how the idea was first measured. The lexical path remains the fallback (`dense: false`
in the browser, `--retriever lexical` in the evaluation).

For the released model the same contrastive step also carries a **distillation** term: a teacher's ranking
of the facts, computed outside Brasa and read at training time, is one more target for the network's own
ranking (see [Training](#training); the teacher is not part of the shipped file). Recall@1 on the held-out
questions of the second corpus that have gold facts (validation / test, n = 1,132 each; `run.json` of the
release run): BM25 alone 52.2 / 50.3, the network alone 72.7 / 70.8, the fused ranking the site uses
74.7 / 71.7 (fusion weight 3.0, chosen on validation). The first hit of that fused ranking is the gold
fact for 79.4 / 76.6 of the single-fact questions (n = 1,020 each). For reference, the teacher alone has
recall@1 80.5 / 80.2 on the single-fact and model questions of the same splits (n = 1,064 each; the
teacher's own recall, a reference row and not a Brasa result).

The retriever is implemented twice, in Python (to build training examples and to evaluate) and in
JavaScript (`web/engine/retrieval.js`, for the browser). Parity is by construction: all logarithms and
divisions happen when the index is built, the index stores one finished weight per (feature, document),
and a search is only table lookups and float64 additions in a fixed order. The question vector is
rounded to int16 before the dot products, so the fused scores are integer sums too. Fixtures check that
both return the same facts, in the same order, with bit-identical scores (204 lexical queries, 48 fused
searches given the same question vector).

The seam for other retrievers is the `Retriever` protocol (`search(query, k, lang) -> hits`) in Python
and `RetrieverLike` in the TypeScript declarations.

## Constrained decoding

Free generation lets a model of a few million parameters write a sentence nobody curated. Here the
answer is, by default, restricted with a **token trie of the allowed sentences** (`src/brasa/constrain.py`,
`AnswerTrie` in `web/engine/retrieval.js`): at every step only the tokens that keep the output a prefix
of an allowed answer may be produced. Allowed answers are a fact, two or three facts of the same
language in a row (the format of multi-fact answers), or one of the fixed answers (greetings, the
refusal) alone. Positions with a single allowed token are not decisions: they cost no forward pass in
Python and no output head in the browser, so constrained decoding is cheaper than free decoding.

| Mode (`brasa.evaluate --modes`, `ask({ constrain })` in the browser) | The answer may be |
| --- | --- |
| `open_book`, `closed_book` (`constrain: false`) | anything: the model's free generation |
| `open_book_constrained`, `closed_book_constrained` (`'kb'`) | any curated sentence of the knowledge base |
| `open_book_retrieved` (`'retrieved'`, `prior: false`) | only the facts **in the prompt**, or a fixed answer |
| `open_book_ranked` (`'retrieved'`, the browser's default) | the same, with the retriever's ranking as a prior |
| `open_book_reranked` | the same, with the retrieved facts first re-ordered by the model's own re-ranking head (`--rerank-k`, `--rerank-weight`, `--rerank-retriever-weight`, chosen by `--tune-rerank`); needs a head, see Training |
| `first_hit` | no model: the retriever's first fact (the baseline; it can never decline) |

**The retriever as a prior.** On the real corpus the reader, left alone, is worse at choosing among the
four retrieved facts than the retriever's own order. `open_book_ranked` adds the retriever's opinion to
the model's log-probabilities: every retrieved fact gets a prior of `-weight * (1 - score / best score)`
nats (or `-weight` per rank), and a token is worth the best prior among the sentences it still leads
to. It needs no extra forward pass. The prior applies to the first sentence of an answer only, so
whether to go on with a second fact stays the model's decision; the weight is chosen on validation
questions (`brasa.evaluate --tune-prior`) and shipped inside `retrieval.json`. In the browser it is one
knob: `prior: 0` lets the model decide alone, a large value turns the answer into the first hit whenever
the model answers with a fact.

Beam search exists in Python (`--beam`) as an analysis tool; it was worth about one point and is not
ported. Free decoding stays available everywhere: the site shows both.

## Training

```sh
uv run python -m brasa.train --preset brasa-12m --data-dir data --out runs/brasa-12m --steps 30000
uv run python -m brasa.train --preset brasa-12m --data-dir data --out runs/brasa-12m --steps 30000 --resume
```

| Setting | Default |
| --- | --- |
| Optimiser | AdamW, betas (0.9, 0.95), weight decay 0.1 on the matrices only |
| Learning rate | 1e-3 (`brasa-4m`), 6e-4 (`brasa-12m`), 4e-4 (`brasa-27m`); 200 warm-up steps, cosine to 10% |
| Batch | 24,576 positions per step, length-bucketed |
| Regularisation | dropout 0.1, gradient clipping at 1.0 |
| Device | auto: `mps`, then `cuda`, then `cpu` |
| Speed switches | `--compile auto` (`torch.compile` on mps and cuda), `--amp auto` (float16 autocast on mps and cuda) |
| Checkpoints | `ckpt_last.pt` every 500 steps, at the end and on Ctrl-C; `ckpt_best.pt` at the highest validation exact match (`--select em`; the validation loss bottoms out long before the answers stop improving) |
| Log | `train_log.jsonl`: step, loss, learning rate, tokens/s; validation loss and exact match (open-book and closed-book), contrastive loss and dense recall when the network also ranks |
| Loss scaling | float16 autocast always runs with a gradient scaler: without it small gradients underflow and a plain-text run sits at chance (research log, entry 9) |

Optional levers, all measured on the real corpus (see [Results](#results-on-the-real-corpus)):
`--index fields`, `--retrieval-weight` (the network also ranks the facts), `--init-from <pretrain run>`
(start from a language model pretrained by `brasa.pretrain`), `--contexts-from <run>` (training contexts
ranked by a fused retriever instead of BM25 alone), `--context-folds`, `--counterfactual-prob`,
`--word-dropout-prob`, `--label-smoothing`, `--importance-power`, `--kind-weights` (e.g. `multi=2.2,oos=2.2`:
sample a kind more often without duplicating data), `--oracle-prob`, `--drop-gold-prob`,
`--shuffle-prob`, `--random-distractor-prob`, and the `--distill-*` flags described below.

Re-ranking head flags (off by default, nothing changes without them): `brasa.train --rerank-weight W`
(joint loss; also `--rerank-batch`, `--rerank-k`, `--rerank-negatives`, `--rerank-folds`, `--no-rerank-null`,
`--rerank-pooling`, `--rerank-teacher DIR`) or `python -m brasa.rerank --probe RUN` (head only, frozen
network); then `brasa.evaluate --tune-rerank` (validation only, writes `decoding.rerank` to `run.json`) and
`--modes open_book_reranked`; `brasa.export` ships the head in `retrieval.json` unless `--no-rerank`.
`scripts/release.sh` does the tuning and the extra rows when `run.json` has a head; `RERANK=off` skips them.
The released model has no head: it did not help (see [What did not help](#what-did-not-help)).

**Distillation of the ranking (training time only; the one part that is not from scratch).**
`scripts/teacher.py train` fine-tunes the public `intfloat/multilingual-e5-base` (278M parameters, Hub
revision `d1287505`) for 2 epochs on the (question, fact) pairs of the **training split only** (about
44.7k pairs per fold; a multi-fact question gives one pair per gold fact), and `scripts/teacher.py score`
scores every training question against every fact. The teacher is **cross-fitted in 4 folds**: the training
questions are split into folds, four teachers are trained on three folds each, and a question is scored
only by the teacher that never saw it, so that the soft targets are not the near one-hot answer of a model
that memorised the pair (mean probability on the gold fact at temperature 0.05: 0.71, against about 1.0
without cross-fitting). `brasa.train --distill-from runs/teacher-full4 --distill-weight 1.0 --distill-k 8
--distill-teacher-temp 0.05` then adds, in the contrastive step, the KL divergence from the teacher's
softmax to the network's own over the gold fact and the question's teacher top 8 facts, which also join the
batch as extra negatives. The loss, the folds and the file format are in `src/brasa/distill.py`,
`src/brasa/encoder.py` and `scripts/teacher.py`. The teacher is used while training and nowhere else: it is
not shipped, its weights are not copied into Brasa, the export and the browser engine never see it, and
Brasa's own weights start random and are pretrained here. Its own recall@1 / recall@4 on the held-out
validation and test questions (single-fact and model questions, n = 1,064 each) is a reference row for the
model card, never a training signal: 80.5 / 98.0 on validation and 80.2 / 96.5 on test. The price is
training-time resources: a 278M-parameter model next to a 12M one, and about 31 GB of unified memory for the
`brasa-12m` run (each batch carries 8 teacher facts per question; on a 48 GB machine nothing else heavy
should run next to it). `sentence-transformers` is only needed by `scripts/teacher.py` and is not a
project dependency.

**How long.** The first release trained 6,000 steps on the questions. The second trains 10,000: the run of
6,000 steps was still improving, so the rule, fixed before the longer run, was to release whichever of the
two is better on validation (10,000 steps: 248 minutes at 16,500 tokens/s on the M3 Max, distillation
included).

**Pretraining, still from scratch.** `scripts/fetch_wiki.py` downloads one parquet shard each of the
Portuguese and the English Wikipedia (Hugging Face dataset `wikimedia/wikipedia`, dump 2023-11-01,
revision `b04c8d1c`, licence CC BY-SA 3.0 and GFDL), keeps paragraphs of at least 120 characters and
writes the first `--mb` megabytes of text per language with a manifest of byte counts and SHA-256 (not in
git). `brasa.pretrain` trains the tokenizer on the first 8 MB of each file plus the knowledge base and the
training questions, encodes the text once and trains the same architecture on next-token prediction.
The weights start random; nobody else's weights or tokenizer are involved.

| | First pretraining | Pretraining of the second release |
| --- | --- | --- |
| Text per language | 160 MB (22,631 pt and 32,049 en articles), `data/cache/wiki/` | 480 MB of the same two shards (117,397 pt and 121,508 en articles), `data/cache/wiki3/` |
| Tokens | 104 million | 316,308,286 |
| Steps (24,576 tokens each) | 10,000 (246M tokens seen) | 30,000 (737M tokens seen, 2.34 passes), 500 warm-up steps, learning rate 6e-4 |
| Tokenizer | trained on 8 MB per text file plus the facts and training questions of the first corpus | the same file: `brasa.pretrain --tokenizer`, so only the amount of text changed |
| Validation perplexity | 20.4 | 15.1 |
| Time on the M3 Max | 55 minutes | 282 minutes (with other jobs on the GPU) |

The two perplexities come from validation texts that differ (both are held back from the same two shards),
so they are indicative; what the larger pretraining was worth for the answers is not separated from the
change of data (see [What each idea was worth](#what-each-idea-was-worth)).

`--resume` continues from `ckpt_last.pt`, including the optimiser state and the position in the batch
stream. On the CPU with dropout 0 a resumed run reproduces an uninterrupted one bit for bit (tested). On
MPS the kernels are not deterministic, so two runs with the same seed differ slightly: in two identical
smoke runs the final validation loss was 0.268 and 0.304.

## Evaluation

`src/brasa/evaluate.py` generates an answer for every question (greedy decoding) and scores it. Every
question is answered **open-book**, with retrieved facts in the prompt as in the browser, and
**closed-book**, where the answer has to come from the weights, in the decoding modes listed under
[Constrained decoding](#constrained-decoding).

| Metric | Definition |
| --- | --- |
| Exact match | prediction equals the gold answer after lower-casing and dropping punctuation and spacing |
| Token F1 | F1 over word tokens against the gold answer |
| Key-span recall | share of the required names and numbers (`key_spans`) present in the answer |
| Refusal precision / recall | an answer is a refusal when it matches one of the refusal texts of the data (token F1 at least 0.6); recall is measured on the out-of-scope questions |
| Language consistency | share of answers written in the language of the question |
| Unsupported-number rate | share of the numbers in the answers that appear neither in the gold answer, nor in the retrieved context, nor in the question |
| Retrieval hit | open-book only: share of questions whose gold facts were all retrieved, and exact match separately for hits and misses |
| Curated-sentence rate (`verbatim_rate`) | share of answers made only of curated sentences: one fact, two or three facts in a row, or a fixed answer. One minus this is what the model worded itself |
| Right-topic rate | questions with gold facts: the answer is one to three curated facts, all of a topic of the gold facts (exact matches included) |
| Gold in top 1 / 2 / 4 | open-book only, the retriever alone: all gold facts among its first k hits |

Exact match is strict: with dozens of sibling facts per project, an adjacent fact of the right topic is
often a fine answer for a visitor, and an invented sentence never is. The last three metrics describe that
experience next to the strict ones.

Results are reported for a sample of **seen** training questions and for the **held-out** validation and
test splits; overall, per language, per question kind, per topic and (open-book) per retrieval outcome.
They are written to `<run>/eval.json`, the individual answers to `<run>/predictions.jsonl`, and a summary
into the model card together with the configuration, the parameter count, the training settings, the
data statistics and the file sizes. `model-card.template.json` documents that file;
`scripts/render_model_card.py` renders it as the Hugging Face model card. When a distillation teacher took
part in training, the card names it and states the teacher's own held-out recall for reference, marked as
not a Brasa result.

The exported weights are evaluated too: `brasa.export` loads each file back, de-quantises it and runs
the same protocol, so the int8 model the site ships has its own measured scores instead of an assumption.

## Export format and browser engine

```sh
uv run python -m brasa.export --run runs/brasa-12m       # writes runs/brasa-12m/export/
```

| File | What |
| --- | --- |
| `model.i8.bin` | weights as int8 with one scale per output row (what the site loads) |
| `model.f16.bin` | weights as float16 |
| `tokenizer.json` | BPE merges and control tokens |
| `retrieval.json` | the knowledge base as the browser sees it: BM25 index, fixed answers, one int8 vector per fact (`dense`, when the model also ranks) and the decoding prior chosen on validation (`answers.prior`) |
| `testvec.<fmt>.json` | logits, greedy continuations (free, constrained, constrained with a prior), pooled text vectors, attention, residual norms and sampling distributions computed by PyTorch from the exported file |
| `parity.json` | tokenizer, retrieval (lexical and fused), answer-trie and prompt fixtures computed by the Python reference |
| `manifest.json` | configuration, prompt format, sizes (raw, gzip, brotli) and SHA-256 of every file |

The model file is a single "TGPT" container, little endian:

```
"TGPT" | u32 version = 1 | u32 header_bytes | header JSON (space padded to 4 bytes) | tensor data
header = {"format", "name", "config", "prompt", "tokenizer",
          "tensors": [{"name", "shape", "dtype": "f32"|"f16"|"i8", "offset", "scalesOffset"?}]}
```

Matrices are stored in the chosen format; the RMSNorm gains stay float32; the tied output head is not
stored. An int8 matrix `W` is `q = round(W / s)` with one scale per row, `s[row] = max|W[row]| / 127`,
and the engine rebuilds `W = q * s[row]` at load time. Rows of the same matrix differ in magnitude by
orders of magnitude, which is why one scale per matrix is not enough.

**The engine** (`web/engine/engine.js`) reproduces `model.py` operation by operation on one
`Float32Array` heap that holds the weights, the KV cache and the scratch vectors. The two heavy loops
(matrix times vector, weighted sum of cached value rows) exist twice: in plain JavaScript and in a
1.5 kB WebAssembly module with hand-written SIMD intrinsics (`web/wasm/kernel.c`) that works on the same
memory. If WebAssembly SIMD is not available the JavaScript kernel is used. Nothing is allocated while
generating.

```js
import { BrasaClient } from './engine/index.js';

const worker = new Worker(new URL('./engine/worker.js', import.meta.url), { type: 'module' });
const brasa = new BrasaClient(worker);
await brasa.load({ model: '/brasa/model.i8.bin', wasm: '/brasa/kernel.wasm', retrieval: '/brasa/retrieval.json' });

const run = brasa.ask('Onde ele mora?', { inspect: { top: 5, attention: true, norms: true } }, {
  onContext: ({ hits, used }) => showFacts(hits.slice(0, used)),     // what the retriever found
  onToken: ({ delta, top, attention, norms }) => render(delta),      // one message per generated token
});
const { text, stats } = await run.done;                               // run.abort() stops it early

brasa.ask('Onde ele mora?', { constrain: false });   // the model's free generation
brasa.ask('Onde ele mora?', { prior: false });       // retrieved facts only, the model alone chooses
brasa.ask('Onde ele mora?', { prior: 40 });          // lean on the retriever's ranking
brasa.ask('Onde ele mora?', { dense: false });       // rank the facts with BM25 alone
```

What a visualisation can ask for, none of which costs anything when it is not requested:

- the `top` k next-token probabilities of every step, and the probability of the chosen token;
- the attention weights of every layer and head for the current position;
- the residual-stream norm after the embedding and after every block;
- for a constrained answer, how many tokens were allowed at every step (`choices`: 1 means the token was
  forced), which sentences were allowed (`context.constraint`) and how much the ranking weighed
  (`context.prior`);
- `tokenize(text)`: token ids with byte boundaries; the exact prompt tokens of every question;
- streaming generation with temperature, top-k, top-p, repetition penalty and a seed;
- `generate(tokens)`: continue any token sequence, reusing the cached prefix, which is how a page steps
  one token at a time or explores "what if this token instead".

TypeScript declarations cover the engine, the tokenizer, the retriever, the prompt builder and the
worker protocol (`web/engine/*.d.ts`). ONNX is not used in the browser; `brasa.export_onnx` writes two
ONNX graphs (plain and with a KV cache) as an interoperability artefact and verifies them with
onnxruntime (`uv sync --extra onnx`).

**How parity is established.** The test vectors are computed by PyTorch from the exported file itself.
`web/engine/tools/parity.mjs` loads the same file in Node with both kernels and compares the logits, the
greedy continuations (free, constrained to the knowledge base, to four facts, and to four facts with a
prior), the pooled text vectors, the attention of every layer and head, the residual norms and the
sampling distributions; it also replays the tokenizer, retriever (lexical and fused), answer-trie and
prompt-builder fixtures. A test corrupts one weight row and checks that the comparison fails.

## Benchmarks

Measured on an Apple M3 Max (48 GB) while other jobs were running; context 256, vocabulary 4096, batch
64. These are speed measurements of the code, not results of a trained model.

Training throughput on MPS (tokens per second):

| Model | Parameters | `torch.compile` + float16 autocast | 30,000 steps | Plain float32 |
| --- | ---: | ---: | ---: | ---: |
| `brasa-4m` | 4.2M | 258,000 | about 32 min | 152,000 |
| `brasa-12m` | 12.2M | 102,000 | about 80 min | 64,000 |
| `brasa-27m` | 27.3M | 49,000 | about 168 min | 31,000 |

The CPU is 4 to 7 times slower. Real runs are slower than this table, which times the language-model
step alone (context 256): the 30,000-step pretraining of the second release (context 384, 737M tokens)
took 282 minutes, 43,500 tokens/s, with other jobs on the GPU, and its 10,000 fine-tuning steps with the
contrastive and distillation terms took 248 minutes, 16,500 tokens/s.

Inference with the hand-written engine, int8-per-row weights, Node 24 (the same V8 as Chrome), tokens
per second while decoding with the KV cache:

| Model | Plain JavaScript | WebAssembly SIMD | File (int8) | File (float16) |
| --- | ---: | ---: | ---: | ---: |
| `brasa-4m` | 300 | 2,940 | 4.3 MB | 8.6 MB |
| `brasa-12m` | 107 | 1,163 | 12.4 MB | 24.4 MB |
| `brasa-27m` | 47 | 500 | 27.5 MB | 55 MB |

The `brasa-12m` row is the released model (`runs/final-12m-v3/bench.jsonl`); the other two rows come from
earlier runs. The engine's logits match PyTorch to within 2.1e-5 for the released model (the largest
difference over the four format and kernel combinations, logits up to 25.5). Reproduce the inference numbers with
`node web/engine/tools/bench.mjs <model.bin> --wasm web/wasm/kernel.wasm`.

## Rehearsal results (fictional corpus)

Until the real knowledge base exists, the pipeline is rehearsed on an invented persona
(`data/rehearsal/`, 30 facts, clearly marked fictional). **These numbers describe the code and the
method, not the released model.** They come from one run of `scripts/smoke.sh` on the machine above:
`brasa-4m` (3,959,040 parameters with the 3200-token vocabulary of this corpus), 1200 steps, 138 seconds
of training at 214,000 tokens/s on MPS, interrupted at step 600 and resumed.

Training loss on the answer tokens: 4.84 at step 100, 0.028 at step 300, 0.0056 at step 600, 0.0002 at
step 1200. Validation loss (held-out paraphrases): 0.18 at step 200, its minimum, then rising to 0.30.

| Questions | Mode | n | Exact match | Token F1 | Key-span recall | Refusal precision | Refusal recall | Language | Unsupported numbers |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Seen (training sample) | open-book | 300 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% |
| Seen (training sample) | closed-book | 300 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% |
| Held-out test | open-book | 216 | 45.8% | 55.4% | 59.1% | 84.0% | 53.8% | 98.6% | 8.3% |
| Held-out test | closed-book | 216 | 42.6% | 52.3% | 57.3% | 82.3% | 53.8% | 95.8% | 46.7% |

- Quantisation is harmless here: the float16 weights give 608 of 608 identical answers on the held-out
  splits and the int8 weights 606 of 608, with the same scores to the first decimal. Largest logit drift:
  0.002 (float16) and 0.041 (int8).
- Engine parity in Node: largest logit difference 5.5e-6 (float16) and 1.1e-5 (int8) on logits up to 18.9,
  greedy continuations identical for 8 of 8 prompts with both kernels; tokenizer 144 of 144, retrieval
  204 of 204 queries with bit-identical scores, prompt builder 26 of 26.
- Engine speed for this model: 313 tokens/s in plain JavaScript and 3,102 tokens/s with the WebAssembly
  kernel.
- Files: `model.i8.bin` 4,054,804 bytes (3,767,279 with brotli), `model.f16.bin` 7,956,044 bytes,
  `retrieval.json` 199,537 bytes (55,122 with brotli), `tokenizer.json` 30,570 bytes (9,028 with brotli).
- Run-to-run noise: training on MPS is not bit-reproducible, and a second run of the same command on the
  same code gave 47.7% (open-book) and 46.8% (closed-book) exact match on the held-out test split,
  refusal precision 83.9%, refusal recall 66.7% and 605 of 608 int8 answers identical. Read differences
  of a few points as noise; refusal recall is the least stable figure (53.8% against 66.7%).

**What the rehearsal shows.** The model memorises every training question and answers a little under
half of the held-out phrasings. The errors are not garbled text: of the 74 wrong answers to in-scope
test questions (open-book), 64 are a fluent, verbatim answer *to a different question*, 8 are refusals
and 2 are something else. Of the 78 out-of-scope test questions, 42 are refused and 36 get a memorised
in-scope answer. The retriever returned the gold fact for 91.5% of the in-scope test questions, but
exact match was only 51.3% in those cases: with 30 facts and one fixed answer per fact, the model can
solve the training set by mapping question wording to a memorised sentence, and it learns to do that
instead of reading the context. Training longer does not help (the validation loss is lowest at step
200), and the open-book advantage is small (45.8% against 42.6%), except that numbers are much better
supported.

How the number of training paraphrases changes this (`scripts/paraphrase_ablation.py`: same model, 600
steps, same held-out test questions, only the number of training questions per fact changes):

| Hand-written training questions per fact and language | With the wrapped copy | Retriever recall@1 / recall@4 | Open-book EM | Open-book EM when the gold fact was retrieved | Closed-book EM | Refusal precision | Refusal recall |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2 | 46.9% / 68.5% | 8.7% | 11.2% | 8.0% | 58.2% | 82.0% |
| 2 | 4 | 48.5% / 73.1% | 14.5% | 17.9% | 10.9% | 66.3% | 83.3% |
| 4 | 8 | 53.8% / 80.8% | 20.3% | 23.8% | 20.3% | 72.2% | 66.7% |
| 8 | 16 | 61.5% / 86.2% | 44.2% | 50.9% | 47.1% | 93.6% | 56.4% |
| 11 | 22 | 63.8% / 91.5% | 46.4% | 52.1% | 42.0% | 84.9% | 57.7% |

Exact match is over the 138 in-scope held-out test questions; every model reaches 100% on its own
training questions. One run per row, so the standard error of an exact-match figure is about 4 points:
the difference between 8 and 11 is noise. The 328 out-of-scope training records are the same in every
row, which is why the smallest corpora refuse the most.

Three things follow for the real corpus:

1. **Below about eight distinct questions per fact and language the model is useless on new
   phrasings** (20% or less). The jump comes between four and eight.
2. **More paraphrases of the same kind stop paying off** at around 45 to 50%. The held-out questions
   that still fail approach a fact from an angle no training question takes ("Has he passed any cloud
   exams?" for his certification, "Which companies has he worked for?" for his previous job). Coverage has
   to grow in *kinds* of question (yes/no, indirect, keyword-only, by synonym, by consequence), not in
   the number of rewordings.
3. **Refusal generalises across fillers, not across frames.** On the test split the main run refuses
   76% of the out-of-scope questions that reuse a training frame with a new filler (32 of 42), 17% of
   the questions with a frame never seen (4 of 24) and 50% of the questions about personal details that
   are not in the knowledge base (6 of 12). Out-of-scope training data needs many different frames.

Point 2 was qualified later on the real corpus: about 30 more training paraphrases per fact and language,
written to differ from the originals and from each other, raised exact match by 15 to 20 points (see
[What the second release added](#what-the-second-release-added)). The rehearsal corpus (30 facts) had
saturated; the real one, at 11 questions per fact, had not.

## Results on the real corpus

Every number in this section was measured in this repository on the real corpus; the lab notebook with
the hypothesis, command, run directory and numbers of every experiment is `docs/research-log.md` (a copy
of `runs/research-log.md`, which lives next to the runs and, like them, is not in git). "Entry" numbers
below refer to it.

**The corpus.** 532 curated facts about one person in 26 topics, each in Portuguese and English
(`data/yan/kb/`; the first release was trained on 525 of them, before seven were added and five rewritten).
An LLM teacher (`scripts/write_questions.py`) wrote 14 questions per fact and language: 11 for training, 1
for validation, 1 for test and 1 for a **final** slice that no experiment has read; about 30 more training
questions per fact and language come from the extra paraphrases described under [Data](#data). With
multi-fact, small-talk and out-of-scope questions, `scripts/build_corpus.py --extra-dir` writes
`runs/data-full4`: 60,281 training, 1,264 validation, 1,292 test and 1,224 final records (57,833 about
single facts or about the model, 2,559 multi-fact, 1,447 small talk, 2,222 out of scope). Test split: 1,020
single-fact, 68 multi-fact, 44 about the model itself, 50 small-talk and 110 out-of-scope questions. The
knowledge base changed between the releases, so their held-out sets are not identical (the first corpus has
1,250 validation and 1,278 test records); where two releases are compared on exactly the same records, the
text says "like-for-like".

**How to read the numbers.**

- *Held-out means differently worded.* The teacher wrote the held-out questions to avoid the training
  wording: on the first corpus 85% of the single-fact test questions shared less than 35% of their words
  with every training phrasing of their fact (70%, 742 of 1,064, with the extra paraphrases of the
  second), and accuracy depends on that distance more than on anything else (table at the end of this
  section). The test split is the hard end of what a visitor can ask.
- *Exact match is strict.* It asks for the one curated sentence of the gold fact. With up to 56 facts
  about one project, the neighbouring fact is often a fine answer; "right topic" counts those.
- *One run per setting.* The standard error of an exact-match figure on 1,278 or 1,292 questions is about 1.3
  points and two runs of the same setting on MPS differ by 1 to 2 points: differences under 3 points are
  noise unless they repeat on the validation split. (The same holds on the 1,292 test questions of the
  second corpus.)
- *The test split chose the recipe.* Validation is small, so held-out **test** numbers guided the
  decisions between experiments; that makes the test numbers of the final model optimistic by selection.
  Only the decoding prior and the fusion weight were chosen on validation alone, and so was the last
  decision of the second release: its 10,000 steps, against 6,000, by a rule fixed in advance (release
  whichever is better on validation). Distillation was adopted after the 6,000-step comparison showed a
  gain on both splits (separated from noise on test only), so its test number is selected too. The "final" rows of the released model come from
  the slice that was read once.

### The released model

This is the second release of `brasa-12m` documented in this repository: the same architecture and parameter count as the first, trained
as run `x8-12m-v3-dist-10k` on `runs/data-full4` (532 facts, 41 training paraphrases per fact and language),
from the larger pretraining `runs/pre-12m-v3`, with kind-weighted sampling, with the distillation of a
teacher's ranking (training time only, see [Training](#training)) and for 10,000 steps. The first release
(run `j4-12m-joint-pre`: 11 paraphrases, pretraining on 104M tokens, 6,000 steps) scored 48.8% exact match
on its own final slice with the browser's int8 weights (n = 1,210). This release scores **73.9%** on
its final slice (n = 1,224, int8 weights, the table below).

The final slice was read once before this release: by the release of `x2-12m-kw` (2026-11-15; 70.3% on
its final slice, n = 1,210), an intermediate model that was put on Hugging Face and the site on 2026-11-17
but never into this repository or its README; this release replaces it everywhere. The experiments after it were chosen on
validation and test. On the final-slice records that are identical in both corpora, the released model is
ahead of `x2-12m-kw` by 3.9 points (70.2 -> 74.1, 95% interval [+1.6, +6.2], n = 1,200); on validation,
test and final together, by 4.4 [+2.9, +5.7] (n = 3,694; `scripts/analysis/like4like.py` on the two
releases' `predictions.jsonl`, float32).

<!-- RELEASE-TABLE:BEGIN (generated by scripts/readme_results.py; do not edit by hand) -->
**`brasa-12m`** (12,194,688 parameters; run `runs/x8-12m-v3-dist-10k`, last checkpoint, released 2026-11-26 17:44). Greedy decoding; exact match and the other columns in %.

| Questions | Decoding | n | Exact match | Token F1 | Right topic | Curated sentence | Refusal P / R | Unsupported numbers |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| seen in training (sample) | site default | 300 | 98.3 | 99.0 | 99.6 | 99.7 | 100.0 / 100.0 | 0.0 |
| held-out test | site default: retrieved facts + ranking prior | 1292 | 71.8 | 80.3 | 93.9 | 99.4 | 86.5 / 81.8 | 0.0 |
| held-out test | site default, **int8 weights** (what the browser runs) | 1292 | 71.7 | 80.2 | 93.9 | 99.4 | 86.5 / 81.8 | 0.0 |
| held-out test | retrieved facts only (no prior) | 1292 | 68.0 | 77.5 | 93.4 | 99.5 | 86.4 / 80.9 | 0.0 |
| held-out test | free generation, open-book | 1292 | 68.0 | 77.6 | 93.3 | 99.2 | 87.2 / 80.9 | 0.8 |
| held-out test | free generation, closed-book (no facts in the prompt) | 1292 | 53.1 | 66.5 | 89.2 | 98.5 | 86.4 / 80.9 | 28.2 |
| held-out test | the retriever's first fact, no language model | 1292 | 62.8 | 73.0 | 95.0 | 100.0 | - / 0 | 0.0 |
| final slice (read once) | site default: retrieved facts + ranking prior | 1224 | 73.9 | 81.3 | 95.2 | 99.6 | 85.6 / 80.9 | 0.0 |
| final slice (read once) | site default, **int8 weights** (what the browser runs) | 1224 | 73.9 | 81.3 | 95.2 | 99.6 | 85.6 / 80.9 | 0.0 |
| final slice (read once) | retrieved facts only (no prior) | 1224 | 70.6 | 79.0 | 94.7 | 99.5 | 85.6 / 80.9 | 0.0 |
| final slice (read once) | free generation, open-book | 1224 | 70.1 | 78.7 | 94.4 | 99.3 | 85.6 / 80.9 | 0.4 |
| final slice (read once) | free generation, closed-book (no facts in the prompt) | 1224 | 54.7 | 67.9 | 90.4 | 98.4 | 82.9 / 83.6 | 27.6 |
| final slice (read once) | the retriever's first fact, no language model | 1224 | 68.2 | 75.3 | 96.2 | 100.0 | - / 0 | 0.0 |

Site default by kind of question and language (final slice (read once), float32, exact match): one fact 74.8 (n=1020); about the model 84.1 (n=44); small talk 30.0 (n=50); out of scope 80.9 (n=110); en 74.5; pt 73.2.

Retriever (BM25 fused with the model's own ranking, weight 3.0), held-out test: gold fact first for 71.7%, in the top 2 for 86.7%, in the top 4 for 93.0%; exact match 77.8% when it was retrieved and 0.0% when it was not.

Ranking prior: `score`, weight 32.0, chosen on the validation questions.

Started from `runs/pre-12m-v3`: 30,000 steps of next-token prediction on the Wikipedia slice (737M tokens seen, 282 min, validation perplexity 15.1), from random weights; then 10,000 steps on the questions (248 min).

Quantisation: int8 relative weight error 0.007586, largest logit drift 0.15791; answers identical to float32: 26228/26460 (int8), 26446/26460 (float16).

Files the site loads: `model.i8.bin` 12,364,896 bytes (11,348,245 with brotli), `retrieval.json` 10,581,773 bytes (3,251,612 with brotli), `tokenizer.json` 38,945 bytes (12,289 with brotli).

Engine speed in Node v24.22.2 with the int8 file: 107 tokens/s (js), 1,163 tokens/s (wasm-simd).

Engine parity against PyTorch (ok): largest logit difference 2.1e-05 over 4 format x kernel combinations; constrained greedy answers identical: 24/24.

End to end: of 200 held-out test questions asked through the browser session in Node and through Python with the i8 file, 200 got the same answer and 200 the same retrieved facts.
<!-- RELEASE-TABLE:END -->

The release is produced by `scripts/release.sh`, which writes a release directory (`runs/final-12m-v3/` for
the second release of `brasa-12m`: export directory, `model-card.json`, `MODEL_CARD.md`, `RELEASE.json`
with the exact commands). `runs/` is created by the commands in [Reproduce](#reproduce); it is not part of
the checkout.

**Validation and test numbers of the second release** (`brasa.evaluate --splits val,test`, last
checkpoint, float32, exact match in %; the generated table above carries the test rows of the release run
and the final slice):

| Decoding | Validation (n = 1,264) | Test (n = 1,292) |
| --- | ---: | ---: |
| site default: retrieved facts + ranking prior (`open_book_ranked`) | 75.2 | 71.8 |
| retrieved facts only, no prior (`open_book_retrieved`) | 70.0 | 68.0 |
| free generation, open-book (`open_book`) | 69.6 | 68.0 |
| free generation, closed-book (`closed_book`) | 51.4 | 53.1 |
| the retriever's first fact, no language model (`first_hit`) | 66.8 | 62.8 |

| Site decoding, by kind of question | n (val / test) | Validation | Test | Retriever's first fact (val / test) |
| --- | ---: | ---: | ---: | ---: |
| one fact | 1,020 / 1,020 | 77.2 | 74.2 | 79.4 / 76.6 |
| several facts | 68 / 68 | 60.3 | 50.0 | 0 / 0 |
| about the model | 44 / 44 | 77.3 | 63.6 | 79.5 / 70.5 |
| small talk | 50 / 50 | 42.0 | 36.0 | 0 / 0 |
| out of scope (declined) | 82 / 110 | 80.5 | 81.8 | 0 / 0 |

Other site-decoding figures, validation / test: gold fact first 74.7 / 71.7, among the first four 95.0 / 93.0;
right topic 95.9 / 93.9; refusal precision 84.6 / 86.5 and recall 80.5 / 81.8; Portuguese 76.6 / 73.2 and
English 73.7 / 70.3. On single-fact questions the model does **not** beat its own retriever's first hit
(77.2 / 74.2 against 79.4 / 76.6); its 8 to 9 points over the first hit overall (66.8 to 75.2 on validation,
62.8 to 71.8 on test) come from refusals, small talk and multi-fact questions, which the first hit cannot
answer. Small talk is 50 questions per split: one question is two points.

### What the held-out questions look like

Four test questions, the same four that were shown for the first release, and the answers of the released
`brasa-12m` with the site's decoding (from `runs/final-12m-v3/predictions.jsonl`, written by the release
recipe).

| Question (never seen in training) | Answer | Outcome |
| --- | --- | --- |
| When reviewing results person by person, which seer.app development comes from Yan? | Yan developed the seer.app sales dashboard, including a performance-by-salesperson chart. | exact |
| To pick up a sales discussion, what prior material does Isabela consult? | Isabela's knowledge starts as Markdown documents about courses and sales information, received by an ingestion workflow in n8n. | right topic, not the gold fact |
| The garage door squeaks whenever it opens. What should I check? | I can't answer that. I am a small model trained only to talk about Yan Simmer: his projects, experience, studies and skills. | out of scope, declined |
| Cheap brunch ideas? | I can't answer that. I am a small model trained only to talk about Yan Simmer: his projects, experience, studies and skills. | out of scope, declined (the first release answered it with a fact that shares its words) |

Everyday questions ("Onde o Yan estuda?", "How can I contact him?", "o que é a brasa") are much closer to
the training wording than these and are usually answered correctly; the test split was written to be the
hard case.

### What each idea was worth

Two ladders. The first was measured for the first release on the first corpus (11 training paraphrases per
fact and language): `brasa-4m`, 6,000 steps, seed 0, held-out test (n = 1,278). Each row changes one thing
with respect to the row above it; "site decoding" is what a visitor gets with that model. The ladder of the
second release follows it.

| Step | Run | Gold fact in top 1 / 4 | Exact match | Right topic | Refusal P / R | Closed-book EM |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| Baseline: BM25 fields index, free decoding | `f3-4m-fields` | 29.8 / 57.3 | 33.3 | 80.4 | 0.69 / 0.88 | 25.4 |
| Decoding restricted to any curated sentence | same weights | 29.8 / 57.3 | 33.5 | 81.7 | 0.69 / 0.88 | 25.7 |
| Decoding restricted to the retrieved facts | same weights | 29.8 / 57.3 | 34.5 | 81.7 | 0.68 / 0.90 | |
| The network also ranks the facts (contrastive loss) | `j1-4m-joint` | 39.0 / 70.3 | 37.6 | 85.9 | 0.67 / 0.81 | 29.7 |
| ... and starts from the Wikipedia pretraining | `j2-4m-joint-pre` | 45.0 / 74.8 | 43.8 | 87.0 | 0.75 / 0.86 | 34.7 |
| ... and the ranking is a prior on the answer (score, weight 24) | same weights | 45.0 / 74.8 | 47.6 | 88.0 | 0.74 / 0.87 | |
| The retriever's first fact, no language model | | 45.0 / 74.8 | 39.3 | 88.6 | - / 0 | |

Are the steps more than noise? The same questions answered by two systems, difference in exact match
with a 95% bootstrap interval over questions (`scripts/analysis/paired.py`); validation and test agree:

| Step | Validation (n = 1,250) | Test (n = 1,278) |
| --- | --- | --- |
| Free decoding -> retrieved facts only | +1.2 [-0.2, +2.6] | +1.2 [-0.2, +2.6] |
| -> the network also ranks the facts | +5.1 [+2.5, +7.8] | +3.1 [+0.3, +5.9] |
| -> it starts from the pretraining | +4.8 [+1.9, +7.7] | +6.2 [+3.4, +9.1] |
| -> the ranking is a prior on the answer | +2.5 [+1.0, +3.9] | +3.8 [+2.3, +5.2] |
| Baseline -> best `brasa-4m` | +13.6 [+10.8, +16.6] | +14.2 [+11.3, +17.1] |
| The retriever's first fact -> best `brasa-4m` | +5.2 [+3.0, +7.4] | +8.3 [+6.2, +10.5] |

These intervals cover the sampling of questions, not the run-to-run noise of training (1 to 2 points).

Earlier steps, measured before this ladder: the `fields` layout of the BM25 index (gold in top 4 from 47.3
to 58.7% on the partial corpus), selecting the checkpoint on validation exact match instead of loss
(the lowest-loss checkpoint scored 15.7% where the last one scored 21.2%), and loss scaling under float16
(without it the pretraining run sat at chance; the question-corpus runs were unaffected).

What the first ladder says (first corpus):

1. **Free generation was never the problem.** The free model already writes a curated sentence 97% of the
   time; it picks the wrong real fact. Constraining the output to the knowledge base changes the
   guarantee, not the accuracy. Constraining it to the *retrieved* facts adds a point and makes every
   number in an answer one the visitor can see in the sources.
2. **Selecting the fact from an unseen phrasing is the bottleneck, and matching is a different skill from
   answering.** Lexical retrieval stops at 30% recall@1; alias routing, a nearest-training-question vote
   and other lexical features moved it by a point. Training the same network with a contrastive loss to
   put a question next to its fact gives 39%, at no cost in download.
3. **General language knowledge helps only through that matching objective.** Pretrained on 160 MB of
   Wikipedia per language (25 minutes, from random weights), the model is no better as a reader (33.5%
   against 34.5%), but as an encoder it is much better (recall@1 39 -> 45%), and the two together are
   worth 9 points of exact match and 9 points closed-book.
4. **The reader is not better than its own ranking.** On single-fact questions the retriever's first hit
   is right 47.5% of the time and the language model choosing among the four retrieved facts 41.2%.
   Adding the ranking to the model's log-probabilities as a prior recovers most of that (46.0%) for
   free. What the language model adds over the retriever is the decision to decline (84.5% of
   out-of-scope questions; a retriever alone declines none), small talk, and multi-fact answers.
5. **A smaller knowledge base is not a more accurate one.** Trained on the 362 most important facts only,
   the model answers the questions about those facts no better (27.5% against 28.9%), and answers 93%
   of the questions about the dropped facts with a neighbouring fact instead of declining.

### What the second release added

`brasa-12m`, site decoding, float32, one run per row (research log entries 23 to 26). Each row changes one
thing with respect to the row above it, except the third, which changes two at once. The held-out sets of
the first two rows are those of the first corpus (n = 1,250 validation, 1,278 test); from the third row on
they are those of `runs/data-full4` (n = 1,264 and 1,292): 14 new questions per split for the seven added
facts, and questions or gold answers changed by the rewritten facts. 1,233 of the 1,264 validation and
1,261 of the 1,292 test records are identical in both corpora.

| Step | Run | Exact match val / test | Gold fact in top 1 / 4 (test) | Right topic (test) | Refusal P / R (test) | Closed-book EM (test) |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| First release: 11 paraphrases, pretraining on 104M tokens, 6,000 steps | `j4-12m-joint-pre` | 44.3 / 48.9 | 46.2 / 77.7 | 88.6 | 0.75 / 0.92 | 37.5 |
| + about 30 extra paraphrases per fact and language, kind weights `multi=2.2,oos=2.2` (intermediate release, on Hugging Face and the site from 2026-11-17, replaced by this one) | `x2-12m-kw` | 70.8 / 67.4 | 66.2 / 89.8 | 93.5 | 0.86 / 0.87 | 46.5 |
| + knowledge base of 532 facts, multi-fact paraphrases (corpus v4) and the larger pretraining (30,000 steps, 316M tokens) | `x6-12m-v3` | 71.9 / 69.0 | 67.3 / 91.2 | 93.9 | 0.86 / 0.86 | 51.1 |
| + distillation of a teacher's ranking (weight 1.0, top 8) | `x6-12m-v3-dist` | 73.5 / 72.0 | 71.2 / 93.3 | 94.6 | 0.83 / 0.85 | 45.4 |
| + 10,000 steps instead of 6,000 (released) | `x8-12m-v3-dist-10k` | 75.2 / 71.8 | 71.7 / 93.0 | 93.9 | 0.87 / 0.82 | 53.1 |
| The retriever's first fact, no language model | same retriever | 66.8 / 62.8 | | | - / 0 | |

The same questions answered by two systems, difference in exact match with a 95% bootstrap interval over
questions (`scripts/analysis/paired.py`); "like-for-like" uses only the held-out records that are identical
in both corpora (validation n = 1,233 and test n = 1,261, pooled):

| Step | Validation | Test | Validation and test, like-for-like (n = 2,494) |
| --- | --- | --- | --- |
| First release -> extra paraphrases and kind weights | +26.5 [+23.6, +29.4] | +18.5 [+15.6, +21.3] | |
| -> corpus v4 and the larger pretraining | | | +1.6 [-0.1, +3.2] (70.8 -> 72.3 and 67.4 -> 69.2) |
| -> distillation | +1.6 [-0.6, +3.8] | +2.9 [+0.9, +5.0] | |
| -> 10,000 steps | +1.7 [-0.2, +3.4] | -0.2 [-2.0, +1.5] | |
| `x2-12m-kw` -> `x6-12m-v3-dist` (corpus v4, larger pretraining and distillation) | | | +3.8 [+2.1, +5.5] |
| `x2-12m-kw` -> released model (`x8-12m-v3-dist-10k`), from the two releases' predictions | +4.5 [+2.1, +6.9] | +4.6 [+2.1, +7.1] | +4.6 [+2.8, +6.2]; final slice +3.9 [+1.6, +6.2] (n = 1,200) |

What the second ladder says:

1. **Data was the bottleneck.** The same network and recipe gained 15 to 20 points from about 30 more
   training phrasings per fact and language (at `brasa-4m`: +20.5 on validation and +15.7 on test, with the
   gold fact among the four sources for about 90% of the held-out questions, up from 71 to 75%). Those
   extras were single-fact questions and diluted the rest: multi-fact answers vanished (0 on validation at
   `brasa-4m`) and refusals fell until `--kind-weights` restored them (multi-fact 0 to 29 on validation,
   refusal recall 0.71 to 0.84; +3.9 [+1.8, +6.1] on validation, -0.6 on test, which test does not
   separate from noise).
2. **The new knowledge base, multi-fact paraphrases and the larger pretraining are worth little on
   single-fact questions** (single-fact exact match 72.7 -> 72.5 on validation and 69.7 -> 70.8 on test at
   `brasa-12m`; over all questions +1.6 [-0.1, +3.2] like-for-like), but multi-fact answers
   roughly doubled once they had paraphrases of their own (`brasa-12m` validation 32.4 to 63.2, test 25.0 to
   44.1, n = 68 each). Corpus and pretraining changed together at 12m, so what the larger pretraining is
   worth alone was not measured; validation perplexity went from 20.4 to 15.1, on validation texts that
   differ.
3. **Distillation raises retrieval, and at 12m it does not cost the refusals.** Gold fact first rose from
   70.7 to 74.3 on validation and from 67.3 to 71.2 on test, single-fact exact match from 72.5 to 74.8 and
   from 70.8 to 74.7; refusal recall held (84.2 to 85.4 on validation, 86.4 to 84.5 on test) while precision
   fell on validation (89.6 to 82.3). The teacher is an outside model used at training time (disclosed above
   and in the model card), so this gain is not purely from this project's own data and from-scratch
   training. Brasa's own first hit stays below the teacher's recall@1 (see [Retrieval](#retrieval)).
4. **More steps are a validation gain that test does not confirm.** 10,000 steps instead of 6,000 gave
   +1.7 on validation and -0.2 on test; the longer run was released because the rule fixed in advance said
   so (better on validation, whose gain includes a prior weight tuned on validation, as for the shorter
   run). It declines less (refusal recall 85.4 to 80.5 on validation, 84.5 to 81.8 on test) and is
   right more often when it does (precision 82.3 to 84.6 and 83.0 to 86.5); multi-fact on test went from
   44.1 to 50.0.
5. **The reader still does not beat its own first hit on single-fact questions** (77.2 / 74.2 against
   79.4 / 76.6, validation / test); see the table of the released model.

### What did not help

| Idea | Result | Entry |
| --- | --- | ---: |
| Counterfactual contexts (numbers and names of the gold fact rewritten in context and answer, so that it must be copied) | 20.7 and 21.7 against 21.1 (`brasa-4m`), 23.8 against 24.1 (`brasa-12m`), partial corpus | 2, 4 |
| Cross-fitted training contexts (the retriever of a training question has never seen it) | 22.1 against 23.7; exact match when the gold fact is retrieved fell from 36.6 to 31.9 | 4 |
| Cross-fitted contexts that keep the retriever's order | +2.7 on the partial corpus, +0.6 on the full one | 5, 8 |
| Word dropout in the training questions | 32.2 against 34.5; closed-book 22.3 against 25.4 | 12 |
| Beam search over the allowed answers (beam 4) | 22.1 against 21.4 | 1 |
| Re-ranking more candidates with the model's own log-probability (top 8, top 16) | worse than top 4: the model's preference among facts is weaker evidence than the retriever's rank | 7 |
| Alias routing; nearest-training-question vote (lexical) | recall@1 +0.5 to +1.8 on validation, nothing on test | 8 |
| Fact vectors moved towards the centroid of their training questions | fused recall@1 45.0 -> 44.5 | 14 |
| Training on the important facts only | see point 5 above | 14 |
| Pretraining alone (without the contrastive objective) | 33.5 against 34.5; +2.0 against a control with the same tokenizer | 12 |
| Training knobs at `brasa-4m` (BM25-mined negatives, label smoothing 0.1, 12,000 steps, open-book share 0.9, dropout 0, importance sampling) | site-decoding exact match 44.4 to 47.3 against 47.6 for the reference; a second seed alone moves it by 0.4 | 22 |
| Re-ranking head on the frozen network (`brasa.rerank --probe`, `brasa-12m`): a linear head on the pooled state, over the retriever's top candidates | on 400 validation questions the head ranked the gold fact first for 14.5%, the retriever for 72.8%; the tuner chose weight 0, so decoding was unchanged | 25 |
| Re-ranking head trained jointly with the network (`--rerank-weight 1.0`, `brasa-4m`) | validation 60.7 and test 58.8 against 67.3 and 64.0 without it; the shared network got worse (training-time dense recall@1 60.6 to 53.1, closed-book EM 35.6 to 16.6); the tuner again chose weight 0. The code stays behind `--rerank-weight` and `brasa.rerank`; the release does not use it | 25 |
| A bonus for the fixed answers (`prior.fixed`, swept on validation, `brasa-4m`) | it trades refusal recall for fact answers and the total does not move: without distillation 67.3 at 0, 0.5 and 1.0 (refusal recall 84.2, 85.4, 89.0), 66.5 at 1.5; with it 67.5, 67.6, 67.2, 66.8 at 0, 0.5, 1.0, 1.5 (refusal recall 72.0 to 85.4) | 16, 25 |
| A sampling weight for small talk (`--kind-weights multi=2.2,oos=2.2,chitchat=2.0`, `brasa-4m`) | validation 64.7 against 66.3, test 63.7 against 62.7 (paired -1.6 [-3.7, +0.5] and +1.0 [-1.1, +3.1]); small talk 40 to 44 and 28 to 32 of 50, out-of-scope validation 84.2 to 75.6 | 25 |
| Distillation at `brasa-4m` (weights 1.0 and 0.3) | gold fact first up on both splits (validation 66.3 to 69.3 and 68.5, test 63.4 to 66.9 and 67.5) and single-fact answers up, but refusal recall (validation 84.2 to 72.0 and 76.8) and small talk (test 36 to 22 and 26) down: validation total flat (67.3 to 67.5 for both), test +1.3 [-0.9, +3.6] and +2.8 [+0.7, +5.0]. It was adopted at 12m, where the fixed answers held | 25 |

### How far a question is from the training wording

Single-fact test questions (n = 1,050), grouped by the highest word overlap (Jaccard, accents and case
folded) between the question and any training question of the same fact
(`scripts/analysis/novelty.py`). First the first-corpus baseline with free decoding, then the best
`brasa-4m` of the first ladder with the site's decoding:

| Similarity to the nearest training phrasing | n | Baseline: exact | right topic | gold fact first | Best `brasa-4m`: exact | right topic | gold fact first |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.00 to 0.20 | 204 | 18.1 | 71.1 | 18.1 | 30.9 | 78.9 | 32.8 |
| 0.20 to 0.35 | 686 | 27.4 | 84.7 | 29.9 | 47.1 | 90.7 | 47.4 |
| 0.35 to 0.50 | 149 | 46.3 | 87.9 | 57.0 | 62.4 | 96.0 | 68.5 |
| 0.50 to 1.00 | 11 | 45.5 | 81.8 | 54.5 | 81.8 | 100.0 | 81.8 |

A question that shares a third of its words with something the model was trained on is answered exactly
about six times in ten; one that shares almost none, three times in ten. The work of this project moved
every row, but the slope is still there: what the model has is tolerance to rewording, not understanding.

The same grouping for the two releases of `brasa-12m`, site decoding, float32, held-out test, single-fact
and model questions (first release n = 1,050, against its 11 original training paraphrases per fact; second
release n = 1,064, against the 41 of the second corpus, so far more questions have a close training
phrasing: 70% of them share less than 0.35 of their words, against 85%).
Measured with `scripts/analysis/novelty.py <run>/predictions-last.jsonl --mode open_book_ranked --split test
--data-dir <corpus>`:

| Similarity to the nearest training phrasing | First release: n | exact | right topic | gold fact first | Second release: n | exact | right topic | gold fact first |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.00 to 0.20 | 204 | 32.8 | 81.9 | 30.9 | 62 | 51.6 | 91.9 | 54.8 |
| 0.20 to 0.35 | 686 | 47.8 | 91.1 | 49.7 | 680 | 72.2 | 94.0 | 74.9 |
| 0.35 to 0.50 | 149 | 65.1 | 94.6 | 69.1 | 311 | 81.4 | 95.8 | 83.3 |
| 0.50 to 1.00 | 11 | 72.7 | 100.0 | 81.8 | 11 | 81.8 | 100.0 | 90.9 |

For the second release a question that shares a third to a half of its words with a training question is
answered exactly about eight times in ten, one that shares almost none about five in ten. Every row moved,
and so did the distribution of the questions over the rows (more of them now have a close training
phrasing); the slope remains.

## Reproduce

Requirements: [uv](https://docs.astral.sh/uv/) (it installs Python 3.12 and the dependencies into
`.venv`), and Node 20 or newer for the engine tests.

```sh
uv sync                        # add --extra onnx for the ONNX export and its test
uv run ruff check
uv run pytest                  # 274 tests (277 with safetensors); the ones that need Node or ONNX are skipped when missing
(cd web && npm test)           # 78 engine tests on the committed fixture, no dependencies to install
scripts/smoke.sh               # the whole pipeline on the fictional corpus, about 3.5 minutes on an M3 Max
```

Every `runs/...` path in this README is an output that the commands create (training runs, exports, release
directories); `runs/` is ignored by git and is empty in a fresh checkout. The recipe of the second release of
`brasa-12m` on the real corpus (the exact commands of a release are recorded in its `RELEASE.json`):

```sh
# 0. the question corpus: 11 original training questions per fact and language plus the extra paraphrases
#    (extra/drop.txt is committed; it is the output of `uv run --with sentence-transformers python
#    scripts/check_extra.py --data-dir data/yan --extra-dir data/yan/qa-src/extra`, which rewrites it)
uv run python scripts/build_corpus.py --data-dir data/yan --extra-dir data/yan/qa-src/extra \
    --out runs/data-full4                                                        # train/val/test/final
uv run python -m brasa.data --data-dir runs/data-full4                           # validate the contract

# 1. pretraining, from random weights, on a pinned slice of Wikipedia (kept out of git); the tokenizer is the one
#    of the first pretraining (the released tokenizer.json), so that only the amount of text changes
uv run --with pyarrow python scripts/fetch_wiki.py --mb 480 --out data/cache/wiki3
uv run python -m brasa.pretrain --preset brasa-12m --out runs/pre-12m-v3 \
    --text data/cache/wiki3/wiki.pt.txt data/cache/wiki3/wiki.en.txt --corpus data/cache/wiki3/prep-v3 \
    --tokenizer <tokenizer.json of the release> --steps 30000 --warmup 500       # 316M tokens, about 282 min on an M3 Max

# 2. the distillation teacher (training time only): fine-tune multilingual-e5-base in 4 cross-fitted folds on the
#    training questions, then score every training question with the fold that did not see it
uv run --with sentence-transformers --with accelerate --with datasets python scripts/teacher.py train \
    --data-dir runs/data-full4 --out runs/teacher-full4
uv run --with sentence-transformers --with accelerate --with datasets python scripts/teacher.py score \
    --data-dir runs/data-full4 --model runs/teacher-full4 --out runs/teacher-full4

# 3. the question corpus: one network that answers and ranks the facts (about 31 GB of unified memory with the teacher)
uv run python -m brasa.train --preset brasa-12m --data-dir runs/data-full4 --out runs/x8-12m-v3-dist-10k \
    --steps 10000 --index fields --retrieval-weight 1.0 --init-from runs/pre-12m-v3 \
    --kind-weights multi=2.2,oos=2.2 \
    --distill-from runs/teacher-full4 --distill-weight 1.0 --distill-k 8 --distill-teacher-temp 0.05

# 4. choose the decoding prior on validation, evaluate (float32, float16, int8), export, check the
#    JavaScript engine against PyTorch, render the model card, collect runs/final-12m-v3
SPLITS=train,val,test,final scripts/release.sh runs/x8-12m-v3-dist-10k runs/final-12m-v3  # "final" only once, for the release
uv run python scripts/readme_results.py runs/final-12m-v3                        # rewrites the generated table of this README

uv run python -m brasa.sample --export runs/final-12m-v3/export --format i8      # chat in the terminal
uv run --with safetensors --with huggingface_hub python scripts/publish_hf.py --release runs/final-12m-v3 \
    --out runs/hf-release/brasa-12m                                              # build the Hugging Face folder (no upload)
```

The first release and the `brasa-4m` ladder use the first corpus and no teacher: `scripts/build_corpus.py
--data-dir <the 525-fact knowledge base> --out runs/data-full2`, `brasa.pretrain --data-dir runs/data-full2 --text
data/cache/wiki/wiki.pt.txt data/cache/wiki/wiki.en.txt --corpus data/cache/wiki/prep-full2 --steps 10000` (the
text from `scripts/fetch_wiki.py`, 160 MB per language), then `brasa.train --preset brasa-12m --data-dir
runs/data-full2 --out runs/j4-12m-joint-pre --steps 6000 --index fields --seed 0 --init-from runs/pre-12m
--retrieval-weight 1.0`, released with `SPLITS=train,val,test,final scripts/release.sh runs/j4-12m-joint-pre
runs/final-12m`.

Copying a release into the website (`scripts/sync-brasa.mjs`) is a step of the portfolio site repository, which embeds this
one; it is not part of this repository.

Every module has `--help`. Other entry points: `brasa.model` (parameter counts, cache self-test),
`brasa.tokenizer` (train or inspect a tokenizer), `brasa.retrieval` (query the index, recall@k per
split), `brasa.encoder` (the stand-alone dual encoder and its recall report), `brasa.evaluate
--tune-prior`, `brasa.export_onnx`, `scripts/make_rehearsal.py`, `scripts/make_fixtures.py`,
`scripts/paraphrase_ablation.py`, `web/wasm/build.sh` (rebuilds `kernel.wasm` with `zig cc` from a PyPI
wheel; the committed binary is reproduced byte for byte).

## Repository layout

```
src/brasa/        config, model, tokenizer, retrieval, encoder, constrain, data, train, pretrain, distill, rerank,
                  evaluate, export, export_onnx, sample, fixtures
tests/            pytest suite; tests/fixtures/tiny is a tiny random model exported the normal way
web/engine/       engine.js, tokenizer.js, retrieval.js (retriever and answer trie), prompt.js, session.js,
                  worker.js, client.js, *.d.ts
web/engine/test/  Node tests;  web/engine/tools/  parity.mjs, bench.mjs
web/wasm/         kernel.c, build.sh, kernel.wasm
scripts/          release.sh, publish_hf.py, readme_results.py, build_corpus.py, check_extra.py, teacher.py,
                  write_questions.py, fetch_wiki.py, render_model_card.py, smoke.sh, smoke_summary.py,
                  make_rehearsal.py, make_fixtures.py, paraphrase_ablation.py; analysis/ (paired bootstrap,
                  novelty bins, prior sweep, retrieval analyses)
data/yan/         the author's own curated public knowledge base (kb/), the questions written by LLMs (qa-src/,
                  with qa-src/extra/ for the extra training paraphrases) and qa/, the first build of the corpus
                  (525 facts; the corpus of the second release is built into runs/data-full4)
data/rehearsal/   a fictional persona in the contract format, used by the tests and the smoke run
data/cache/       downloaded text for pretraining (ignored by git)
docs/             research-log.md: the lab notebook of every experiment on the real corpus
runs/             created by the commands in Reproduce: training runs, exports, release directories
                  (runs/final-<size>); ignored by git, not in the checkout
```

## What the tests cover

- Model: shapes and parameter counts of every preset; KV-cache forward equals the full-context forward;
  cached generation equals uncached generation; causality; the RoPE relative-position property; loss
  masking and weighting; sampling filters.
- Tokenizer: round trips on Portuguese accents, emoji and mixed case; normalisation; control tokens are
  never produced from text and never split; token boundaries; deterministic training.
- Retrieval: ranking behaviour; only training questions are indexed; Python and JavaScript return the
  same ranking with identical scores, lexical and fused; the dual encoder learns to retrieve on a toy
  corpus, alone and inside the language model.
- Constrained decoding: the trie accepts exactly the allowed answers; greedy decoding equals a
  step-by-step reference with and without priors; the JavaScript trie and engine reproduce Python token
  by token.
- Data: the contract and its violations; held-out phrasings never reach training or the tokenizer; the
  loss mask covers exactly the answer span; batches are a pure function of seed and step; kind weights.
- Extra paraphrases (`scripts/build_corpus.py --extra-dir`, `scripts/check_extra.py`): they join the
  training split only; every filter (equal to or too similar to a held-out question of the same fact,
  multi-fact item or small-talk category, answer leak, duplicate, drop list) on facts, multi-fact items and
  small talk; the embedding check compares within the same group and prints counts only.
- Training: schedule, logging, checkpoints, exact resume (and a refusal to resume with changed
  distillation, re-ranking or kind-weight settings), loss scaling, pretraining (a larger corpus can reuse
  the tokenizer of a smaller one) and `--init-from`.
- Distillation: the teacher's pairs (one per gold fact of a multi-fact question), top-k scores, matching of
  a question by id and by text; folds that are deterministic, grouped and stratified, every training
  question scored by a teacher that did not see it; held-out text never written; the KL loss against a hand
  computation and its gradients; teacher facts become extra documents and never gold; without scores the
  plain loss; the card carries the disclosure. (The teacher model itself is not run by the tests.)
- Re-ranking head (not in the release): the loss and its null column, negatives that never include gold,
  pools from indexes that never saw the question, the quantised head, the probe.
- Evaluation: every metric on hand-made examples; every decoding mode on random weights; the prior
  tuning rule; the model card renderer.
- Export: quantisation error bounds, container layout and round trip, a fresh export run through the
  Node engine with both kernels, a corrupted weight is detected, the committed fixture is current, the
  ONNX graphs reproduce PyTorch.

## Limitations

Numbers in this list are those of [the released model](#the-released-model) on held-out test questions.

- **Generalisation to new phrasings is still the weak point.** The model gives exactly the requested fact
  for about seven in ten of the held-out phrasings (71.8%) and a fact of the right topic for 93.9%. The
  questions that fail approach a fact with words no training question used.
- **Wrong answers are fluent, and now also true.** With the default decoding a wrong answer is a real
  curated sentence about something else, usually a sibling fact, and it is one of the sources shown next
  to the answer. It cannot be an invented number; it can be beside the point.
- **The language model does not out-read its own retriever.** On single-fact questions the first hit of
  the ranking is at least as good as the model's choice among the four retrieved facts (74.2% against
  76.6%). The model earns its place by declining, greeting and chaining facts, and by being the encoder
  that produces the ranking.
- **Multi-fact questions and small talk are weak**: half of the multi-fact answers (50.0%, n = 68) and
  about a third of the (deliberately unusual) held-out small-talk questions (36%, n = 50) are exact.
- **Refusal is learned, not enforced.** About 82% of the unseen out-of-scope questions are declined
  (recall 81.8%), and 13.5% of the refusals answer a question that had an answer (precision 86.5%). The
  10,000-step model declines less than the 6,000-step one (recall 85.4% to 80.5% on validation).
  `prior.fixed` moves that trade-off, but on validation it did not improve the total.
- **Part of the ranking was taught by an outside model, and reproducing the release needs it.**
  Distillation used a 278M-parameter pretrained teacher (about 23 times the size of `brasa-12m`) while
  training: fine-tuning and scoring with `sentence-transformers`, and about 31 GB of unified memory for the
  `brasa-12m` run. Nothing of it is needed to run, export or use the model, and Brasa's weights are still
  random-initialised and pretrained here, but the model is not "from scratch" in the strict sense of the
  first release. The same recipe without the teacher, at 6,000 steps (`x6-12m-v3`), scores 71.9 / 69.0 on
  validation / test; a 10,000-step run without the teacher was not made.
- **The questions were written by an LLM teacher, not by visitors.** The held-out phrasings are hard on
  purpose; real questions may be closer to the training wording, or further in ways the teacher did not
  imagine. No visitor data has been used.
- **The numbers are optimistic by selection** (see "How to read the numbers") and come from one run per
  setting; training on MPS is not bit-reproducible. The knowledge base was edited between the two releases,
  so their held-out sets are close but not identical; only the "like-for-like" rows compare the same records.
- **`retrieval.json` is larger than the small model** (about 10.6 MB, 3.3 MB with brotli, with 41 training
  questions per fact and language in the index): the BM25 postings of the training questions dominate
  it.
- **Language detection in the evaluation is a word-list heuristic**, and the unsupported-number metric
  only sees digits ("nine" is not checked).
- **One question at a time.** There is no dialogue state; a follow-up such as "and before that?" is
  answered as if it were the first message.
- The evaluation measures agreement with one reference answer per question. "Right topic" is the only
  credit an adjacent correct fact gets.

## License

MIT, see [LICENSE](LICENSE). The rehearsal corpus is fictional; any resemblance to real people or
companies is accidental.
