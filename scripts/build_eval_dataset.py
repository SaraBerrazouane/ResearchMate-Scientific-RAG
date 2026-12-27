"""
Builds and programmatically verifies the ResearchMate evaluation dataset (`data/eval/eval_dataset.csv`).
Contains 80 curated questions across 10 arXiv papers (30 dev: 3/paper, 50 test: 5/paper).
Every supporting_passage (< 500 chars) is verified verbatim against the actual PyMuPDF-extracted
page text of the downloaded PDFs.
"""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path
from typing import Dict, List

import pymupdf as fitz

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import EVAL_DIR, PAPERS_DIR  # noqa: E402

CURATED_QA: List[Dict[str, str]] = [
    # =========================================================================
    # PAPER 1: 1706.03762 — Attention Is All You Need (Transformer)
    # =========================================================================
    {
        "question_id": "Q01",
        "split": "dev",
        "question": "Why can't recurrent neural networks parallelize computation within a single training example?",
        "relevant_paper_ids": "1706.03762",
        "relevant_pages": "1706.03762:2",
        "supporting_passage": "Recurrent models typically factor computation along the symbol positions of the input and output sequences. Aligning the positions to steps in computation time, they generate a sequence of hidden states ht, as a function of the previous hidden state ht−1 and the input for position t. This inherently sequential nature precludes parallelization within training examples, which becomes critical at longer sequence lengths, as memory constraints limit batching across examples.",
        "reference_answer": "Recurrent models compute each hidden state sequentially as a function of the previous hidden state and current input, which prevents parallelizing computation within a single training example.",
    },
    {
        "question_id": "Q02",
        "split": "dev",
        "question": "What prevents positions in the Transformer decoder's self-attention layer from attending to future tokens?",
        "relevant_paper_ids": "1706.03762",
        "relevant_pages": "1706.03762:3",
        "supporting_passage": "We also modify the self-attention sub-layer in the decoder stack to prevent positions from attending to subsequent positions. This masking, combined with fact that the output embeddings are offset by one position, ensures that the predictions for position i can depend only on the known outputs at positions less than i.",
        "reference_answer": "The Transformer decoder applies masking in its self-attention sub-layer and offsets the output embeddings by one position, ensuring predictions at position i only depend on known outputs before position i.",
    },
    {
        "question_id": "Q03",
        "split": "dev",
        "question": "Why does the Transformer use sinusoidal positional encodings instead of learned positional embeddings?",
        "relevant_paper_ids": "1706.03762",
        "relevant_pages": "1706.03762:6",
        "supporting_passage": "We also experimented with using learned positional embeddings [9] instead, and found that the two versions produced nearly identical results (see Table 3 row (E)). We chose the sinusoidal version because it may allow the model to extrapolate to sequence lengths longer than the ones encountered during training.",
        "reference_answer": "Although learned and sinusoidal positional encodings gave nearly identical results, sinusoidal encodings were chosen because they may allow the Transformer to extrapolate to longer sequence lengths than those seen during training.",
    },
    {
        "question_id": "Q04",
        "split": "test",
        "question": "Why does Scaled Dot-Product Attention divide dot products by the square root of the key dimension?",
        "relevant_paper_ids": "1706.03762",
        "relevant_pages": "1706.03762:4",
        "supporting_passage": "We suspect that for large values of dk, the dot products grow large in magnitude, pushing the softmax function into regions where it has extremely small gradients 4. To counteract this effect, we scale the dot products by 1 √dk .",
        "reference_answer": "For large key dimensions, dot products grow large in magnitude and push the softmax function into regions with extremely small gradients, so dividing by the square root of dk counteracts that effect.",
    },
    {
        "question_id": "Q05",
        "split": "test",
        "question": "How does Multi-Head Attention avoid losing information compared to a single attention head?",
        "relevant_paper_ids": "1706.03762",
        "relevant_pages": "1706.03762:5",
        "supporting_passage": "Multi-head attention allows the model to jointly attend to information from different representation subspaces at different positions. With a single attention head, averaging inhibits this.",
        "reference_answer": "Multi-head attention lets the Transformer jointly attend to information from different representation subspaces at different positions, whereas a single head inhibits this through averaging.",
    },
    {
        "question_id": "Q06",
        "split": "test",
        "question": "How does the number of sequential operations in a self-attention layer compare to a recurrent layer?",
        "relevant_paper_ids": "1706.03762",
        "relevant_pages": "1706.03762:6",
        "supporting_passage": "As noted in Table 1, a self-attention layer connects all positions with a constant number of sequentially executed operations, whereas a recurrent layer requires O(n) sequential operations.",
        "reference_answer": "A self-attention layer connects all positions with a constant O(1) number of sequential operations, whereas a recurrent layer requires O(n) sequential operations.",
    },
    {
        "question_id": "Q07",
        "split": "test",
        "question": "How does the learning rate schedule change over the course of Transformer training?",
        "relevant_paper_ids": "1706.03762",
        "relevant_pages": "1706.03762:7",
        "supporting_passage": "This corresponds to increasing the learning rate linearly for the first warmup_steps training steps, and decreasing it thereafter proportionally to the inverse square root of the step number. We used warmup_steps = 4000.",
        "reference_answer": "The learning rate increases linearly for the first 4,000 warmup steps and then decreases proportionally to the inverse square root of the step number.",
    },
    {
        "question_id": "Q08",
        "split": "test",
        "question": "How does label smoothing affect perplexity versus BLEU score during Transformer training?",
        "relevant_paper_ids": "1706.03762",
        "relevant_pages": "1706.03762:8",
        "supporting_passage": "During training, we employed label smoothing of value ϵls = 0.1 [36]. This hurts perplexity, as the model learns to be more unsure, but improves accuracy and BLEU score.",
        "reference_answer": "Using label smoothing of 0.1 hurts perplexity because the model becomes more uncertain, but it improves accuracy and BLEU score.",
    },

    # =========================================================================
    # PAPER 2: 1810.04805 — BERT
    # =========================================================================
    {
        "question_id": "Q09",
        "split": "dev",
        "question": "Why is unidirectional pre-training in models like OpenAI GPT harmful for token-level tasks such as question answering?",
        "relevant_paper_ids": "1810.04805",
        "relevant_pages": "1810.04805:1",
        "supporting_passage": "For example, in OpenAI GPT, the authors use a left-to- right architecture, where every token can only at- tend to previous tokens in the self-attention layers of the Transformer (Vaswani et al., 2017). Such re- strictions are sub-optimal for sentence-level tasks, and could be very harmful when applying ﬁne- tuning based approaches to token-level tasks such as question answering, where it is crucial to incor- porate context from both directions.",
        "reference_answer": "In unidirectional left-to-right models, each token can only attend to previous tokens, which is harmful for token-level tasks like question answering that require context from both directions.",
    },
    {
        "question_id": "Q10",
        "split": "dev",
        "question": "How does BERT differentiate between sentence A and sentence B when packing a sentence pair into one sequence?",
        "relevant_paper_ids": "1810.04805",
        "relevant_pages": "1810.04805:4",
        "supporting_passage": "Sentence pairs are packed together into a single sequence. We differentiate the sentences in two ways. First, we separate them with a special token ([SEP]). Second, we add a learned embed- ding to every token indicating whether it belongs to sentence A or sentence B.",
        "reference_answer": "BERT separates the two sentences with a special [SEP] token and adds a learned segment embedding to every token indicating whether it belongs to sentence A or sentence B.",
    },
    {
        "question_id": "Q11",
        "split": "dev",
        "question": "Why is it critical to pre-train BERT on a document-level corpus rather than a shuffled sentence-level corpus?",
        "relevant_paper_ids": "1810.04805",
        "relevant_pages": "1810.04805:5",
        "supporting_passage": "For the pre-training corpus we use the BooksCorpus (800M words) (Zhu et al., 2015) and English Wikipedia (2,500M words). For Wikipedia we extract only the text passages and ignore lists, tables, and headers. It is criti- cal to use a document-level corpus rather than a shufﬂed sentence-level corpus such as the Billion Word Benchmark (Chelba et al., 2013) in order to extract long contiguous sequences.",
        "reference_answer": "A document-level corpus is essential so BERT can extract long contiguous sequences for pre-training, which is not possible with a shuffled sentence-level corpus.",
    },
    {
        "question_id": "Q12",
        "split": "test",
        "question": "How does BERT mitigate the pre-training and fine-tuning mismatch caused by the [MASK] token?",
        "relevant_paper_ids": "1810.04805",
        "relevant_pages": "1810.04805:4",
        "supporting_passage": "If the i-th token is chosen, we replace the i-th token with (1) the [MASK] token 80% of the time (2) a random token 10% of the time (3) the unchanged i-th token 10% of the time.",
        "reference_answer": "For the 15% of tokens selected for prediction, BERT replaces them with [MASK] 80% of the time, a random token 10% of the time, and leaves them unchanged 10% of the time.",
    },
    {
        "question_id": "Q13",
        "split": "test",
        "question": "How are positive and negative examples constructed for BERT's Next Sentence Prediction task?",
        "relevant_paper_ids": "1810.04805",
        "relevant_pages": "1810.04805:4",
        "supporting_passage": "Speciﬁcally, when choosing the sentences A and B for each pre- training example, 50% of the time B is the actual next sentence that follows A (labeled as IsNext), and 50% of the time it is a random sentence from the corpus (labeled as NotNext).",
        "reference_answer": "In 50% of pre-training pairs, sentence B is the actual next sentence following A (IsNext), and in the other 50%, sentence B is a random sentence from the corpus (NotNext).",
    },
    {
        "question_id": "Q14",
        "split": "test",
        "question": "How does BERT adapt its SQuAD v1.1 architecture to handle unanswerable questions in SQuAD v2.0?",
        "relevant_paper_ids": "1810.04805",
        "relevant_pages": "1810.04805:7",
        "supporting_passage": "We treat ques- tions that do not have an answer as having an an- swer span with start and end at the [CLS] to- ken. The probability space for the start and end answer span positions is extended to include the position of the [CLS] token.",
        "reference_answer": "BERT extends the start and end span probability space to include the [CLS] token and treats unanswerable questions as having an answer span starting and ending at [CLS].",
    },
    {
        "question_id": "Q15",
        "split": "test",
        "question": "Why is training separate left-to-right and right-to-left language models like ELMo worse than BERT's deep bidirectional approach?",
        "relevant_paper_ids": "1810.04805",
        "relevant_pages": "1810.04805:8",
        "supporting_passage": "However: (a) this is twice as expensive as a single bidirectional model; (b) this is non-intuitive for tasks like QA, since the RTL model would not be able to condition the answer on the question; (c) this it is strictly less powerful than a deep bidirectional model, since it can use both left and right context at every layer.",
        "reference_answer": "Concatenating separate left-to-right and right-to-left models is twice as expensive, prevents the right-to-left model from conditioning answers on the question in QA, and cannot fuse both directions at every layer.",
    },
    {
        "question_id": "Q16",
        "split": "test",
        "question": "What are the two main advantages of using BERT in a feature-based approach rather than fine-tuning?",
        "relevant_paper_ids": "1810.04805",
        "relevant_pages": "1810.04805:9",
        "supporting_passage": "First, not all tasks can be easily represented by a Trans- former encoder architecture, and therefore require a task-speciﬁc model architecture to be added. Second, there are major computational beneﬁts to pre-compute an expensive representation of the training data once and then run many experiments with cheaper models on top of this representation.",
        "reference_answer": "A feature-based approach supports tasks that need a task-specific architecture beyond a Transformer encoder, and lets practitioners pre-compute expensive representations once and run many cheap experiments on top.",
    },

    # =========================================================================
    # PAPER 3: 2004.04906 — Dense Passage Retrieval (DPR)
    # =========================================================================
    {
        "question_id": "Q17",
        "split": "dev",
        "question": "Why can dense vector retrieval find relevant passages that sparse keyword methods like BM25 miss?",
        "relevant_paper_ids": "2004.04906",
        "relevant_pages": "2004.04906:1",
        "supporting_passage": "latent semantic encoding is com- plementary to sparse representations by design. For example, synonyms or paraphrases that consist of completely different tokens may still be mapped to vectors close to each other.",
        "reference_answer": "Dense semantic encodings map synonyms and paraphrases with completely different tokens to nearby vectors, whereas sparse term-matching methods rely on overlapping keywords.",
    },
    {
        "question_id": "Q18",
        "split": "dev",
        "question": "What neural network architecture and output representation does DPR use for its question and passage encoders?",
        "relevant_paper_ids": "2004.04906",
        "relevant_pages": "2004.04906:3",
        "supporting_passage": "Although in principle the question and passage encoders can be implemented by any neu- ral networks, in this work we use two independent BERT (Devlin et al., 2019) networks (base, un- cased) and take the representation at the [CLS] token as the output, so d = 768.",
        "reference_answer": "DPR uses two independent uncased BERT-base networks for the question and passage encoders, taking the 768-dimensional [CLS] token representation as the output.",
    },
    {
        "question_id": "Q19",
        "split": "dev",
        "question": "How does DPR's in-batch negatives trick increase the number of training pairs per mini-batch?",
        "relevant_paper_ids": "2004.04906",
        "relevant_pages": "2004.04906:3",
        "supporting_passage": "Let Q and P be the (B×d) matrix of question and passage embeddings in a batch of size B. S = QPT is a (B × B) ma- trix of similarity scores, where each row of which corresponds to a question, paired with B passages. In this way, we reuse computation and effectively train on B2 (qi, pj) question/passage pairs in each batch.",
        "reference_answer": "By multiplying the B×d question and passage embedding matrices, DPR reuses all other questions' gold passages in the batch as negatives, yielding B^2 question-passage training pairs per batch.",
    },
    {
        "question_id": "Q20",
        "split": "test",
        "question": "Why must DPR's similarity function between a question and a passage be decomposable?",
        "relevant_paper_ids": "2004.04906",
        "relevant_pages": "2004.04906:3",
        "supporting_passage": "Although more expressive model forms for measur- ing the similarity between a question and a passage do exist, such as networks consisting of multiple layers of cross attentions, the similarity function needs to be decomposable so that the represen- tations of the collection of passages can be pre- computed.",
        "reference_answer": "The similarity function must be decomposable so that embeddings for the entire passage collection can be pre-computed offline rather than running cross-attention at query time.",
    },
    {
        "question_id": "Q21",
        "split": "test",
        "question": "How are Wikipedia articles segmented and formatted when building DPR's passage index?",
        "relevant_paper_ids": "2004.04906",
        "relevant_pages": "2004.04906:4",
        "supporting_passage": "We then split each article into multiple, disjoint text blocks of 100 words as passages, serving as our basic retrieval units, following (Wang et al., 2019), which results in 21,015,324 passages in the end.5 Each passage is also prepended with the title of the Wikipedia article where the passage is from, along with an [SEP] token.",
        "reference_answer": "Each Wikipedia article is split into disjoint 100-word passages (totaling 21,015,324 passages), and each passage is prepended with its article title and an [SEP] token.",
    },
    {
        "question_id": "Q22",
        "split": "test",
        "question": "Why did DPR perform worse than BM25 on the SQuAD dataset?",
        "relevant_paper_ids": "2004.04906",
        "relevant_pages": "2004.04906:5",
        "supporting_passage": "We conjecture that the lower performance on SQuAD is due to two reasons. First, the annota- tors wrote questions after seeing the passage. As a result, there is a high lexical overlap between passages and questions, which gives BM25 a clear advantage. Second, the data was collected from only 500+ Wikipedia articles and thus the distribu- tion of training examples is extremely biased, as argued previously by Lee et al. (2019).",
        "reference_answer": "SQuAD annotators wrote questions after reading the passage, creating high lexical overlap that favors BM25, and the questions come from only 500+ Wikipedia articles, creating a biased training distribution.",
    },
    {
        "question_id": "Q23",
        "split": "test",
        "question": "How does adding BM25 hard negatives affect DPR's in-batch negative training?",
        "relevant_paper_ids": "2004.04906",
        "relevant_pages": "2004.04906:6",
        "supporting_passage": "Finally, we explore in-batch negative training with additional “hard” negative passages that have high BM25 scores given the question, but do not contain the answer string (the bottom block). These additional passages are used as negative passages for all questions in the same batch. We ﬁnd that adding a single BM25 negative passage improves the result substantially while adding two does not help further.",
        "reference_answer": "Adding one high-scoring BM25 negative passage that lacks the answer substantially improves DPR's retrieval accuracy, whereas adding a second BM25 negative yields no further gain.",
    },
    {
        "question_id": "Q24",
        "split": "test",
        "question": "How do DPR and Lucene-BM25 compare in query throughput versus index-building time?",
        "relevant_paper_ids": "2004.04906",
        "relevant_pages": "2004.04906:7",
        "supporting_passage": "With the help of FAISS in-memory index for real-valued vectors10, DPR can be made incredibly efﬁcient, processing 995.0 questions per second, returning top 100 pas- sages per question. In contrast, BM25/Lucene (im- plemented in Java, using ﬁle index) processes 23.7 questions per second per CPU thread. On the other hand, the time required for building an index for dense vectors is much longer.",
        "reference_answer": "DPR with an in-memory FAISS index processes 995 questions per second compared to 23.7 questions per second per thread for Lucene-BM25, though building the dense index takes much longer.",
    },

    # =========================================================================
    # PAPER 4: 2005.11401 — Retrieval-Augmented Generation (RAG)
    # =========================================================================
    {
        "question_id": "Q25",
        "split": "dev",
        "question": "What are the main limitations of parametric-only pre-trained language models for knowledge-intensive tasks?",
        "relevant_paper_ids": "2005.11401",
        "relevant_pages": "2005.11401:1",
        "supporting_passage": "They can do so without any access to an external memory, as a parameterized implicit knowledge base [51, 52]. While this development is exciting, such models do have down- sides: They cannot easily expand or revise their memory, can’t straightforwardly provide insight into their predictions, and may produce “hallucinations” [38].",
        "reference_answer": "Parametric-only language models cannot easily expand or revise their stored knowledge, cannot straightforwardly explain their predictions, and may produce hallucinations.",
    },
    {
        "question_id": "Q26",
        "split": "dev",
        "question": "What models serve as the parametric memory and non-parametric memory in the original RAG architecture?",
        "relevant_paper_ids": "2005.11401",
        "relevant_pages": "2005.11401:2",
        "supporting_passage": "We build RAG models where the parametric memory is a pre-trained seq2seq transformer, and the non-parametric memory is a dense vector index of Wikipedia, accessed with a pre-trained neural retriever.",
        "reference_answer": "In RAG, the parametric memory is a pre-trained seq2seq transformer (BART) and the non-parametric memory is a dense vector index of Wikipedia accessed by a neural retriever (DPR).",
    },
    {
        "question_id": "Q27",
        "split": "dev",
        "question": "Why does RAG's 'Fast Decoding' for RAG-Sequence avoid running extra forward passes for every hypothesis?",
        "relevant_paper_ids": "2005.11401",
        "relevant_pages": "2005.11401:4",
        "supporting_passage": "For more efﬁcient decoding, we can make a further approximation that pθ(y|x, zi) ≈0 where y was not generated during beam search from x, zi. This avoids the need to run additional forward passes once the candidate set Y has been generated. We refer to this decoding procedure as “Fast Decoding.”",
        "reference_answer": "Fast Decoding approximates the probability as zero for any hypothesis y that was not generated during beam search for document zi, eliminating extra forward passes.",
    },
    {
        "question_id": "Q28",
        "split": "test",
        "question": "Why can RAG generate correct open-domain QA answers even when the exact answer string is absent from all retrieved documents?",
        "relevant_paper_ids": "2005.11401",
        "relevant_pages": "2005.11401:5",
        "supporting_passage": "There are several advantages to generating answers even when it is possible to extract them. Docu- ments with clues about the answer but do not contain the answer verbatim can still contribute towards a correct answer being generated, which is not possible with standard extractive approaches, leading",
        "reference_answer": "Because RAG is generative rather than extractive, retrieved documents that contain clues without the verbatim answer can still guide the generator to produce the correct answer.",
    },
    {
        "question_id": "Q29",
        "split": "test",
        "question": "Why did RAG-Token outperform RAG-Sequence on Jeopardy question generation?",
        "relevant_paper_ids": "2005.11401",
        "relevant_pages": "2005.11401:6",
        "supporting_passage": "Jeopardy questions often contain two separate pieces of information, and RAG-Token may perform best because it can generate responses that combine content from several documents.",
        "reference_answer": "Jeopardy questions often combine two distinct facts, and RAG-Token can draw content from multiple retrieved documents within a single generated response.",
    },
    {
        "question_id": "Q30",
        "split": "test",
        "question": "On which task in the RAG retrieval ablations did BM25 outperform dense retrieval, and why?",
        "relevant_paper_ids": "2005.11401",
        "relevant_pages": "2005.11401:7",
        "supporting_passage": "For FEVER, BM25 performs best, perhaps since FEVER claims are heavily entity-centric and thus well-suited for word overlap-based retrieval. Differentiable retrieval improves results on all other tasks, especially for Open-Domain QA, where it is crucial.",
        "reference_answer": "BM25 outperformed dense retrieval on FEVER fact verification, likely because FEVER claims are heavily entity-centric and suit word-overlap matching.",
    },
    {
        "question_id": "Q31",
        "split": "test",
        "question": "How can RAG's world knowledge be updated at test time without retraining the model?",
        "relevant_paper_ids": "2005.11401",
        "relevant_pages": "2005.11401:7",
        "supporting_passage": "An advantage of non-parametric memory models like RAG is that knowledge can be easily updated at test time. Parametric-only models like T5 or BART need further training to update their behavior as the world changes. To demonstrate, we build an index using the DrQA [5] Wikipedia dump from December 2016 and compare outputs from RAG using this index to the newer index from our main results (December 2018).",
        "reference_answer": "RAG's world knowledge can be updated at test time without retraining by simply swapping or replacing its non-parametric document index (e.g., switching from a 2016 to a 2018 Wikipedia index).",
    },
    {
        "question_id": "Q32",
        "split": "test",
        "question": "What are the two interpretability and editability benefits of storing raw text in RAG's non-parametric memory?",
        "relevant_paper_ids": "2005.11401",
        "relevant_pages": "2005.11401:9",
        "supporting_passage": "A key feature of our memory is that it is comprised of raw text rather distributed representations, which makes the memory both (i) human-readable, lending a form of interpretability to our model, and (ii) human-writable, enabling us to dynamically update the model’s memory by editing the document index.",
        "reference_answer": "Because RAG's memory stores raw text rather than distributed embeddings alone, it is both human-readable for interpretability and human-writable for dynamic knowledge updates.",
    },

    # =========================================================================
    # PAPER 5: 2005.14165 — Language Models are Few-Shot Learners (GPT-3)
    # =========================================================================
    {
        "question_id": "Q33",
        "split": "dev",
        "question": "What practical limitation does task-specific fine-tuning face when applying language models to new tasks?",
        "relevant_paper_ids": "2005.14165",
        "relevant_pages": "2005.14165:3",
        "supporting_passage": "First, from a practical perspective, the need for a large dataset of labeled examples for every new task limits the applicability of language models. There exists a very wide range of possible useful language tasks, encompassing anything from correcting grammar, to generating examples of an abstract concept, to critiquing a short story.",
        "reference_answer": "Task-specific fine-tuning requires collecting a large labeled dataset for every new task, which limits language models' applicability across the wide range of possible language tasks.",
    },
    {
        "question_id": "Q34",
        "split": "dev",
        "question": "How do zero-shot, one-shot, and few-shot learning differ in the GPT-3 evaluation setup?",
        "relevant_paper_ids": "2005.14165",
        "relevant_pages": "2005.14165:5",
        "supporting_passage": "For each task, we evaluate GPT-3 under 3 conditions: (a) “few-shot learning”, or in-context learning where we allow as many demonstrations as will ﬁt into the model’s context window (typically 10 to 100), (b) “one-shot learning”, where we allow only one demonstration, and (c) “zero-shot” learning, where no demonstrations are allowed and only an instruction in natural language is given to the model.",
        "reference_answer": "Zero-shot gives only a natural language instruction with no examples, one-shot gives one demonstration, and few-shot gives as many demonstrations as fit in the context window (typically 10 to 100), all without gradient updates.",
    },
    {
        "question_id": "Q35",
        "split": "dev",
        "question": "What three steps were taken to improve the quality of Common Crawl data for training GPT-3?",
        "relevant_paper_ids": "2005.14165",
        "relevant_pages": "2005.14165:8",
        "supporting_passage": "Therefore, we took 3 steps to improve the average quality of our datasets: (1) we downloaded and ﬁltered a version of CommonCrawl based on similarity to a range of high-quality reference corpora, (2) we performed fuzzy deduplication at the document level, within and across datasets, to prevent redundancy and preserve the integrity of our held-out validation set as an accurate measure of overﬁtting, and (3) we also added known high-quality reference corpora to the training mix",
        "reference_answer": "GPT-3 filtered Common Crawl by similarity to high-quality reference corpora, applied fuzzy document-level deduplication within and across datasets, and mixed in curated high-quality datasets.",
    },
    {
        "question_id": "Q36",
        "split": "test",
        "question": "What architectural difference does GPT-3 introduce compared to GPT-2?",
        "relevant_paper_ids": "2005.14165",
        "relevant_pages": "2005.14165:8",
        "supporting_passage": "We use the same model and architecture as GPT-2 [RWC+19], including the modiﬁed initialization, pre-normalization, and reversible tokenization described therein, with the exception that we use alternating dense and locally banded sparse attention patterns in the layers of the transformer, similar to the Sparse Transformer [CGRS19].",
        "reference_answer": "GPT-3 uses the same architecture as GPT-2 except that it alternates dense and locally banded sparse attention patterns across its transformer layers.",
    },
    {
        "question_id": "Q37",
        "split": "test",
        "question": "Why did GPT-3 intentionally sample higher-quality datasets more frequently than their raw size proportion during training?",
        "relevant_paper_ids": "2005.14165",
        "relevant_pages": "2005.14165:8",
        "supporting_passage": "Note that during training, datasets are not sampled in proportion to their size, but rather datasets we view as higher-quality are sampled more frequently, such that CommonCrawl and Books2 datasets are sampled less than once during training, but the other datasets are sampled 2-3 times. This essentially accepts a small amount of overﬁtting in exchange for higher quality training data.",
        "reference_answer": "Higher-quality datasets were sampled 2-3 times while Common Crawl and Books2 were sampled less than once, trading a small amount of overfitting for higher average training data quality.",
    },
    {
        "question_id": "Q38",
        "split": "test",
        "question": "Why were four Wikipedia-based language modeling benchmarks omitted when evaluating GPT-3 on Penn Tree Bank?",
        "relevant_paper_ids": "2005.14165",
        "relevant_pages": "2005.14165:11",
        "supporting_passage": "We omit the 4 Wikipedia-related tasks in that work because they are entirely contained in our training data, and we also omit the one-billion word benchmark due to a high fraction of the dataset being contained in our training set. PTB escapes these issues due to predating the modern internet.",
        "reference_answer": "The Wikipedia tasks and One-Billion Word Benchmark were omitted due to heavy overlap with GPT-3's training data, whereas Penn Tree Bank predates the modern internet.",
    },
    {
        "question_id": "Q39",
        "split": "test",
        "question": "How did few-shot framing improve GPT-3's accuracy on the LAMBADA dataset compared to zero-shot?",
        "relevant_paper_ids": "2005.14165",
        "relevant_pages": "2005.14165:12",
        "supporting_passage": "The few-shot setting instead allows us to “frame” the task as a cloze-test and allows the language model to infer from examples that a completion of exactly one word is desired.",
        "reference_answer": "Few-shot framing presents LAMBADA as a fill-in-the-blank cloze test, helping GPT-3 infer from examples that it should predict a single final word rather than a multi-word continuation.",
    },
    {
        "question_id": "Q40",
        "split": "test",
        "question": "What does 'closed-book' evaluation mean in GPT-3's TriviaQA, WebQuestions, and Natural Questions experiments?",
        "relevant_paper_ids": "2005.14165",
        "relevant_pages": "2005.14165:13",
        "supporting_passage": "Note that in addition to all results being in the closed-book setting, our use of few-shot, one-shot, and zero-shot evaluations represent an even stricter setting than previous closed-book QA work: in addition to external content not being allowed, ﬁne-tuning on the Q&A dataset itself is also not permitted.",
        "reference_answer": "Closed-book evaluation means the model must answer factual questions using only its internal parameters without retrieving external passages, and GPT-3's setting also forbids fine-tuning on the QA dataset.",
    },

    # =========================================================================
    # PAPER 6: 2106.09685 — LoRA
    # =========================================================================
    {
        "question_id": "Q41",
        "split": "dev",
        "question": "Why do adapter layers introduce extra inference latency in online serving with small batch sizes?",
        "relevant_paper_ids": "2106.09685",
        "relevant_pages": "2106.09685:3",
        "supporting_passage": "However, large neural networks rely on hardware parallelism to keep the latency low, and adapter layers have to be processed sequentially. This makes a difference in the online inference setting where the batch size is typically as small as one.",
        "reference_answer": "Adapter layers add sequential depth that cannot be parallelized away, which noticeably increases latency during online inference when the batch size is as small as one.",
    },
    {
        "question_id": "Q42",
        "split": "dev",
        "question": "How does LoRA initialize matrices A and B so that the adapted model starts identical to the pre-trained model?",
        "relevant_paper_ids": "2106.09685",
        "relevant_pages": "2106.09685:4",
        "supporting_passage": "We use a random Gaussian initialization for A and zero for B, so ∆W = BA is zero at the beginning of training.",
        "reference_answer": "LoRA initializes matrix A with random Gaussian values and matrix B with zeros, ensuring that the weight update BA equals zero at the start of training.",
    },
    {
        "question_id": "Q43",
        "split": "dev",
        "question": "Why does LoRA introduce zero additional inference latency when deployed in production?",
        "relevant_paper_ids": "2106.09685",
        "relevant_pages": "2106.09685:4",
        "supporting_passage": "When deployed in production, we can explicitly compute and store W = W0 + BA and perform inference as usual. Note that both W0 and BA are in Rd×k. When we need to switch to another downstream task, we can recover W0 by subtracting BA and then adding a different B′A′, a quick operation with very little memory overhead.",
        "reference_answer": "At deployment, the learned low-rank product BA can be explicitly merged into the frozen pre-trained weights W0 as W = W0 + BA, adding no extra layers or inference latency.",
    },
    {
        "question_id": "Q44",
        "split": "test",
        "question": "What are the two main drawbacks of prefix tuning compared to LoRA?",
        "relevant_paper_ids": "2106.09685",
        "relevant_pages": "2106.09685:3",
        "supporting_passage": "We observe that preﬁx tuning is difﬁcult to optimize and that its performance changes non-monotonically in trainable parameters, conﬁrming similar observations in the original paper. More fundamentally, reserving a part of the sequence length for adaptation necessarily reduces the sequence length available to process a downstream task",
        "reference_answer": "Prefix tuning is difficult to optimize with non-monotonic performance as parameters grow, and reserving prompt tokens for adaptation reduces the sequence length available for the downstream task.",
    },
    {
        "question_id": "Q45",
        "split": "test",
        "question": "Which weight matrices in the Transformer did the LoRA authors adapt, and which modules did they freeze?",
        "relevant_paper_ids": "2106.09685",
        "relevant_pages": "2106.09685:5",
        "supporting_passage": "We limit our study to only adapting the attention weights for downstream tasks and freeze the MLP modules (so they are not trained in downstream tasks) both for simplicity and parameter-efﬁciency.",
        "reference_answer": "For simplicity and parameter efficiency, LoRA adapts only the self-attention weight matrices while keeping the MLP modules frozen.",
    },
    {
        "question_id": "Q46",
        "split": "test",
        "question": "How much does LoRA reduce VRAM usage and checkpoint size when fine-tuning GPT-3 175B?",
        "relevant_paper_ids": "2106.09685",
        "relevant_pages": "2106.09685:5",
        "supporting_passage": "On GPT-3 175B, we reduce the VRAM consumption during training from 1.2TB to 350GB. With r = 4 and only the query and value projection matrices being adapted, the checkpoint size is reduced by roughly 10,000× (from 350GB to 35MB)4.",
        "reference_answer": "On GPT-3 175B, LoRA reduces training VRAM from 1.2TB to 350GB, and with rank r=4 on query and value projections it shrinks the checkpoint size by about 10,000x from 350GB to 35MB.",
    },
    {
        "question_id": "Q47",
        "split": "test",
        "question": "What is one practical limitation of merging LoRA weights into the base model during batched inference?",
        "relevant_paper_ids": "2106.09685",
        "relevant_pages": "2106.09685:5",
        "supporting_passage": "For example, it is not straightforward to batch inputs to different tasks with different A and B in a single forward pass, if one chooses to absorb A and B into W to eliminate additional inference latency.",
        "reference_answer": "If A and B are merged into W to eliminate inference latency, it is not straightforward to batch requests from different tasks using different LoRA adapters in a single forward pass.",
    },
    {
        "question_id": "Q48",
        "split": "test",
        "question": "Under a fixed parameter budget of 18M parameters on GPT-3, is it better to adapt one attention weight matrix with higher rank or both Wq and Wv with lower rank?",
        "relevant_paper_ids": "2106.09685",
        "relevant_pages": "2106.09685:10",
        "supporting_passage": "Note that putting all the parameters in ∆Wq or ∆Wk results in signiﬁcantly lower performance, while adapting both Wq and Wv yields the best result. This suggests that even a rank of four captures enough information in ∆W such that it is preferable to adapt more weight matrices than adapting a single type of weights with a larger rank.",
        "reference_answer": "Adapting both Wq and Wv with a smaller rank (r=4) outperforms putting the entire parameter budget into a single matrix type with a larger rank.",
    },

    # =========================================================================
    # PAPER 7: 2201.11990 — Megatron-Turing NLG 530B (MT-NLG)
    # =========================================================================
    {
        "question_id": "Q49",
        "split": "dev",
        "question": "How does gradient accumulation reduce peak activation memory when training a massive model like MT-NLG 530B?",
        "relevant_paper_ids": "2201.11990",
        "relevant_pages": "2201.11990:4",
        "supporting_passage": "Gradient accumulation is a strategy in which the full training batch is split into micro-batches that are processed in sequence and their resulting gradients are accumulated before updating the model weights. After computing the gradient for a micro-batch, the associated activations can be freed. As a result, the training batch size can scale without increasing the peak resident activation memory.",
        "reference_answer": "Gradient accumulation splits a large batch into sequential micro-batches and frees each micro-batch's activations after computing its gradients, allowing large effective batch sizes without raising peak activation memory.",
    },
    {
        "question_id": "Q50",
        "split": "dev",
        "question": "Why is tensor model parallelism best kept within a single DGX server?",
        "relevant_paper_ids": "2201.11990",
        "relevant_pages": "2201.11990:5",
        "supporting_passage": "Tensor parallelism introduces additional communication of activations in each forward and backward propagation. Therefore, tensor parallelism requires high communication bandwidth to be ef- ﬁcient and is best kept within a single DGX sever where high bandwidth NVLink is available.",
        "reference_answer": "Tensor parallelism communicates activations during every forward and backward pass, so it needs the high-bandwidth NVLink available within a single DGX server.",
    },
    {
        "question_id": "Q51",
        "split": "dev",
        "question": "How does MT-NLG combine DeepSpeed and Megatron in its 3D parallelism setup?",
        "relevant_paper_ids": "2201.11990",
        "relevant_pages": "2201.11990:6",
        "supporting_passage": "Our system software stack combines pipeline parallelism and data parallelism from DeepSpeed with tensor- slicing from Megatron to create a ﬂexible 3D-parallelism implementation.",
        "reference_answer": "MT-NLG combines pipeline parallelism and data parallelism from DeepSpeed with tensor-slicing model parallelism from Megatron to form 3D parallelism.",
    },
    {
        "question_id": "Q52",
        "split": "test",
        "question": "What is the key benefit of using the 1F1B pipeline schedule in pipeline model parallelism?",
        "relevant_paper_ids": "2201.11990",
        "relevant_pages": "2201.11990:5",
        "supporting_passage": "We use a 1F1B pipeline schedule [42] that alternates forward and backward propagations. A key beneﬁt of 1F1B is that the number of micro-batches in ﬂight is bounded by the number of pipeline stages, as opposed to the total number of micro-batches in a full training batch.",
        "reference_answer": "The 1F1B schedule alternates forward and backward passes so the number of in-flight micro-batches (and stored activations) is bounded by the number of pipeline stages rather than the total micro-batches in a batch.",
    },
    {
        "question_id": "Q53",
        "split": "test",
        "question": "Why can pipeline parallelism stages be scheduled across multiple nodes in MT-NLG's topology-aware 3D mapping?",
        "relevant_paper_ids": "2201.11990",
        "relevant_pages": "2201.11990:7",
        "supporting_passage": "When possible, data parallel workers are also placed within a node to accelerate gradient communications. Otherwise, data parallel workers are mapped to nearby nodes when possible. Pipeline parallelism has the lowest communication volume, and so we can schedule pipeline stages across nodes without being limited by the communication bandwidth.",
        "reference_answer": "Pipeline parallelism has the lowest communication volume of the three parallelism strategies, so its stages can be scheduled across nodes without being bottlenecked by inter-node bandwidth.",
    },
    {
        "question_id": "Q54",
        "split": "test",
        "question": "How did MT-NLG perform fuzzy document deduplication across its training datasets?",
        "relevant_paper_ids": "2201.11990",
        "relevant_pages": "2201.11990:9",
        "supporting_passage": "We used a hashing vectorizer with 1,048,576 features to vectorize documents (HashingVectorizer from scikit-learn4), calculated min-hashes of the vectorized documents (using datasketch5), and performed Locality Sensitive Hashing (LSH) through datasketch on all min- hashes in order to identify potential duplicates.",
        "reference_answer": "MT-NLG vectorized documents with a 1,048,576-feature HashingVectorizer, computed min-hashes, and used Locality Sensitive Hashing (LSH) to group and deduplicate near-duplicate documents.",
    },
    {
        "question_id": "Q55",
        "split": "test",
        "question": "What Adam optimizer hyperparameters and weight decay did MT-NLG use during training?",
        "relevant_paper_ids": "2201.11990",
        "relevant_pages": "2201.11990:10",
        "supporting_passage": "We used Adam optimizer with β1 = 0.9, β2 = 0.95, and ϵ = 10−8. We clipped the gradient norm at 1.0 and used a weight decay of 0.1.",
        "reference_answer": "MT-NLG used the Adam optimizer with beta1=0.9, beta2=0.95, epsilon=1e-8, gradient norm clipping at 1.0, and weight decay of 0.1.",
    },
    {
        "question_id": "Q56",
        "split": "test",
        "question": "Why did BoolQ scores improve sharply from zero-shot to few-shot for MT-NLG while RACE-h did not?",
        "relevant_paper_ids": "2201.11990",
        "relevant_pages": "2201.11990:14",
        "supporting_passage": "This is likely due to the fact that BoolQ’s prompt/answer pairs have a more structured format (single-word, boolean answers) which the model can only learn through few-shot context, whereas RACE-h answers are already fairly close to natural sentences and the model beneﬁts comparatively less from seeing examples.",
        "reference_answer": "BoolQ uses a structured single-word boolean answer format that the model learns from few-shot examples, whereas RACE-h answers resemble natural sentences so extra examples help less.",
    },

    # =========================================================================
    # PAPER 8: 2210.03629 — ReAct
    # =========================================================================
    {
        "question_id": "Q57",
        "split": "dev",
        "question": "What weakness of Chain-of-Thought (CoT) prompting does ReAct aim to overcome?",
        "relevant_paper_ids": "2210.03629",
        "relevant_pages": "2210.03629:2",
        "supporting_passage": "However, this “chain-of-thought” reasoning is a static black box, in that the model uses its own internal representations to generate thoughts and is not grounded in the external world, which limits its ability to reason reactively or update its knowledge. This can lead to issues like fact hallucination and error propagation over the reasoning process (Figure 1 (1b)).",
        "reference_answer": "Chain-of-Thought is a static black box relying only on internal representations without external grounding, which causes fact hallucination and error propagation; ReAct overcomes this by interleaving reasoning with external actions.",
    },
    {
        "question_id": "Q58",
        "split": "dev",
        "question": "How does ReAct formalize adding verbal reasoning into an agent's action space?",
        "relevant_paper_ids": "2210.03629",
        "relevant_pages": "2210.03629:3",
        "supporting_passage": "The idea of ReAct is simple: we augment the agent’s action space to ˆ A = A ∪L, where L is the space of language. An action ˆat ∈L in the language space, which we will refer to as a thought or a reasoning trace, does not affect the external environment, thus leading to no observation feedback.",
        "reference_answer": "ReAct augments the agent's action space with the space of natural language L; language actions (thoughts) do not alter the external environment but update the agent's context to guide future reasoning and actions.",
    },
    {
        "question_id": "Q59",
        "split": "dev",
        "question": "What three actions are available in ReAct's Wikipedia web API for HotpotQA and FEVER?",
        "relevant_paper_ids": "2210.03629",
        "relevant_pages": "2210.03629:4",
        "supporting_passage": "We design a simple Wikipedia web API with three types of actions to support interactive information retrieval: (1) search[entity], which returns the ﬁrst 5 sentences from the corresponding entity wiki page if it exists, or else suggests top-5 similar entities from the Wikipedia search engine, (2) lookup[string], which would return the next sentence in the page containing string, simulating Ctrl+F functionality on the browser. (3) finish[answer], which would ﬁnish the current task with answer.",
        "reference_answer": "ReAct's Wikipedia API provides search[entity] (returns first 5 sentences or top-5 similar entities), lookup[string] (Ctrl+F style next matching sentence), and finish[answer].",
    },
    {
        "question_id": "Q60",
        "split": "test",
        "question": "How do the hybrid strategies ReAct->CoT-SC and CoT-SC->ReAct decide when to switch methods?",
        "relevant_paper_ids": "2210.03629",
        "relevant_pages": "2210.03629:5",
        "supporting_passage": "A) ReAct →CoT-SC: when ReAct fails to return an answer within given steps, back off to CoT-SC. We set 7 and 5 steps for HotpotQA and FEVER respectively as we ﬁnd more steps will not improve ReAct performance3. B) CoT-SC →ReAct: when the majority answer among n CoT-SC samples occurs less than n/2 times (i.e. internal knowledge might not support the task conﬁdently), back off to ReAct.",
        "reference_answer": "ReAct->CoT-SC backs off to CoT-SC if ReAct does not finish within 7 steps (HotpotQA) or 5 steps (FEVER), while CoT-SC->ReAct backs off to ReAct when the CoT-SC majority answer appears in fewer than half of the samples.",
    },
    {
        "question_id": "Q61",
        "split": "test",
        "question": "What are the two main failure modes observed for ReAct on HotpotQA compared to CoT's hallucination problem?",
        "relevant_paper_ids": "2210.03629",
        "relevant_pages": "2210.03629:6",
        "supporting_passage": "we note that there is one frequent error pattern speciﬁc to ReAct, in which the model repetitively generates the previous thoughts and actions, and we categorize it as part of “reasoning error” as the model fails to reason about what the proper next action to take and jump out of the loop4. C) For ReAct, successfully retrieving informative knowledge via search is critical. Non- informative search, which counts for 23% of the error cases, derails the model reasoning",
        "reference_answer": "While CoT suffers heavily from hallucinations, ReAct's main failures are reasoning errors (47%, such as getting stuck in repetitive thought-action loops) and non-informative search results (23%).",
    },
    {
        "question_id": "Q62",
        "split": "test",
        "question": "What happened when smaller PaLM-8B and PaLM-62B models were fine-tuned on ReAct trajectories versus prompted?",
        "relevant_paper_ids": "2210.03629",
        "relevant_pages": "2210.03629:6",
        "supporting_passage": "With PaLM-8/62B, prompting ReAct performs worst among four methods due to the difﬁculty to learn both reasoning and acting from in-context examples. However, when ﬁnetuned with just 3,000 examples, ReAct becomes the best method among the four, with PaLM-8B ﬁnetuned ReAct outperforming all PaLM-62B prompting methods, and PaLM-62B ﬁnetuned ReAct outperforming all 540B prompting methods.",
        "reference_answer": "With prompting alone, ReAct performed worst on PaLM-8B/62B, but after fine-tuning on 3,000 trajectories, ReAct became the best method, with 62B fine-tuned ReAct beating all 540B prompting baselines.",
    },
    {
        "question_id": "Q63",
        "split": "test",
        "question": "Why did ReAct outperform Inner Monologue (ReAct-IM) on ALFWorld?",
        "relevant_paper_ids": "2210.03629",
        "relevant_pages": "2210.03629:8",
        "supporting_passage": "Qualitatively, we observed that ReAct-IM often made mistakes in identifying when subgoals were ﬁnished, or what the next subgoal should be, due to a lack of high- level goal decomposition. Additionally, many ReAct-IM trajectories struggled to determine where an item would likely be within the ALFWorld environment, due to a lack of commonsense reasoning.",
        "reference_answer": "ReAct-IM lacked high-level goal decomposition and commonsense reasoning, causing mistakes in tracking completed subgoals and locating household items, whereas ReAct's flexible sparse thoughts handled both.",
    },
    {
        "question_id": "Q64",
        "split": "test",
        "question": "How does ReAct differ from WebGPT in how it learns to interact with external environments?",
        "relevant_paper_ids": "2210.03629",
        "relevant_pages": "2210.03629:9",
        "supporting_passage": "In comparison to ReAct, WebGPT does not explicitly model the thinking and reasoning procedure, instead rely on expensive human feedback for reinforcement learning.",
        "reference_answer": "WebGPT does not explicitly model verbal reasoning and relies on expensive human feedback with reinforcement learning, whereas ReAct only needs natural language descriptions of reasoning traces.",
    },

    # =========================================================================
    # PAPER 9: 2305.14314 — QLoRA
    # =========================================================================
    {
        "question_id": "Q65",
        "split": "dev",
        "question": "What are the three core memory-saving innovations introduced by QLoRA?",
        "relevant_paper_ids": "2305.14314",
        "relevant_pages": "2305.14314:1",
        "supporting_passage": "QLORA introduces a number of innovations to save memory without sacrificing performance: (a) 4-bit NormalFloat (NF4), a new data type that is information theoretically optimal for normally distributed weights (b) Double Quantization to reduce the average memory footprint by quantizing the quantization constants, and (c) Paged Optimizers to manage memory spikes.",
        "reference_answer": "QLoRA introduces 4-bit NormalFloat (NF4) quantization, Double Quantization to compress quantization constants, and Paged Optimizers to handle memory spikes.",
    },
    {
        "question_id": "Q66",
        "split": "dev",
        "question": "Why does block-wise quantization chunk tensors into blocks instead of using a single global quantization constant?",
        "relevant_paper_ids": "2305.14314",
        "relevant_pages": "2305.14314:3",
        "supporting_passage": "The problem with this approach is that if a large magnitude value (i.e., an outlier) occurs in the input tensor, then the quantization bins—certain bit combinations—are not utilized well with few or no numbers quantized in some bins. To prevent the outlier issue, a common approach is to chunk the input tensor into blocks that are independently quantized, each with their own quantization constant c.",
        "reference_answer": "A single outlier value stretches the global range and leaves many quantization bins underutilized; chunking into blocks with separate quantization constants isolates outliers to their own block.",
    },
    {
        "question_id": "Q67",
        "split": "dev",
        "question": "How much memory overhead per parameter does Double Quantization save when using a blocksize of 64?",
        "relevant_paper_ids": "2305.14314",
        "relevant_pages": "2305.14314:5",
        "supporting_passage": "On average, for a blocksize of 64, this quantization reduces the memory footprint per parameter from 32/64 = 0.5 bits, to 8/64 + 32/(64 · 256) = 0.127 bits, a reduction of 0.373 bits per parameter.",
        "reference_answer": "For a blocksize of 64, Double Quantization reduces the quantization-constant overhead from 0.5 bits to 0.127 bits per parameter, saving 0.373 bits per parameter.",
    },
    {
        "question_id": "Q68",
        "split": "test",
        "question": "What two data types does QLoRA use for storage versus computation during forward and backward passes?",
        "relevant_paper_ids": "2305.14314",
        "relevant_pages": "2305.14314:4",
        "supporting_passage": "QLORA has one low-precision storage data type, in our case usually 4-bit, and one computation data type that is usually BFloat16. In practice, this means whenever a QLORA weight tensor is used, we dequantize the tensor to BFloat16, and then perform a matrix multiplication in 16-bit.",
        "reference_answer": "QLoRA stores base weights in 4-bit (NormalFloat4) and dequantizes them on the fly to 16-bit BFloat16 for matrix multiplication during forward and backward passes.",
    },
    {
        "question_id": "Q69",
        "split": "test",
        "question": "How does QLoRA ensure an exact representation of zero in its 4-bit NormalFloat (NF4) data type?",
        "relevant_paper_ids": "2305.14314",
        "relevant_pages": "2305.14314:5",
        "supporting_passage": "ensure a discrete zeropoint of 0 and to use all 2k bits for a k-bit datatype, we create an asymmetric data type by estimating the quantiles qi of two ranges qi: 2k−1 for the negative part and 2k−1 + 1 for the positive part and then we unify these sets of qi and remove one of the two zeros that occurs in both sets.",
        "reference_answer": "NF4 creates an asymmetric data type by computing quantiles separately for negative and positive ranges (both including 0) and merging them while removing the duplicate zero.",
    },
    {
        "question_id": "Q70",
        "split": "test",
        "question": "How do QLoRA's Paged Optimizers prevent out-of-memory errors during long-sequence mini-batches?",
        "relevant_paper_ids": "2305.14314",
        "relevant_pages": "2305.14314:5",
        "supporting_passage": "We use this feature to allocate paged memory for the optimizer states which are then automatically evicted to CPU RAM when the GPU runs out-of-memory and paged back into GPU memory when the memory is needed in the optimizer update step.",
        "reference_answer": "Paged Optimizers use NVIDIA unified memory to automatically evict optimizer states to CPU RAM during GPU memory spikes and page them back for the optimizer update step.",
    },
    {
        "question_id": "Q71",
        "split": "test",
        "question": "Which LoRA hyperparameter was found to be most critical for QLoRA to match 16-bit full fine-tuning performance?",
        "relevant_paper_ids": "2305.14314",
        "relevant_pages": "2305.14314:6",
        "supporting_passage": "As shown in Figure 2 for LLaMA 7B finetuning on Alpaca, we find that the most critical LoRA hyper- parameter is how many LoRA adapters are used in total and that LoRA on all linear transformer block layers are required to match full finetuning perfor- mance. Other LoRA hyperparameters, such as the projection dimension r, do not affect performance (see Appendix A).",
        "reference_answer": "Applying LoRA adapters to all linear transformer block layers—rather than just query and value projections or tuning rank r—is the most critical factor for matching 16-bit full fine-tuning.",
    },
    {
        "question_id": "Q72",
        "split": "test",
        "question": "What did the QLoRA study conclude about dataset size versus dataset quality for instruction tuning chatbots?",
        "relevant_paper_ids": "2305.14314",
        "relevant_pages": "2305.14314:2",
        "supporting_passage": "First, we find that data quality is far more important than dataset size, e.g., a 9k sample dataset (OASST1) outperformed a 450k sample dataset (FLAN v2, subsampled) on chatbot performance, even when both are meant to support instruction following generalization.",
        "reference_answer": "Data quality matters far more than dataset size for chatbot instruction tuning: a 9k-sample high-quality dataset (OASST1) outperformed a 450k-sample FLAN v2 dataset on chatbot benchmarks.",
    },

    # =========================================================================
    # PAPER 10: 2312.10997 — RAG for LLMs: A Survey
    # =========================================================================
    {
        "question_id": "Q73",
        "split": "dev",
        "question": "What are the three main drawbacks of Naive RAG identified in the RAG survey?",
        "relevant_paper_ids": "2312.10997",
        "relevant_pages": "2312.10997:3",
        "supporting_passage": "However, Naive RAG encounters notable drawbacks: Retrieval Challenges. The retrieval phase often struggles with precision and recall, leading to the selection of misaligned or irrelevant chunks, and the missing of crucial information. Generation Difficulties. In generating responses, the model may face the issue of hallucination, where it produces con- tent not supported by the retrieved context.",
        "reference_answer": "Naive RAG suffers from retrieval challenges (low precision/recall, missing crucial info), generation difficulties (hallucinations, toxicity/bias), and augmentation hurdles (redundancy and incoherent synthesis).",
    },
    {
        "question_id": "Q74",
        "split": "dev",
        "question": "What is the 'Lost in the middle' problem in RAG generation, and how does reranking help address it?",
        "relevant_paper_ids": "2312.10997",
        "relevant_pages": "2312.10997:10",
        "supporting_passage": "Like humans, LLM tends to only focus on the beginning and end of long texts, while forgetting the middle portion. Therefore, in the RAG system, we typically need to further process the retrieved content. 1) Reranking: Reranking fundamentally reorders document chunks to highlight the most pertinent results first, effectively reducing the overall document pool",
        "reference_answer": "LLMs tend to focus on the beginning and end of long prompts while ignoring the middle; reranking reorders chunks so the most relevant evidence is prioritized and the context pool is narrowed.",
    },
    {
        "question_id": "Q75",
        "split": "dev",
        "question": "How does HyDE (Hypothetical Document Embeddings) improve query transformation in RAG?",
        "relevant_paper_ids": "2312.10997",
        "relevant_pages": "2312.10997:9",
        "supporting_passage": "HyDE [11] construct hypothet- ical documents (assumed answers to the original query). It focuses on embedding similarity from answer to answer rather than seeking embedding similarity for the problem or query.",
        "reference_answer": "HyDE uses an LLM to generate a hypothetical answer document for the query and searches by answer-to-answer embedding similarity instead of query-to-document similarity.",
    },
    {
        "question_id": "Q76",
        "split": "test",
        "question": "How does RAG-Fusion in Modular RAG overcome the limitations of single-query vector search?",
        "relevant_paper_ids": "2312.10997",
        "relevant_pages": "2312.10997:4",
        "supporting_passage": "RAG- Fusion addresses traditional search limitations by employing a multi-query strategy that expands user queries into diverse perspectives, utilizing parallel vector searches and intelligent re-ranking to uncover both explicit and transformative knowl- edge [16].",
        "reference_answer": "RAG-Fusion expands the user query into multiple diverse perspectives, runs parallel vector searches, and applies intelligent re-ranking to surface more relevant knowledge.",
    },
    {
        "question_id": "Q77",
        "split": "test",
        "question": "What trade-off exists between RAG and fine-tuning when knowledge changes frequently versus when specific output styles are needed?",
        "relevant_paper_ids": "2312.10997",
        "relevant_pages": "2312.10997:5",
        "supporting_passage": "RAG excels in dynamic environments by offering real- time knowledge updates and effective utilization of external knowledge sources with high interpretability. However, it comes with higher latency and ethical considerations regarding data retrieval. On the other hand, FT is more static, requiring retraining for updates but enabling deep customization of the model’s behavior and style.",
        "reference_answer": "RAG excels in dynamic environments needing real-time knowledge updates and interpretability, whereas fine-tuning is static (requiring retraining to update facts) but excels at customizing model behavior, structure, and style.",
    },
    {
        "question_id": "Q78",
        "split": "test",
        "question": "Why does handling semi-structured PDF data with tables pose challenges for conventional RAG systems?",
        "relevant_paper_ids": "2312.10997",
        "relevant_pages": "2312.10997:7",
        "supporting_passage": "Firstly, text splitting processes may inadvertently separate tables, leading to data corruption during retrieval. Secondly, incorporating tables into the data can complicate semantic similarity searches.",
        "reference_answer": "Text chunking can split tables apart and corrupt their structure, and mixing tables into plain text complicates semantic similarity search.",
    },
    {
        "question_id": "Q79",
        "split": "test",
        "question": "How does the Small2Big chunking strategy balance retrieval precision with sufficient LLM context?",
        "relevant_paper_ids": "2312.10997",
        "relevant_pages": "2312.10997:8",
        "supporting_passage": "Therefore, methods like Small2Big have been proposed, where sentences (small) are used as the retrieval unit, and the preceding and following sentences are provided as (big) context to LLMs [90].",
        "reference_answer": "Small2Big uses individual sentences as the fine-grained retrieval unit for precision, then expands each hit with its preceding and following sentences as larger context for the LLM.",
    },
    {
        "question_id": "Q80",
        "split": "test",
        "question": "How do sparse retrieval models like BM25 complement dense vector retrievers in hybrid RAG?",
        "relevant_paper_ids": "2312.10997",
        "relevant_pages": "2312.10997:9",
        "supporting_passage": "Specifically, it also demonstrates that sparse retrieval models can enhance the zero-shot retrieval capability of dense retrieval models and assist dense retrievers in handling queries containing rare entities, thereby improving robustness.",
        "reference_answer": "Sparse and dense retrievers capture complementary relevance signals; sparse models like BM25 improve zero-shot robustness and help dense retrievers handle queries with rare entities.",
    },
]


def normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def verify_and_build() -> None:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    # Cache normalized page text per (doc_id, page_number)
    page_cache: Dict[str, str] = {}
    for pdf in sorted(PAPERS_DIR.glob("*.pdf")):
        doc = fitz.open(str(pdf))
        for idx in range(len(doc)):
            key = f"{pdf.stem}:{idx + 1}"
            raw = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", doc[idx].get_text("text"))
            page_cache[key] = normalize_ws(raw)
        doc.close()

    verified_count = 0
    rows_out = []
    for item in CURATED_QA:
        page_key = item["relevant_pages"]
        passage_norm = normalize_ws(item["supporting_passage"])
        page_text = page_cache.get(page_key, "")
        length_ok = len(item["supporting_passage"]) <= 500
        is_verified = bool(page_text and passage_norm in page_text and length_ok)
        if is_verified:
            verified_count += 1
        else:
            print(
                f"[WARNING] {item['question_id']} failed check on {page_key} "
                f"(in_page={passage_norm in page_text}, len={len(item['supporting_passage'])})"
            )

        rows_out.append({**item, "verified": is_verified})

    out_path = EVAL_DIR / "eval_dataset.csv"
    fieldnames = [
        "question_id",
        "split",
        "question",
        "relevant_paper_ids",
        "relevant_pages",
        "supporting_passage",
        "reference_answer",
        "verified",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows_out)

    print(f"Saved {len(rows_out)} evaluation items to {out_path}")
    print(f"Verified against actual PDF pages: {verified_count}/{len(rows_out)}")


if __name__ == "__main__":
    verify_and_build()
