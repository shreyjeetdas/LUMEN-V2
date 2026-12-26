# Abstract
This fictional study evaluates Retrieval-Augmented Generation (RAG) for answering questions about a railway handbook. RAG retrieves relevant passages from an external document collection and uses them as evidence when generating an answer. The study asks whether combining keyword and semantic search improves answer accuracy compared with either method alone.
# Architecture
The RAG architecture has a retriever and a generator. The retriever looks up passages from the railway handbook. The generator reads the question and the selected passages, then writes an answer with source references. Updating the handbook index changes what the system can retrieve without retraining the generator.
# Methodology
We tested the same 100 questions against a fixed railway handbook. Two reviewers checked each answer against the handbook and resolved disagreements by discussion. We used the same generator and supplied five passages per question for each approach. BM25 keyword search favors exact terms such as station codes. Dense vector search uses semantic similarity to find paraphrases. A hybrid method combines both rankings.
# Mathematical concepts
The dense retriever measures cosine similarity by dividing the dot product of two vectors by the product of their lengths. A larger cosine score indicates closer alignment. Reciprocal rank fusion adds a contribution of 1 / (60 + rank) from each list containing the passage. Rank starts at 1. A higher placement contributes more to the combined score. This lets the hybrid method combine rankings without comparing raw keyword and vector scores.
# Experimental results
Out of 100 questions, BM25 keyword search produced 68 correct answers, dense vector search produced 74 correct answers and hybrid retrieval produced 82 correct answers. The hybrid method performed best on this test. Keyword search often located exact station codes while semantic search recovered paraphrased requests.
# Limitations
The sample contains only 100 questions and covers one railway handbook in English. The results cannot establish performance on other languages or domains. The study did not measure response latency or evaluate how often a generated citation supported the whole answer.
