<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Explanation of WWE TF-IDF RAG System</title>
    <style>
        body {
            font-family: Arial, sans-serif;
            line-height: 1.6;
            margin: 30px;
        }
        h1, h2, h3 {
            color: #2c3e50;
        }
        code {
            background-color: #f4f4f4;
            padding: 4px;
        }
    </style>
</head>
<body>

<h1>Explanation of the WWE TF-IDF RAG System Code</h1>

<p>
This document explains the complete Python code that implements a simple
offline Retrieval-Augmented Generation (RAG) system using a custom TF-IDF
algorithm. The system retrieves relevant WWE-related documents based on
user queries.
</p>

<hr>

<h2>1. Environment and Library Setup</h2>

<p>
The code starts by importing essential Python libraries required for
numerical computation, text processing, and mathematical operations.
</p>

<ul>
    <li><b>sys</b>: Used to display the Python version.</li>
    <li><b>numpy</b>: Used for vector creation, normalization, and similarity calculations.</li>
    <li><b>collections.defaultdict</b>: Used to count word and document frequencies efficiently.</li>
    <li><b>math</b>: Used to compute logarithmic values for IDF.</li>
</ul>

<p>
Printing the Python version ensures that the execution environment is known
and reproducible.
</p>

<hr>

<h2>2. SimpleTFIDF Class</h2>

<p>
The <code>SimpleTFIDF</code> class is the core of the system. It manually
implements the TF-IDF algorithm without relying on external machine learning
libraries.
</p>

<h3>2.1 Initialization</h3>

<p>
The constructor initializes:
</p>

<ul>
    <li>A list to store documents</li>
    <li>Dictionaries to map words to numeric IDs</li>
    <li>A document frequency counter</li>
    <li>The total number of documents</li>
</ul>

<hr>

<h3>2.2 Tokenization</h3>

<p>
The <code>_tokenize()</code> method converts text to lowercase and splits it
into words. This ensures consistent text processing.
</p>

<hr>

<h3>2.3 Fitting the Model</h3>

<p>
The <code>fit()</code> method performs the following steps:
</p>

<ol>
    <li>Builds a vocabulary from all documents</li>
    <li>Assigns a unique ID to each word</li>
    <li>Calculates document frequency for each word</li>
    <li>Computes TF-IDF vectors for every document</li>
    <li>Normalizes vectors to unit length</li>
</ol>

<p>
Normalization ensures fair cosine similarity comparisons between vectors.
</p>

<hr>

<h2>3. Query Processing</h2>

<p>
The <code>query()</code> method finds documents most relevant to a user query.
</p>

<ul>
    <li>The query text is converted into a TF-IDF vector</li>
    <li>The vector is normalized</li>
    <li>Cosine similarity is computed using dot product</li>
    <li>Documents are ranked based on similarity score</li>
</ul>

<p>
The top matching documents are returned as results.
</p>

<hr>

<h2>4. WWE Document Dataset</h2>

<p>
The dataset consists of short textual descriptions of WWE women wrestlers,
including their championships, achievements, and background information.
</p>

<p>
These documents act as the knowledge base for the RAG system.
</p>

<hr>

<h2>5. Answer Generation</h2>

<p>
The <code>answer_query()</code> function:
</p>

<ul>
    <li>Retrieves the most relevant documents</li>
    <li>Displays similarity scores</li>
    <li>Extracts key information using simple rule-based logic</li>
    <li>Generates a human-readable response</li>
</ul>

<p>
For comparison queries (e.g., "Becky vs Rhea"), the function provides a
basic analytical comparison based on retrieved information.
</p>

<hr>

<h2>6. Optional scikit-learn Validation</h2>

<p>
If available, the code uses <b>scikit-learn</b> to:
</p>

<ul>
    <li>Generate TF-IDF vectors using <code>TfidfVectorizer</code></li>
    <li>Compute cosine similarity using <code>cosine_similarity</code></li>
</ul>

<p>
This step validates the correctness of the custom TF-IDF implementation.
</p>

<hr>

<h2>7. Saving Results to a Text File</h2>

<p>
All query results are saved to a plain text file named
<code>wwe_rag_results.txt</code>. This file contains:
</p>

<ul>
    <li>User queries</li>
    <li>Retrieved documents</li>
    <li>Similarity scores</li>
</ul>

<p>
This text file serves as evidence of successful document retrieval.
</p>

<hr>

<h2>8. Conclusion</h2>

<p>
This project demonstrates a complete offline RAG pipeline using a custom
TF-IDF implementation. It avoids external dependencies while still providing
accurate document retrieval and similarity-based ranking.
</p>

<p>
The system is suitable for educational purposes, academic submissions,
and understanding the fundamentals of information retrieval.
</p>

</body>
</html>
