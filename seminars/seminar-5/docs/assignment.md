# Seminar 5 - Assignment

## (Basic) Small Ranked Retrieval System

Implement a (basic) small ranked retrieval system. Use CACM Document Collections. (see : <http://www.search-engines-book.com/collections/>)

Implement a ranked retrieval system to work for queries with more than one word and to return a ranked set of documents, based on a score function (e.g., you can use doc-query similarity).

Use the query set in CACM dataset. Treat the query as an information need specification. Transform it into a query that is sent to the retrieval system.

Evaluate the system.

Fille the required information in *.docs file in Sem5 folder (information specified required below).

Present 2 test data. Choose 2 of the most interesting pairs (query, results) the system obtains and present them.

**Does not apply!** If you are NOT present in class during the seminar, upload a pdf document presenting  the way you processed the data and get the results. (At least 200 words.)

## Docx Required Data

- Information about processing:
  - Preprocessing documents
  - Processing information need to get the query used for retrieval
  - How did you do the ranking? (e.g.: sum of tf of the terms in the query)
- 2 examples of:
  - query – retrieved documents - relevancy
  - P@3, P@10 , R-precision
- P@3, P@10  
  - Min , Max, Avg
- Remarks

### Sample results

```txt

 

example 

Preprocessing documents: 

 

Processing information 

 

Ranking Method 

Step 1: Calculate Term Frequency (TF)  
TF(term, document) = ... 
TF(term,query) = ... 

Step 2: Calculate Document Score 
Score(query, document) = .... 

Step 4: Rank Documents 

 

Example 1: 
Query ID:  
Query Text: …  
Query Processing:  
       - Original terms: … 
       - After preprocessing: …  
Relevance Information: Number of relevant documents: … Relevant doc IDs: …  
Retrieval Results: Total matching documents: … 
Top 3 Retrieved Documents:  
    (doc, score , relevant/non-relevant) 
     ….  
Top 10 Retrieved Documents:  
    … 
Evaluation Metrics:  
     - P@3: 1.0000 (3/3 relevant in top 3)  
     - P@10: …  
     - R-precision: … (precision at … documents)  
     - Query time: … 

 

P@3:   

Min= …  

Max= …  

Avg= … 

  P@10:  

… 

  R-precision: 

…  
```

# Indications

- data is located in [cacm](../data/cacm/); this should be Git ignored.
- I manage [pyproject.toml](../pyproject.toml), you just offer commands to install packages and manage the uv toolkit.
- helper scripts will be created under the `src` folder, and will be used in the notebook.
- you own the code; markdown cells are also handled by you, but no yapping in them
- the system is a small ranked retrieval system that complies with the assignment provided.
- a separate `plan.md` will be built as an implementation plan, designed for post-implementation.
