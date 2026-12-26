# Fraud Investigation Agent

An LLM agent that investigates a flagged payment, gathers evidence with tools, and writes a structured report. It also measures whether graph-based retrieval (GraphRAG) helps more than plain text retrieval (RAG).

Built with AI assistance.

## How it works

1. **Data:** loads IBM's synthetic anti-money-laundering transactions into SQLite. Labels go in a separate file the agent cannot open.
2. **Fraud score:** XGBoost with features computed only from earlier transactions, split by time.
3. **Agent:** a LangGraph loop with tool calling, a step limit and validated output.
4. **Retrieval:** the only difference between the two modes.
   - `rag`: TF-IDF search over laundering and benign pattern descriptions.
   - `graphrag`: analyses the payment network around the transaction, links what it finds (loops, parallel paths, shared receivers and so on) to pattern descriptions through a small knowledge graph, and returns the supporting payments.
5. **Evaluation:** balanced cases from the held-out period. Half of the legitimate ones are the model's highest-scoring false alarms.

## Run it

Quick demo on generated data:

```bash
pip install -r requirements.txt
python -m pytest -q
python -m fraud_agent.generate
python -m fraud_agent.ingest --trans data/raw/demo_Trans.csv --patterns data/raw/demo_Patterns.txt
python -m fraud_agent.model
python -m fraud_agent.evaluate cases
python -m fraud_agent.evaluate retrieval
```

Real dataset: run `kaggle_run.ipynb` on Kaggle, or download [IBM AML](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml) and pass `HI-Small_Trans.csv` and `HI-Small_Patterns.txt` to `ingest`.

Agent, with any OpenAI-compatible API that supports tool calling:

```bash
export LLM_BASE_URL=... LLM_API_KEY=... LLM_MODEL=...
python -m fraud_agent.agent --tx 12345 --mode graphrag
python -m fraud_agent.evaluate agent    # set PRICE_IN and PRICE_OUT (per million tokens) for cost
```

## Metrics

Verdict accuracy, precision, recall, typology accuracy, share of cited transaction ids that no tool returned, latency, tokens and cost.

## Limitations

- The generated demo data only checks that the code works. Its patterns are cleaner than real ones, so its scores are not results.
- IBM's data is synthetic too.
- Graph indicators and knowledge-graph weights are hand-written, not learned.
- Cases are balanced, so precision here is much higher than it would be on live traffic.
- A laundering pattern can cross the time split, so the model may have trained on its earlier payments.
