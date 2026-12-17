# Batched Vertex AI embeddings

Reads one piece of text per line, sends bounded batches to Vertex AI, and reports total requests, dimensions, elapsed time, and texts per second. It prints no vectors or source text.

## Run it

Use Python 3.11+, install `requirements.txt`, authenticate with Application Default Credentials, and set `GOOGLE_CLOUD_PROJECT`.

```sh
python embed.py notes.txt --batch-size 16
```

Batch size is limited to 250 in this example. Start small and compare latency and quota behavior in your own region. Do not send sensitive text to an embedding service without confirming the data handling requirements.
