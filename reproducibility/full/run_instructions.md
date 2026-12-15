# Optional graph replay

The graph replay needs a separate trusted research archive containing harness/validation/graph_checks.py, designs/plans.json and published-results/structured_graph.json and generated_graph.json. The replay executes the supplied Python harness. Only use a trusted copy. Choose a new output file.

```text
python reproducibility/full/replay_graph.py --archive PATH_TO_GRAPH_ARCHIVE --output graph-results.json
```

The supplementary material provides saved graph observations for inspection. Use the [quick checks](../quick/README.md) with the supplement for Tables 7 and 14. No external graph harness is needed for those checks.
