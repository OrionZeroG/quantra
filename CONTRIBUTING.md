# Contributing to Quantra

Thanks for helping improve Quantra.

## Workflow

1. Fork the repository and create a focused branch from `main`.
2. Make a small, documented change.
3. Run the test suite:

   ```bash
   python3 -m unittest tests.test_engine -v
   ```

4. Open a pull request explaining the change, its motivation, and the tests run.

Maintainers may request changes before merging. Opening a pull request does not guarantee acceptance.

## Safety and privacy

- Never commit API keys, tokens, webhook URLs, credentials, personal betting records, or generated reports.
- Use `.env.example` for variable names only; keep real values in an ignored `.env` file.
- Use synthetic or properly licensed data in fixtures and examples.
- Do not add wager execution, loss-chasing, martingale, or guaranteed-profit claims.
- Keep the project analysis-only and clearly label simulated or paper results.

## Code style

- Target Python 3.11 or newer.
- Prefer the standard library unless a dependency is necessary and documented.
- Add or update tests for behavioral changes.
- Keep public interfaces and CLI behavior backward compatible where practical.

By contributing, you agree that your contribution will be licensed under the repository's MIT License.