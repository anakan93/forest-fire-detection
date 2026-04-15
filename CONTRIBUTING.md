# Contributing

Thank you for your interest in contributing to this project!

## How to Contribute

1. **Fork** the repository and create a new branch from `main`:
   ```bash
   git checkout -b feature/your-feature-name
   ```

2. **Make your changes** — keep commits focused and descriptive:
   ```bash
   git commit -m "feat: add grad-cam visualisation for fire predictions"
   ```

3. **Test** that the script still runs end-to-end before submitting.

4. **Open a Pull Request** against `main` with a clear description of what you changed and why.

## Commit Message Convention

We follow a simple prefix convention:

| Prefix     | Use for                                      |
|------------|----------------------------------------------|
| `feat:`    | New feature or model improvement             |
| `fix:`     | Bug fix                                      |
| `docs:`    | README or docstring updates                  |
| `refactor:`| Code restructure without behaviour change    |
| `data:`    | Dataset or preprocessing changes             |
| `chore:`   | Dependency updates, config changes           |

## What We Welcome

- Improved model architectures (transfer learning, EfficientNet, etc.)
- Additional evaluation metrics or visualisations (Grad-CAM, ROC curve)
- Better data augmentation strategies
- Performance optimisations in the tf.data pipeline
- Documentation improvements

## What to Avoid

- Committing the raw dataset (it is in `.gitignore` — link to Kaggle instead)
- Committing trained model files (`.keras`, `.h5`) — use GitHub Releases
- Breaking the existing `main()` pipeline without a clear reason
