# Contributing

Contributions to TileLang-TPU are welcome. Keep each change focused and add
tests and documentation for new or changed behavior.

## Report a bug

Search the issue tracker before opening a new report. Include:

- A minimal reproducer
- The target chip, programming model, and runtime mode
- Expected and actual behavior
- Relevant compiler or runtime logs

## Set up the repository

Follow [Build from source](docs/get_started/Installation.md#build-from-source)
and [install the test dependencies](docs/get_started/Installation.md#install-test-dependencies).
For changes that need kernel execution, set up the
[PPL SDK](docs/get_started/Installation.md#set-up-the-ppl-sdk).

## Run tests and formatting

Start with the tests closest to the modified code. The project README lists
the [core TPU code generation tests](README.md#development).

```bash
./format.sh
```

Run hardware cases through the staged CModel and PCIe process in the
[TPU demo guide](tpu_demo/README.md). The PCIe runner serializes device access
and stops at the first error.

## Update documentation

- Document lowering, code generation, and backend options in
  [`docs/compiler/`](docs/compiler/index.md).
- Keep runnable examples and their validation commands in
  [`tpu_demo/`](tpu_demo/README.md), and benchmark workloads, procedures, and
  results in [`tpu_benchmark/`](tpu_benchmark/README.md). Link to these
  guides from the project README.
- Check changed links and run changed commands from the directory indicated.
  Record the checks in your pull request. When a command needs TPU hardware,
  state the chip and runtime tested or report it as unverified.
- For changes to the Sphinx documentation, build it and inspect the affected
  pages. Follow the [documentation build guide](docs/README.md).

## Submit a pull request

The pull request description should explain:

- What changed and why
- Which chip, programming model, and runtime combinations are affected
- Which tests were run
- Any remaining limits

Use an explicit compile-time error for unsupported target combinations. A
backend must not silently fall back to another programming model.
