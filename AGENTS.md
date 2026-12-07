# AGENTS.md

## Scope

- Documentation surface profile: public-python.

## Source Of Truth Docs

- Follow [README.md](README.md) for the project summary and starting documents.
- Follow [Architecture](docs/architecture.md) for ownership and API boundaries.
- Follow the [API guide](docs/api.md) for supported Python interfaces.
- Follow [Development](docs/development.md) for bootstrap and local workflow.
- Follow [Testing](docs/testing.md) for verification commands and completion expectations.

## Skill Requirements

- Use `$python-code-writing` for Python source changes.
- Use `$project-docs-writing` for project documentation and `$readme-writing`
  for README files.
- Use `$plan-writing` for implementation plans.

## Working Rules

- Use the repository-local `./.conda` environment for development and checks.
- Follow [Testing](docs/testing.md) before concluding substantial work.
- Require a corresponding test that checks numerical outputs for every
  `dispatch()` call site. Follow the test layout in
  [Backend Dispatch](docs/development.md#backend-dispatch).
- Make slow dispatch tests opt-in so the default suite skips them.
- Skip hardware-dependent comparisons unless all backends required by the
  test are available.
