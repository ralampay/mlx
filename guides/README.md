# MLX guides and authoring standard

These guides build complete external projects using MLX. Choose one:

- [Build an external Kalman filter plugin](tracking-plugin-kalman-filter.md)
- [Build an external Deep SORT plugin](tracking-plugin-deep-sort.md)

Use the standard below for every instructional guide in this directory. This index
is an authoring reference, not an instructional guide. Architecture and ownership
remain defined in [ARCHITECTURE.md](../ARCHITECTURE.md); see the
[development guide](../docs/development.md) for contribution and validation steps.

## Required structure

Each guide has one descriptive title and exactly these three second-level headings,
in this order. Use third-level headings for subsections and numbered walkthrough
steps, and fourth-level headings for nested explanations or complete file listings.

```markdown
# Title

## Objectives

## Theory

## Walkthrough
```

### Objectives

List concrete outcomes: what the reader will understand, build, run, and verify.
Assume basic Python knowledge, but do not assume familiarity with the topic's
algorithms. Make the outcomes achievable using the walkthrough.

### Theory

Start with the problem the technique solves. Define every technical term before
using it, use consistent names, and explain symbols beside equations. Prefer a
small worked example to an unexplained formula. State assumptions and limitations;
do not present illustrative examples as measured accuracy results.

Include focused Mermaid diagrams for the algorithm's data flow, important state
transitions, and integration boundaries where relevant. Label arrows, give each
diagram a descriptive caption, and explain its meaning in prose so the guide also
works without Mermaid rendering. Do not rely on color to convey meaning. Diagrams
must describe the implementation actually used in the walkthrough.

Give concepts descriptive subsection headings that provide linkable anchors.
Every concept and technical term introduced here must have a substantive application
in Walkthrough. Remove unnecessary terminology rather than adding unrelated theory.

### Walkthrough

Begin with prerequisites, environment assumptions, working-directory instructions,
and clearly identified placeholder paths. Order the steps from setup through a
working result. Include complete file contents where readers must create files;
label these with fourth-level headings such as `#### File: ` followed by the path
in backticks. State where commands run and what successful execution looks like.

Include a **Theory to practice** table mapping every Theory concept and introduced
term to a specific implementation step or code explanation. Related terms may share
a row. At each destination, use the same terminology, link back to Theory, and
explain how a concrete file, code marker, option, or assertion applies the concept.
A table entry or repeated definition alone is not sufficient. Connect limitations
and assumptions to implementation choices, configuration, or validation as well.

Keep practical code explanations, advanced usage, troubleshooting, and any explicitly
labeled future proposals beneath Walkthrough. Distinguish existing capabilities
from proposed changes. Preserve executable examples and useful cross-references
when reorganizing an existing guide.

## Review and validation

- Check the heading hierarchy outside fenced code and verify local links.
- Audit every Theory concept and term against its table entry and practical explanation.
- Check diagrams against code, including empty inputs, state transitions, and reset behavior.
- Check that examples use portable paths, explicit configuration, and synthetic fixtures.
- For the tracking guides, run `python -m pytest -q -rs tests/test_tracking_plugin_guides.py`
  from the repository root. Report optional dependency skips; they are not passing integrations.
- When changing only prose or layout, compare extracted project files before and after
  to ensure example code was preserved. Review the final diff for accidental content loss.
