# Project Governance

## Persian Vision OCR

**Author:** Amirhossein Goudarzi

**Version:** 1.0

## 1. Project Objectives

The project serves four complementary objectives:

- University coursework.
- Reproducible academic research.
- Software engineering development.
- Academic application and research portfolio preparation.

Technical implementation, research integrity, and
documentation quality must be maintained together.

## 2. Version Control Policy

Git is the authoritative version history for the
public source code.

Commits should represent meaningful and coherent
changes.

Recommended commit prefixes:

- `feat:` New functionality.
- `fix:` Bug correction.
- `refactor:` Internal restructuring.
- `test:` Test-specific changes.
- `docs:` Documentation updates.
- `chore:` Repository maintenance.

Related implementation, testing, and documentation
changes may be included in the same commit when
they form a coherent development unit.

Commit frequency is determined by meaningful changes,
not by portfolio presentation metrics.

## 3. Definition of Done

A development milestone is considered complete when:

- Implementation requirements are satisfied.
- Relevant automated tests pass.
- Experimental integrity checks pass.
- README descriptions reflect the current implementation.
- Project roadmap entries reflect verified progress.
- Technical documentation is updated.
- Research findings and limitations are documented.
- CHANGELOG entries are updated where applicable.
- Academic portfolio evidence is recorded.
- Staged files are reviewed for private information.
- Relevant changes are committed and pushed.
- Local and remote branch synchronization is verified.

## 4. Documentation Versioning

Major research documents should record:

- Document title.
- Project name.
- Author.
- Document version.
- Creation date, when known.
- Last revision date.
- Associated research phase.
- Related source-code commit.
- Validation status.

Historical experimental reports must preserve the
results and environment associated with the original
experiment.

Subsequent findings should be recorded as documented
revisions rather than silently replacing historical data.

## 5. Research Integrity

- Never fabricate experimental measurements.
- Preserve original OCR predictions.
- Report raw and normalized results separately.
- Document preprocessing and normalization parameters.
- Preserve frozen experimental partitions.
- Select configurations using development data.
- Do not tune configurations on held-out test data.
- Distinguish exploratory findings from final results.
- Document experimental limitations.
- Avoid unsupported causal or statistical claims.

## 6. Public Repository Policy

The public repository must not contain:

- Private configuration files.
- Authentication credentials.
- Personal filesystem paths.
- Restricted dataset content.
- Unauthorized third-party model redistribution.
- Sensitive or unauthorized research materials.

The source-code license does not automatically
grant redistribution rights for third-party data
or pretrained models.

## 7. Academic Portfolio Policy

Portfolio descriptions must accurately represent
verified contributions and measured results.

Distinguish between:

- Implemented functionality.
- Completed experiments.
- Preliminary research findings.
- Planned work.
- Final validated research results.

The project must not be described as a peer-reviewed
publication unless that status has actually been obtained.

Academic application materials should reference
traceable project commits, documented experiments,
and verified software releases.

Academic portfolio evidence should be maintained
throughout project development rather than collected
only after project completion.

## 8. Release Management

Development releases use version numbers below 1.0.0.

Annotated Git tags identify meaningful and verified
project milestones.

GitHub releases should summarize implemented
capabilities, experimental findings, limitations,
and reproducibility requirements.

Version 1.0.0 is reserved for the first complete
academic project release. The intermediate v0.9.0 release is intentionally
omitted; quality-assurance changes are incorporated into the v1.0.0 release
preparation. The v0.7.0 and v0.8.0 historical milestones remain immutable.

Release dates must reflect actual publication dates.

## 9. Documentation Synchronization

Every development milestone must include a review of:

- README.md
- PROJECT_CHECKLIST.md
- CHANGELOG.md
- Relevant technical documentation
- Relevant experimental reports
- Academic portfolio evidence

Duplicated or contradictory project status descriptions
must be corrected before publication.

Historical measurements must not be replaced with
new measurements without documenting the change.

### Cross-platform documentation links

- Source and version history: [GitHub](https://github.com/Amirgz-83/persian-vision-ocr)
- Research documentation and evidence: [Google Drive — Persian Vision OCR](https://drive.google.com/drive/folders/1HO2EiPoUv0v2xOoynXANviu9GTj3ZK4J?usp=drive_link)

Final reports and portfolio materials must link back to GitHub and cite the
relevant version. Verify shared-folder permissions before release; keep private
reports, raw data and backup materials restricted.

## 10. Pre-Publication Review

Before committing and publishing a milestone:

- Review the complete list of modified and new files.
- Verify Markdown structure and formatting.
- Check staged changes for unintended content.
- Verify that private configuration files are ignored.
- Confirm that documented results match verified evidence.
- Confirm that planned features are not presented as completed.
- Confirm that academic claims remain accurate.
- Verify that relevant tests pass.

Publication is complete only after successful remote
synchronization and final working-tree verification.
