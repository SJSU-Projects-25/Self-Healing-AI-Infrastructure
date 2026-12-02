# Repository working instructions

Read [docs/project-info.md](docs/project-info.md) before starting work. It records the current architecture, implemented behavior, verification, known gaps and next steps. Follow more specific instructions in subdirectories, including `console/AGENTS.md`.

## Keep the project handoff current

After every feature implementation, update `docs/project-info.md` before reporting completion. Update existing status and next-step sections to reflect the current system; do not just append a narrative log. Record the affected components, schema/model/contract versions when relevant, actual verification results, limitations, and a concise feature-history entry. Link detailed runbooks rather than duplicating them. Distinguish implemented, experimentally verified and planned work. Include failures and skipped checks accurately.

Make the handoff usable by a person or another assistant on a different machine without chat history. Document setup and recovery prerequisites and identify state that Git does not carry. Never include credentials, private key material, tokens, database URLs containing passwords or raw secret-file contents. Do not rely on temporary SSH sockets, running containers or an assistant's memory for resumption.

## Changes and commits

Keep changes focused and preserve unrelated user files, especially untracked `tmp/` materials. Containerize application workflows where practical; HPC execution must respect Slurm and site policy. Run checks appropriate to the change and record what passed.

Obtain Ashish's explicit approval before committing. An explicit request to commit the reviewed changes authorizes that scope; implementation approval or an earlier commit approval does not authorize later commits. Split changes into reviewable commits with descriptive, factual messages. Never add `Co-authored-by`, AI attribution or generated-by trailers. Do not push, merge, or publish without separate authorization. Do not amend commits without explicit approval.
